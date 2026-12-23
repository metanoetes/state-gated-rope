"""2-layer pre-norm causal Transformer wrapper for State-Gated RoPE experiments."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import CausalAttentionArm


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        arm: str,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalAttentionArm(d_model=d_model, n_heads=n_heads, arm=arm, rope_base=rope_base)
        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        attn_out, diag = self.attn(self.norm1(x), return_diagnostics=return_diagnostics)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, diag


class ToyCausalTransformer(nn.Module):
    """Minimal pre-norm causal Transformer with configurable positional/gating arm."""

    # Exact parameter-matched MLP hidden widths (<0.02% spread across all 6 arms)
    PARAM_MATCHED_DFF_128 = {
        "standard_rope": 320,
        "standard_rope_qkv": 320,
        "unary_gated_qk": 318,
        "scalar_forget": 256,
        "state_gated_qk": 256,
        "state_gated_qkv": 256,
        "v2_spiral_qkv": 256,
        "v2_gram_qkv": 276,
        "v2_full_qkv": 276,
    }
    PARAM_MATCHED_DFF_64 = {
        "standard_rope": 160,       # 82,880 params
        "standard_rope_qkv": 160,   # 82,880 params
        "unary_gated_qk": 158,      # 82,888 params
        "scalar_forget": 128,       # 82,904 params
        "state_gated_qk": 128,      # 82,896 params
        "state_gated_qkv": 128,     # 82,896 params
        "v2_spiral_qkv": 128,       # 82,904 params
        "v2_gram_qkv": 136,         # 82,904 params
        "v2_full_qkv": 136,         # 82,912 params
    }

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        arm: str,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: Optional[int] = None,
        param_match: bool = True,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        if d_ff is None:
            if param_match and n_layers == 2 and d_model == 128:
                d_ff = self.PARAM_MATCHED_DFF_128[arm]
            elif param_match and n_layers == 2 and d_model == 64:
                d_ff = self.PARAM_MATCHED_DFF_64[arm]
            else:
                d_ff = 2 * d_model
        self.vocab_size = vocab_size
        self.n_classes = n_classes
        self.arm = arm
        self.d_ff = d_ff
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=1.0 / (d_model ** 0.5))

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    arm=arm,
                    rope_base=rope_base,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes, bias=False)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        idx: torch.Tensor,
        query_positions: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, torch.Tensor]]]]:
        """Run forward pass and return logits at `query_positions` (B, Q) or final token (B,)."""
        x = self.tok_emb(idx)
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(x, return_diagnostics=return_diagnostics)
            if diags is not None and d is not None:
                diags.append(d)
        if query_positions is None:
            x_sel = self.final_norm(x[:, -1, :])
            return self.head(x_sel), diags
        # Gather multiple query positions per sequence: query_positions shape (B, Q) or (Q,)
        if query_positions.dim() == 1:
            x_sel = self.final_norm(x[:, query_positions, :])
        else:
            gather_idx = query_positions.unsqueeze(-1).expand(-1, -1, x.shape[-1])
            x_sel = self.final_norm(torch.gather(x, dim=1, index=gather_idx))
        return self.head(x_sel), diags
