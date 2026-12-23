# State-Gated RoPE `v2.1` — `1.3B` GQA (`d_head = 128`) H100 Scaling-Readiness Benchmark

- **GPU:** `NVIDIA H100 80GB HBM3` · **Wall Time:** `463.04s` (**`$0.55`**)
- **Backbone:** `24` layers, `d_model = 2048`, `H_q = 16`, `H_kv = 4` (`4:1` GQA), `d_head = 128`, SwiGLU MLP, `bf16` + `torch.compile`
- **Exact Parameter Match:** `standard_gqa_rope` `1,166,379,008` (`d_ff = 5504`) vs. `helical_gqa_v21` `1,166,379,392` (`d_ff = 5488` — **`99.71%` of MLP width retained**, `< 0.0001%` param spread)
- **Single-Kernel Triton `T = 1` Decode vs. Parallel Prefill (`fp32` max `|Δ logit|`):** `0.0007374`

## 1. `1.3B` GQA Training (`fwd + bwd`, `torch.compile`) & `CUDAGraph` `T = 1` Decode (`4,096` KV Cache)

| Benchmark Regime (`1.25B` GQA `d_head=128` on H100) | `standard_gqa_rope` | **`helical_gqa_v21` (`124+4` Dekker + `eps_k` + Fused `W_qkvu`)** | Throughput Ratio |
|---|---:|---:|---:|
| **Compiled Training `T = 1,024`** (`B = 8`, `tok/s`) | `73,154.1` (`16.26 GB`) | **`68,722.5`** (`17.74 GB`) | **`0.939×`** |
| **Compiled Training `T = 4,096`** (`B = 2`, `tok/s`) | `63,288.3` (`16.26 GB`) | **`60,193.4`** (`17.74 GB`) | **`0.951×`** |
| **Compiled Training `T = 16,384`** (`B = 1`, `tok/s`) | `43,521.3` (`30.31 GB`) | **`42,672.0`** (`33.28 GB`) | **`0.980×`** |
| **`CUDAGraph` `T = 1` Decode `B = 1`** (`KV = 4,096`, `tok/s`) | `490.4` (`2.039 ms`) | **`474.6`** (`2.107 ms`) | **`0.968×`** |
| **`CUDAGraph` `T = 1` Decode `B = 32`** (`KV = 4,096`, `tok/s`) | `7,229.1` (`4.427 ms`) | **`7,090.1`** (`4.513 ms`) | **`0.981×`** |

## 2. Live `T = 65,536` (`64k`-Token) Single-Layer FlashAttention-3 Pass & 14-Bit Dekker Precision

- **`T = 65,536` Forward Latency (`d=2048, GQA 16:4`):** `111.61 ms` (Peak VRAM `1.81 GB`, `O(T)` memory)
- **Accumulated `64k` Semantic Ticks (`C_65535`):** `43091.4` ticks
- **Single-`bf16` (`126+2`) Helical Logit Error at `64k`:** `9.2015` nats (coarse 7-bit staircase quantization)
- **Dekker Double-`bf16` (`124+4`) Helical Logit Error at `64k`:** **`0.019119` nats** (**`481×` sharper**)
