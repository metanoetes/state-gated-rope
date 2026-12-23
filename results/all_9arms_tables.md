# Raw Diagnostic Tables (`all_9arms_81runs.json`, wall=4818.82s)

## Benchmark 1: Variable-Filler Associative Recall (`mqar`)

| Arm | Params | rep_L16 | rep_L48 | rep_L128 | rep_L256 | rep_L384 | motif2_L128 | motif2_L256 | nonrep_L48 | nonrep_L128 | nonrep_L256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 82,880 | 0.937 ± 0.003 | 0.936 ± 0.007 | 0.569 ± 0.008 | 0.179 ± 0.028 | 0.061 ± 0.023 | 0.529 ± 0.016 | 0.183 ± 0.024 | 0.940 ± 0.001 | 0.566 ± 0.005 | 0.210 ± 0.021 |
| `standard_rope_qkv` | 82,880 | 0.946 ± 0.002 | 0.947 ± 0.002 | 0.491 ± 0.015 | 0.157 ± 0.008 | 0.057 ± 0.009 | 0.468 ± 0.009 | 0.162 ± 0.019 | 0.948 ± 0.007 | 0.501 ± 0.007 | 0.188 ± 0.016 |
| `unary_gated_qk` | 82,888 | 0.937 ± 0.003 | 0.941 ± 0.003 | 0.841 ± 0.063 | 0.452 ± 0.185 | 0.255 ± 0.168 | 0.871 ± 0.032 | 0.538 ± 0.167 | 0.948 ± 0.005 | 0.915 ± 0.022 | 0.752 ± 0.135 |
| `scalar_forget` | 82,904 | 0.921 ± 0.001 | 0.910 ± 0.003 | 0.901 ± 0.005 | 0.861 ± 0.001 | 0.824 ± 0.011 | 0.914 ± 0.006 | 0.931 ± 0.003 | 0.938 ± 0.006 | 0.928 ± 0.007 | 0.949 ± 0.004 |
| `state_gated_qk` | 82,896 | 0.943 ± 0.002 | 0.941 ± 0.004 | 0.935 ± 0.008 | 0.772 ± 0.088 | 0.533 ± 0.168 | 0.812 ± 0.065 | 0.206 ± 0.069 | 0.948 ± 0.004 | 0.761 ± 0.073 | 0.118 ± 0.040 |
| `state_gated_qkv` | 82,896 | 0.941 ± 0.003 | 0.944 ± 0.004 | 0.936 ± 0.014 | 0.879 ± 0.055 | 0.784 ± 0.141 | 0.848 ± 0.054 | 0.417 ± 0.085 | 0.953 ± 0.001 | 0.769 ± 0.110 | 0.262 ± 0.145 |
| `v2_spiral_qkv` | 82,904 | 0.943 ± 0.001 | 0.951 ± 0.005 | 0.948 ± 0.004 | 0.933 ± 0.007 | 0.915 ± 0.002 | 0.937 ± 0.002 | 0.941 ± 0.003 | 0.952 ± 0.004 | 0.944 ± 0.003 | 0.958 ± 0.002 |
| `v2_gram_qkv` | 82,904 | 0.947 ± 0.007 | 0.946 ± 0.001 | 0.936 ± 0.011 | 0.853 ± 0.064 | 0.741 ± 0.110 | 0.912 ± 0.019 | 0.759 ± 0.101 | 0.958 ± 0.002 | 0.917 ± 0.014 | 0.774 ± 0.137 |
| `v2_full_qkv` | 82,912 | 0.945 ± 0.004 | 0.950 ± 0.004 | 0.944 ± 0.003 | 0.932 ± 0.009 | 0.913 ± 0.020 | 0.933 ± 0.001 | 0.941 ± 0.004 | 0.952 ± 0.003 | 0.945 ± 0.002 | 0.964 ± 0.002 |

- `state_gated_qk - standard_rope` on `rep_L256`: +0.592 (3W/0T/0L)
- `state_gated_qk - standard_rope` on `rep_L384`: +0.471 (3W/0T/0L)
- `state_gated_qk - standard_rope` on `motif2_L256`: +0.023 (2W/0T/1L)
- `state_gated_qk - standard_rope` on `nonrep_L48`: +0.008 (3W/0T/0L)
- `state_gated_qk - unary_gated_qk` on `rep_L256`: +0.320 (3W/0T/0L)
- `state_gated_qk - unary_gated_qk` on `rep_L384`: +0.278 (3W/0T/0L)

## Benchmark 2: Key-Value Overwrite & Untouched Retention (`kv_overwrite`)

| Arm | id_rep_overwritten_acc | id_rep_stale_err | id_rep_untouched_acc | id_nonrep_overwritten_acc | id_nonrep_untouched_acc | ood_rep_L256_overwritten_acc | ood_rep_L256_untouched_acc | ood_updates24_nonrep_overwritten_acc | ood_updates24_nonrep_stale_err | ood_updates24_nonrep_untouched_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 0.905 ± 0.010 | 0.055 ± 0.009 | 0.840 ± 0.002 | 0.909 ± 0.009 | 0.801 ± 0.004 | 0.177 ± 0.130 | 0.018 ± 0.002 | 0.758 ± 0.005 | 0.127 ± 0.005 | 0.353 ± 0.037 |
| `standard_rope_qkv` | 0.888 ± 0.009 | 0.065 ± 0.009 | 0.847 ± 0.003 | 0.898 ± 0.005 | 0.811 ± 0.003 | 0.238 ± 0.018 | 0.011 ± 0.004 | 0.662 ± 0.033 | 0.139 ± 0.011 | 0.095 ± 0.007 |
| `unary_gated_qk` | 0.908 ± 0.006 | 0.053 ± 0.007 | 0.847 ± 0.003 | 0.912 ± 0.013 | 0.799 ± 0.003 | 0.494 ± 0.118 | 0.439 ± 0.197 | 0.842 ± 0.031 | 0.098 ± 0.025 | 0.672 ± 0.025 |
| `scalar_forget` | 0.821 ± 0.016 | 0.117 ± 0.012 | 0.835 ± 0.004 | 0.869 ± 0.009 | 0.807 ± 0.008 | 0.693 ± 0.006 | 0.787 ± 0.017 | 0.858 ± 0.018 | 0.085 ± 0.013 | 0.649 ± 0.007 |
| `state_gated_qk` | 0.931 ± 0.002 | 0.024 ± 0.004 | 0.846 ± 0.006 | 0.887 ± 0.004 | 0.811 ± 0.002 | 0.607 ± 0.378 | 0.603 ± 0.317 | 0.290 ± 0.272 | 0.302 ± 0.064 | 0.429 ± 0.154 |
| `state_gated_qkv` | 0.927 ± 0.003 | 0.027 ± 0.007 | 0.843 ± 0.007 | 0.921 ± 0.002 | 0.812 ± 0.003 | 0.579 ± 0.292 | 0.748 ± 0.128 | 0.571 ± 0.308 | 0.345 ± 0.275 | 0.714 ± 0.054 |
| `v2_spiral_qkv` | 0.931 ± 0.007 | 0.032 ± 0.005 | 0.842 ± 0.003 | 0.914 ± 0.012 | 0.814 ± 0.008 | 0.816 ± 0.025 | 0.842 ± 0.011 | 0.865 ± 0.025 | 0.084 ± 0.020 | 0.677 ± 0.013 |
| `v2_gram_qkv` | 0.924 ± 0.009 | 0.037 ± 0.011 | 0.844 ± 0.002 | 0.907 ± 0.012 | 0.814 ± 0.004 | 0.727 ± 0.163 | 0.807 ± 0.037 | 0.802 ± 0.042 | 0.131 ± 0.029 | 0.745 ± 0.005 |
| `v2_full_qkv` | 0.920 ± 0.001 | 0.039 ± 0.001 | 0.840 ± 0.001 | 0.895 ± 0.003 | 0.819 ± 0.004 | 0.855 ± 0.030 | 0.838 ± 0.004 | 0.833 ± 0.015 | 0.109 ± 0.013 | 0.713 ± 0.014 |

- `state_gated_qkv - state_gated_qk` on `id_nonrep_overwritten_acc`: +0.034 (3W/0T/0L)
- `state_gated_qkv - state_gated_qk` on `ood_rep_L256_overwritten_acc`: -0.028 (1W/0T/2L)
- `state_gated_qkv - state_gated_qk` on `ood_updates24_nonrep_overwritten_acc`: +0.281 (3W/0T/0L)
- `state_gated_qkv - state_gated_qk` on `ood_updates24_nonrep_stale_err`: +0.043 (1W/0T/2L)
- `state_gated_qkv - state_gated_qk` on `ood_updates24_nonrep_untouched_acc`: +0.285 (3W/0T/0L)
- `state_gated_qk - scalar_forget` on `ood_updates24_nonrep_untouched_acc`: -0.220 (0W/0T/3L)
- `state_gated_qk - scalar_forget` on `ood_updates24_nonrep_overwritten_acc`: -0.568 (0W/0T/3L)
- `state_gated_qk - scalar_forget` on `ood_rep_L256_untouched_acc`: -0.185 (2W/0T/1L)

## Benchmark 3: Bandpass Semantic-Offset Recall (`semantic_offset`)

| Arm | fixed1_all | fixed1_interior | id_dwell5_all | id_dwell5_near_k12 | id_dwell5_interior_k468 | ood_dwell12_all | ood_dwell12_interior_k468 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `standard_rope` | 1.000 ± 0.001 | 1.000 ± 0.000 | 0.245 ± 0.018 | 0.344 ± 0.015 | 0.200 ± 0.007 | 0.100 ± 0.009 | 0.019 ± 0.003 |
| `standard_rope_qkv` | 0.924 ± 0.083 | 0.990 ± 0.012 | 0.252 ± 0.006 | 0.318 ± 0.005 | 0.194 ± 0.012 | 0.109 ± 0.009 | 0.023 ± 0.008 |
| `unary_gated_qk` | 0.883 ± 0.146 | 0.998 ± 0.003 | 0.242 ± 0.017 | 0.331 ± 0.023 | 0.191 ± 0.012 | 0.101 ± 0.018 | 0.019 ± 0.004 |
| `scalar_forget` | 0.273 ± 0.007 | 0.086 ± 0.005 | 0.264 ± 0.013 | 0.473 ± 0.009 | 0.080 ± 0.005 | 0.257 ± 0.008 | 0.072 ± 0.008 |
| `state_gated_qk` | 0.995 ± 0.004 | 0.994 ± 0.004 | 0.998 ± 0.001 | 1.000 ± 0.001 | 0.995 ± 0.004 | 0.997 ± 0.002 | 0.993 ± 0.007 |
| `state_gated_qkv` | 0.994 ± 0.004 | 0.989 ± 0.004 | 0.997 ± 0.002 | 1.000 ± 0.000 | 0.993 ± 0.000 | 0.995 ± 0.003 | 0.994 ± 0.003 |
| `v2_spiral_qkv` | 0.996 ± 0.003 | 0.990 ± 0.006 | 0.995 ± 0.002 | 1.000 ± 0.000 | 0.992 ± 0.005 | 0.995 ± 0.004 | 0.992 ± 0.002 |
| `v2_gram_qkv` | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.002 | 1.000 ± 0.000 | 0.998 ± 0.001 | 0.996 ± 0.002 | 0.995 ± 0.002 |
| `v2_full_qkv` | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.998 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.001 | 0.998 ± 0.001 | 0.994 ± 0.002 |

- `state_gated_qk - standard_rope` on `id_dwell5_interior_k468`: +0.795 (3W/0T/0L)
- `state_gated_qk - standard_rope` on `ood_dwell12_interior_k468`: +0.973 (3W/0T/0L)
- `state_gated_qk - unary_gated_qk` on `id_dwell5_interior_k468`: +0.804 (3W/0T/0L)
- `state_gated_qk - unary_gated_qk` on `ood_dwell12_interior_k468`: +0.973 (3W/0T/0L)
- `state_gated_qk - scalar_forget` on `id_dwell5_interior_k468`: +0.915 (3W/0T/0L)
- `state_gated_qk - scalar_forget` on `ood_dwell12_interior_k468`: +0.921 (3W/0T/0L)
