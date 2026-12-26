# T4 LLM Serving Benchmark Report

| Run | Model | Conc | Output tok/s | TTFT p50/p95/p99 (ms) | TPOT p95 (ms) | Goodput % | 429s | Est. $/1M tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hf_baseline_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 4 | 79.76 | 6219.42 / 7541.24 / 7541.24 | 58.92 | 0.00% | 0 | $1.2190 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 1 | 11.61 | 66.12 / 125.98 / 871.63 | 109.27 | 16.67% | 0 | $8.3733 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 2 | 61.51 | 100.77 / 124.81 / 138.65 | 32.79 | 100.00% | 0 | $1.5807 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 4 | 120.93 | 126.73 / 139.01 / 153.15 | 32.65 | 100.00% | 0 | $0.8040 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 8 | 218.56 | 200.03 / 294.10 / 294.52 | 35.55 | 100.00% | 0 | $0.4448 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 16 | 219.83 | 4831.43 / 4879.19 / 4880.25 | 35.37 | 33.33% | 0 | $0.4423 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 1 | 37.64 | 59.51 / 93.34 / 1025.16 | 27.20 | 95.83% | 0 | $2.5827 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 2 | 71.99 | 103.71 / 122.84 / 136.35 | 28.10 | 100.00% | 0 | $1.3504 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 4 | 129.24 | 151.11 / 202.99 / 203.90 | 30.73 | 100.00% | 0 | $0.7523 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 8 | 237.91 | 330.32 / 354.97 / 358.17 | 32.95 | 100.00% | 0 | $0.4086 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 16 | 242.58 | 4442.88 / 4564.98 / 4566.99 | 31.87 | 33.33% | 0 | $0.4008 |
| `vllm_awq_7b_prefix_on` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 1 | 31.96 | 153.74 / 173.57 / 995.00 | 30.41 | 95.83% | 0 | $3.0416 |
| `vllm_awq_7b_prefix_on` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 4 | 112.05 | 103.69 / 144.04 / 185.99 | 34.41 | 100.00% | 0 | $0.8677 |
| `vllm_awq_7b_prefix_on` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 8 | 173.16 | 168.18 / 292.25 / 292.48 | 41.21 | 100.00% | 0 | $0.5615 |
