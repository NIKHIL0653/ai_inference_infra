# Architecture & T4 (`sm_75`) Capacity Math

## Hardware Envelope (Google Colab Free T4)
- **Usable VRAM:** ~14.7–15.0 GiB GDDR6
- **Memory Bandwidth:** ~320 GB/s (bottleneck for autoregressive decode)
- **FP16 Tensor Cores:** ~65 TFLOPS (bottleneck for large prompt prefill)
- **Limitations:** No native `bfloat16`, no native FP8, no FlashAttention-2 (`sm_80+`). Always run `dtype=float16` or pre-quantized AWQ INT4.

## VRAM Budget Table

| Config | Weights | Runtime / CUDA Graphs | KV Cache (`gpu_mem_util=0.90`) | Headroom |
| :--- | :---: | :---: | :---: | :---: |
| HF Baseline FP16 (`3B`) | ~6.0 GB | ~1.5 GB | Contiguous (fragmented) | ~1.5 GB |
| vLLM FP16 (`Qwen2.5-3B-Instruct`) | ~6.0 GB | ~1.8 GB | ~5.7 GB (PagedAttention) | ~1.5 GB |
| vLLM AWQ INT4 (`Qwen2.5-7B-Instruct-AWQ`) | ~5.0–5.5 GB | ~2.0 GB | ~6.0–6.5 GB (PagedAttention) | ~1.5 GB |

## Clean Architecture Boundaries
- `domain/`: Pure Python (`TokenBucket`, `BoundedAdmission`, `CircuitBreaker`, `slo.py`, typed `errors.py`). Zero FastAPI/httpx imports.
- `infrastructure/`: `structlog` JSON logger, `pynvml` collector (CPU-safe fallback), `VllmClient` (`httpx` async SSE + timeouts + bounded backoff retries).
- `transport/`: FastAPI gateway (`/healthz`, `/readyz`, `/metrics`, `/v1/chat/completions`), disconnect cancellation, `X-Request-ID`.
