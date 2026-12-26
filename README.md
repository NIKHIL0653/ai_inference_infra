# `t4-llm-serving-stack`

Enterprise-grade **single-T4 LLM inference serving & performance engineering stack** built with Clean Architecture (`Transport -> Domain <- Infrastructure`). Designed to run CPU tests locally and execute GPU benchmarks on **Google Colab Free (T4, 15 GiB usable VRAM, Turing `sm_75`)**.

> **Zero-Fabrication Rule:** Performance tables stay `TBD` until you run the Colab T4 notebooks and commit the measured JSON outputs in `benchmarks/results/`.

## Architecture Layers

1. **Layer 1 — Edge & Admission Control (`src/serving_stack/transport/gateway.py`, `domain/admission.py`):** Token-bucket rate limiter, bounded queue with HTTP `429` backpressure, `X-Request-ID` propagation, and client-disconnect cancellation.
2. **Layer 2 — Prefix Caching Awareness (`configs/*.yaml`):** vLLM Automatic Prefix Caching (`--enable-prefix-caching`) benchmarked via `shared_prefix` RAG workloads.
3. **Layer 3 — GPU Runtime (Colab T4):** vLLM (`dtype=float16`, PagedAttention, continuous batching, chunked prefill) compared A/B against naive HF `transformers` static batching (`benchmarks/baseline_hf.py`).
4. **Layer 4 — Optimization & Quality Gate:** `Qwen/Qwen2.5-3B-Instruct` (FP16) vs `Qwen/Qwen2.5-7B-Instruct-AWQ` (INT4) with deterministic accuracy gate (`evals/quality_gate.py`).
5. **Layer 5 — Resilience & Guardrails:** Hard input/output token budgets, explicit HTTP timeouts, bounded retries with backoff, and 3-state `CircuitBreaker`.
6. **Layer 6 — Observability:** Prometheus `/metrics` (TTFT/TPOT/E2E histograms, 429 sheds, `pynvml` VRAM/SM util/power with CPU fallback) + `structlog` JSON logs + local `observability/docker-compose.yml` (Prometheus + Grafana).
7. **Layer 7 — Reproducible Benchmarking:** Async SSE concurrency sweep (`benchmarks/runner.py`), Goodput SLO calculation, `$/1M output tokens`, Markdown tables & Pareto PNG plots (`benchmarks/compare_report.py`).

## Quickstart (Local CPU — Zero GPU Required)

```powershell
uv sync --extra dev
uv run pytest --cov=src/serving_stack --cov-report=term-missing
uv run ruff check src benchmarks evals tests
uv run mypy src
```

## Google Colab T4 Workflow

1. Open `notebooks/01_t4_environment_probe.ipynb` on a T4 runtime to verify `sm_75`, VRAM, and HBM bandwidth.
2. Run `notebooks/02_baseline_vs_vllm.ipynb` (naive HF FP16 baseline vs vLLM FP16 `Qwen2.5-3B-Instruct`).
3. Run `notebooks/03_quant_and_prefix_cache.ipynb` (vLLM AWQ INT4 `Qwen2.5-7B-Instruct-AWQ`, APC RAG test, and quality gate).
4. Run `notebooks/04_export_results.ipynb` to render `summary_table.md` and `pareto_throughput_vs_ttft.png`.

## Observability Dashboard (Optional Local Docker)

```powershell
$env:GRAFANA_ADMIN_PASSWORD = "change-me-local"
docker compose -f observability/docker-compose.yml up -d
```

Import `observability/grafana_dashboard.json` into Grafana at `http://localhost:3000`.

## Measured Benchmark Results (T4 GPU)

| Run | Model | Conc | Output tok/s | TTFT p50/p95/p99 (ms) | TPOT p95 (ms) | Goodput % | 429s | Est. $/1M tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hf_baseline_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 4 | TBD | TBD | TBD | TBD | TBD | TBD |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 1–16 | TBD | TBD | TBD | TBD | TBD | TBD |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 1–16 | TBD | TBD | TBD | TBD | TBD | TBD |
| `vllm_awq_7b_prefix_on` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 1–8 | TBD | TBD | TBD | TBD | TBD | TBD |

See [docs/architecture.md](docs/architecture.md) and [docs/runbook.md](docs/runbook.md) for T4 VRAM budget math and operational troubleshooting.
