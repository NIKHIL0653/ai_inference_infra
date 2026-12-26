# `t4-llm-serving-stack`

**Enterprise-Grade Single-T4 LLM Inference Serving & Performance Engineering Stack**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![vLLM](https://img.shields.io/badge/Engine-vLLM%20(PagedAttention)-black)
![GPU](https://img.shields.io/badge/GPU-Tesla%20T4%20(sm__75%20%7C%2014.56%20GiB)-76B900?logo=nvidia&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-16%20passed%20%7C%2090%25%20cov-brightgreen)
![Quality Gate](https://img.shields.io/badge/AWQ%207B%20Quality-8%2F8%20(100%25)-blue)

---

## Architecture & Dataflow

### End-to-End System Architecture

```mermaid
flowchart LR
    subgraph Clients["Callers"]
        UI["Optional Chat UI\n/ OpenAI SDK"]
        LG["Load Generator\n(Concurrency c=1..16)"]
    end

    subgraph Control["Control & Edge Plane (CPU / FastAPI)"]
        L1["L1: Admission Control\nTokenBucket • Bounded Queue\n429 Backpressure"]
        L2["L2: Prefix Awareness\nRAG / System Prompt"]
        L5["L5: Resilience\nTimeouts • Circuit Breaker\nToken Caps • Shedding"]
    end

    subgraph Data["GPU Data Plane (Colab T4 - sm_75)"]
        L3["L3: vLLM Runtime\nPagedAttention • Continuous Batching\nChunked Prefill • APC"]
        L4["L4: Model Matrix\nFP16 (3B) vs AWQ INT4 (7B)\n+ Quality Gate"]
        VRAM["14.56 GiB GDDR6\n~320 GB/s HBM BW"]
    end

    subgraph Obs["Observability & Proof Plane"]
        L6P["L6: Prometheus /metrics\n+ pynvml GPU Telemetry"]
        L6L["L6: structlog JSON\n(request_id, ttft, error_code)"]
        L7["L7: Benchmark Reports\nPareto PNG • JSON/MD"]
        Graf["Grafana Dashboard\n(Docker Compose)"]
    end

    Clients -->|"HTTP / SSE\n+ X-Request-ID"| L1
    L1 --> L2 --> L5 --> L3
    L4 --- L3
    L3 --- VRAM
    L3 -->|"Token Stream (SSE)"| L1 -->|"Stream + Headers"| Clients

    L1 -.-> L6L
    L3 -.-> L6P
    L6P --> Graf
    L6P --> L7
    L6L --> L7
```

### Request Lifecycle (Streaming SSE Dataflow)

```mermaid
sequenceDiagram
    autonumber
    actor U as Caller / Load Gen
    participant E as L1: Admission Gateway
    participant C as L2/L5: Cache & Guardrails
    participant V as L3/L4: vLLM Engine (T4)
    participant P as L6: Prometheus + JSON Logs

    U->>E: POST /v1/chat/completions (stream=true)
    Note over E: Assign X-Request-ID & start monotonic timer (t0)
    E->>E: Check TokenBucket & Bounded Queue Depth
    alt Over capacity / queue full
        E-->>U: HTTP 429 Too Many Requests + Retry-After
        E->>P: Log error_code=OVERLOADED / RATE_LIMITED
    else Admitted
        E->>C: Check CircuitBreaker & token budgets
        C->>V: Forward OpenAI-compatible prompt
        Note over V: 1. Automatic Prefix Cache (sha256 KV blocks)<br/>2. PagedAttention allocation (block_size=64)<br/>3. Continuous batch + chunked prefill
        V-->>E: First token chunk (TTFT = t1 - t0)
        E-->>U: SSE data chunk #1
        loop Remaining output tokens
            V-->>E: Next token chunk (records ITL)
            E-->>U: SSE data chunk #n
        end
        V-->>E: [DONE]
        E->>P: Emit JSON log + update TTFT/TPOT/E2E metrics
        E-->>U: SSE [DONE] + X-Request-ID
    end
```

---

## Problem Solved

Deploying open-weights LLMs on budget GPUs usually fails in four predictable ways. This project solves each one with measurable proof on a **single Google Colab Free T4 (`sm_75`, `14.56 GiB` usable VRAM, `12 GiB` RAM)**:

| Problem | Engineering Solution Built | Measured Impact on T4 |
| :--- | :--- | :--- |
| **Static batching destroys latency & wastes VRAM** | vLLM **PagedAttention + continuous batching + chunked prefill** | **49.1× lower TTFT p50** (`6,219 → 127 ms` at `c=4`), `0% → 100%` SLO Goodput |
| **7B FP16 doesn't fit with KV cache on a 15 GiB GPU** | Pre-quantized **`Qwen2.5-7B-Instruct-AWQ` (INT4, `float16`)** | Runs a **2.3× larger model faster than 3B FP16** (`237.9` vs `218.6 tok/s` at `c=8`), **2.98× cheaper** than HF baseline |
| **Repeated RAG/system prompts waste prefill compute** | vLLM **Automatic Prefix Caching (`--enable-prefix-caching`)** | **28.0% prefix cache hit rate** even on mixed traffic; lower TTFT on long RAG prompts (`168 ms` vs `330 ms` at `c=8`) |
| **Traffic spikes cause OOM / cascading timeouts** | **TokenBucket + BoundedAdmission (`429`) + 3-state CircuitBreaker** | Saturation knee identified at `c=8 → c=16` (`+2%` tok/s vs `13×` TTFT spike), proving why `MAX_IN_FLIGHT=8` protects SLA |
| **Turing `sm_75` gotchas (no native BF16/FP8/FA2)** | Explicit `--dtype float16` profiles & hardware probe notebook | Avoids slow PyTorch emulated BF16 and documents real hardware limits |

---

## Layer-by-Layer Map

| Layer | Purpose | Key Files |
| :--- | :--- | :--- |
| **L1 — Edge & Admission Control** | Rate limiting, bounded queue, `429` backpressure, `X-Request-ID`, disconnect cancellation | [`src/serving_stack/transport/gateway.py`](src/serving_stack/transport/gateway.py), [`src/serving_stack/domain/admission.py`](src/serving_stack/domain/admission.py) |
| **L2 — Prefix Caching Awareness** | Shared-prefix RAG workload & APC config (`sha256` KV block hashing) | [`configs/t4_fp16_3b.yaml`](configs/t4_fp16_3b.yaml), [`configs/t4_awq_7b.yaml`](configs/t4_awq_7b.yaml), [`benchmarks/workloads.py`](benchmarks/workloads.py) |
| **L3 — GPU Serving Runtime** | vLLM OpenAI server vs naive HF `transformers` static-batch control | [`benchmarks/baseline_hf.py`](benchmarks/baseline_hf.py), [`notebooks/02_baseline_vs_vllm.ipynb`](notebooks/02_baseline_vs_vllm.ipynb) |
| **L4 — Optimization & Quality Gate** | FP16 `3B` vs AWQ INT4 `7B` + deterministic accuracy gate | [`evals/quality_gate.py`](evals/quality_gate.py), [`notebooks/03_quant_and_prefix_cache.ipynb`](notebooks/03_quant_and_prefix_cache.ipynb) |
| **L5 — Resilience & Guardrails** | Input/output token caps, timeouts, bounded backoff retries, `CircuitBreaker` | [`src/serving_stack/infrastructure/vllm_client.py`](src/serving_stack/infrastructure/vllm_client.py), [`src/serving_stack/domain/errors.py`](src/serving_stack/domain/errors.py) |
| **L6 — Observability** | Prometheus `/metrics`, `pynvml` GPU collector (CPU fallback), `structlog` JSON, Grafana | [`src/serving_stack/infrastructure/gpu_telemetry.py`](src/serving_stack/infrastructure/gpu_telemetry.py), [`src/serving_stack/infrastructure/logging.py`](src/serving_stack/infrastructure/logging.py), [`observability/`](observability/) |
| **L7 — Benchmarking & Reports** | Async SSE concurrency sweep, SLO Goodput, `\$/1M tok`, Pareto PNG plots | [`benchmarks/runner.py`](benchmarks/runner.py), [`benchmarks/compare_report.py`](benchmarks/compare_report.py), [`src/serving_stack/domain/slo.py`](src/serving_stack/domain/slo.py) |

---

## Quickstart

### 1. Local CPU Verification (Zero GPU Required)

```powershell
uv sync --extra dev
uv run pytest --cov=src/serving_stack --cov-report=term-missing   # 16 passed, 90% coverage
uv run ruff check src benchmarks evals tests                      # All checks passed
uv run mypy src                                                   # 0 issues in 12 files
```

### 2. Google Colab Free T4 Workflow

1. **`notebooks/01_t4_environment_probe.ipynb`** — Confirm `Tesla T4`, `sm_75`, `14.56 GiB` VRAM, and measured bandwidth.
2. **`notebooks/02_baseline_vs_vllm.ipynb`** — Run HF static-batch baseline, restart runtime, launch vLLM FP16 (`3B`) + gateway, run `c=1..16` sweep.
3. **`notebooks/03_quant_and_prefix_cache.ipynb`** — Restart runtime, launch vLLM AWQ INT4 (`7B`), run `mixed` + `shared_prefix` RAG sweeps + quality gate.
4. **`notebooks/04_export_results.ipynb`** — Generate `summary_table.md` and `pareto_throughput_vs_ttft.png`.

> **Colab Free Tip:** Download Hugging Face weights to local SSD (`HF_HOME=/content/hf_cache`, `HF_HUB_DISABLE_XET=1`) to avoid Google Drive FUSE `.safetensors` corruption, and save only small JSON/MD/PNG outputs to Google Drive.

### 3. Local Prometheus + Grafana Dashboard (Optional Docker)

```powershell
$env:GRAFANA_ADMIN_PASSWORD = "change-me-local"
docker compose -f observability/docker-compose.yml up -d
```

Import `observability/grafana_dashboard.json` into Grafana at `http://localhost:3000`.

---

## Findings & Measured Impact (Google Colab Free T4)

> **Hardware measured:** `Tesla T4` (`sm_75`), Driver `580.82.07`, CUDA `13.0`, `15360 MiB` (`14.56 GiB` PyTorch VRAM), `70W` cap, `12 GiB` system RAM.
> **SLO targets for Goodput:** `TTFT ≤ 500 ms` **and** `TPOT ≤ 50 ms`. **Cost model:** T4 reference rate `\$0.35 / hr`.

### Full Benchmark Comparison Table

| Run | Model | Conc | Output tok/s | TTFT p50/p95/p99 (ms) | TPOT p95 (ms) | Goodput % | 429s | Est. \$/1M tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hf_baseline_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 4 | 79.76 | 6219.42 / 7541.24 / 7541.24 | 58.92 | 0.00% | 0 | \$1.2190 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 1 | 11.61 | 66.12 / 125.98 / 871.63 | 109.27 | 16.67% | 0 | \$8.3733 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 2 | 61.51 | 100.77 / 124.81 / 138.65 | 32.79 | 100.00% | 0 | \$1.5807 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 4 | 120.93 | 126.73 / 139.01 / 153.15 | 32.65 | 100.00% | 0 | \$0.8040 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 8 | 218.56 | 200.03 / 294.10 / 294.52 | 35.55 | 100.00% | 0 | \$0.4448 |
| `vllm_fp16_3b` | `Qwen/Qwen2.5-3B-Instruct` | 16 | 219.83 | 4831.43 / 4879.19 / 4880.25 | 35.37 | 33.33% | 0 | \$0.4423 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 1 | 37.64 | 59.51 / 93.34 / 1025.16 | 27.20 | 95.83% | 0 | \$2.5827 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 2 | 71.99 | 103.71 / 122.84 / 136.35 | 28.10 | 100.00% | 0 | \$1.3504 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 4 | 129.24 | 151.11 / 202.99 / 203.90 | 30.73 | 100.00% | 0 | \$0.7523 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 8 | 237.91 | 330.32 / 354.97 / 358.17 | 32.95 | 100.00% | 0 | \$0.4086 |
| `vllm_awq_7b_mixed` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 16 | 242.58 | 4442.88 / 4564.98 / 4566.99 | 31.87 | 33.33% | 0 | \$0.4008 |
| `vllm_awq_7b_prefix_on` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 1 | 31.96 | 153.74 / 173.57 / 995.00 | 30.41 | 95.83% | 0 | \$3.0416 |
| `vllm_awq_7b_prefix_on` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 4 | 112.05 | 103.69 / 144.04 / 185.99 | 34.41 | 100.00% | 0 | \$0.8677 |
| `vllm_awq_7b_prefix_on` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 8 | 173.16 | 168.18 / 292.25 / 292.48 | 41.21 | 100.00% | 0 | \$0.5615 |

![Pareto Curve: Output Throughput vs TTFT p99](benchmarks/results/pareto_throughput_vs_ttft.png)

### Visual Summary: Impact & Saturation Knee

```mermaid
xychart-beta
    title "Output Throughput (tok/s) at SLA-Compliant Concurrency (Higher is Better)"
    x-axis ["HF 3B FP16 (c=4)", "vLLM 3B FP16 (c=4)", "vLLM 7B AWQ (c=4)", "vLLM 3B FP16 (c=8)", "vLLM 7B AWQ (c=8)"]
    y-axis "Tokens / sec" 0 --> 260
    bar [79.76, 120.93, 129.24, 218.56, 237.91]
```

```mermaid
xychart-beta
    title "TTFT p50 Latency Cliff — vLLM 7B AWQ (ms, Lower is Better)"
    x-axis ["c=1", "c=2", "c=4", "c=8 (Optimal)", "c=16 (Saturated)"]
    y-axis "TTFT p50 (ms)" 0 --> 4800
    line [59.51, 103.71, 151.11, 330.32, 4442.88]
```

### Engine Telemetry & Quality Gate

| Metric | Measured Value | Notes |
| :--- | :---: | :--- |
| **PagedAttention KV Pool (`3B` FP16)** | **`190,464` tokens** | `2,976` GPU blocks × `block_size=64` |
| **Max Theoretical KV Concurrency (`3B`)** | **`93.0x`** | At `2,048` context length |
| **Preemptions (`3B` FP16, `c=1..16`)** | **`0`** | Zero KV-cache thrashing |
| **Prefix Cache Hit Rate (`mixed` mode)** | **`28.0%`** | `1,984 / 7,085` tokens cached (`sha256`) |
| **AWQ `7B` Quality Gate (`evals/quality_gate.py`)** | **`8 / 8 (100.0%)`** | `136.61 ms` avg latency (math, factual, HTTP, GPU) |

### Key Business & Engineering Takeaways

1. **49.1× lower TTFT p50 (`6,219 → 127 ms`)** and **1.52× throughput** switching from static HF batching to vLLM at `c=4` (`0% → 100%` Goodput, **34% cheaper** per 1M tokens).
2. **INT4 beats FP16 on memory-bandwidth-bound T4 silicon:** `Qwen2.5-7B-Instruct-AWQ` (**2.3× more parameters**) outperformed `Qwen2.5-3B-Instruct` FP16 at `c=8` (`237.91` vs `218.56 tok/s`, **`$0.4086` vs `$0.4448` / 1M tokens** — **2.98× cheaper** than HF baseline).
3. **Clear admission-control knee (`c=8 → c=16`):** Pushing past `c=8` yielded only `+0.6%` (`3B`) / `+2.0%` (`7B`) throughput while spiking TTFT p50 **13.4×–24.2×** and collapsing Goodput from **`100%` to `33.33%`**.
4. **Automatic Prefix Caching slashed RAG TTFT:** Even with a long shared system prompt, `vllm_awq_7b_prefix_on` cut TTFT p50 from `330.32 → 168.18 ms` at `c=8` while keeping `100%` Goodput.

### Honest Caveats & Planned Follow-Ups
- `vllm_fp16_3b` at `c=1` (`11.61 tok/s`, `16.67%` Goodput) reflects cold-start warmup prior to steady state (`c=2` jumped immediately to `61.51 tok/s`, `100%` Goodput).
- `evals/quality_gate.py` (`8/8`) is a lightweight sanity check, not a full MMLU/GSM8K suite.
- `benchmarks/baseline_hf.py` currently includes trailing `pad_token_id` tokens in batch counts, so true vLLM speedup over HF is slightly higher than reported.
- See [docs/architecture.md](docs/architecture.md) and [docs/runbook.md](docs/runbook.md) for T4 VRAM math and troubleshooting.
