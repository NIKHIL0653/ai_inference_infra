"""Async SSE concurrency-sweep benchmark runner for the gateway or direct vLLM server."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

from benchmarks.workloads import PromptItem, generate_workload
from serving_stack.domain.slo import RequestSample, summarize
from serving_stack.infrastructure.gpu_telemetry import GpuTelemetryCollector


async def _send_streaming_request(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    item: PromptItem,
    sem: asyncio.Semaphore,
) -> RequestSample:
    payload = {
        "model": model,
        "messages": item.messages,
        "max_tokens": item.max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    q_start = time.monotonic()
    async with sem:
        t0 = time.monotonic()
        queue_wait_ms = (t0 - q_start) * 1000.0
        first_token_t: float | None = None
        last_token_t: float | None = None
        itl_ms: list[float] = []
        completion_tokens = 0
        error_code: str | None = None
        status = 0

        try:
            async with client.stream("POST", url, json=payload) as resp:
                status = resp.status_code
                if status != 200:
                    return RequestSample(
                        status=status,
                        prompt_tokens=item.approx_prompt_tokens,
                        completion_tokens=0,
                        queue_wait_ms=round(queue_wait_ms, 3),
                        ttft_ms=None,
                        tpot_ms=None,
                        e2e_ms=round((time.monotonic() - t0) * 1000.0, 3),
                        error_code=f"HTTP_{status}",
                    )
                async for line in resp.aiter_lines():
                    if not line.startswith("data:") or line.strip() == "data: [DONE]":
                        continue
                    now = time.monotonic()
                    try:
                        parsed: dict[str, Any] = json.loads(line.removeprefix("data:").strip())
                    except json.JSONDecodeError:
                        continue
                    delta = parsed.get("choices", [{}])[0].get("delta", {})
                    if not delta.get("content"):
                        continue
                    completion_tokens += 1
                    if first_token_t is None:
                        first_token_t = now
                    elif last_token_t is not None:
                        itl_ms.append(round((now - last_token_t) * 1000.0, 3))
                    last_token_t = now
        except httpx.HTTPError as exc:
            error_code = type(exc).__name__

        end_t = time.monotonic()
        ttft_ms = round((first_token_t - t0) * 1000.0, 3) if first_token_t else None
        tpot_ms = (
            round(((end_t - first_token_t) * 1000.0) / max(completion_tokens - 1, 1), 3)
            if first_token_t and completion_tokens > 1
            else None
        )
        return RequestSample(
            status=status,
            prompt_tokens=item.approx_prompt_tokens,
            completion_tokens=completion_tokens,
            queue_wait_ms=round(queue_wait_ms, 3),
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            e2e_ms=round((end_t - t0) * 1000.0, 3),
            itl_ms=tuple(itl_ms),
            error_code=error_code,
        )


async def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    concurrencies = [int(c.strip()) for c in args.concurrency.split(",") if c.strip()]
    gpu = GpuTelemetryCollector(enabled=True)
    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    metrics_url = f"{args.base_url.rstrip('/')}/metrics"
    results: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        for c in concurrencies:
            items = generate_workload(
                args.requests,
                mode=args.mode,
                seed=args.seed,
                max_tokens=args.max_tokens,
            )
            sem = asyncio.Semaphore(c)
            gpu_before = gpu.snapshot()
            t0 = time.monotonic()
            samples = await asyncio.gather(
                *[_send_streaming_request(client, url, args.model, item, sem) for item in items]
            )
            wall_s = time.monotonic() - t0
            gpu_after = gpu.snapshot()

            summary = summarize(
                list(samples),
                wall_s,
                slo_ttft_ms=args.slo_ttft_ms,
                slo_tpot_ms=args.slo_tpot_ms,
                gpu_hourly_cost_usd=args.gpu_hourly_cost,
            )

            # Capture raw Prometheus scrape snippet for offline auditability.
            kv_hint: str | None = None
            try:
                m_resp = await client.get(metrics_url, timeout=5.0)
                if m_resp.status_code == 200:
                    interesting = [
                        ln
                        for ln in m_resp.text.splitlines()
                        if any(
                            k in ln
                            for k in (
                                "gpu_cache_usage_perc",
                                "num_preemptions_total",
                                "prefix_cache_hits",
                                "prefix_cache_queries",
                                "gateway_requests_rejected_total",
                            )
                        )
                    ]
                    kv_hint = "\n".join(interesting[:20])
            except httpx.HTTPError:
                pass

            results.append(
                {
                    "concurrency": c,
                    "summary": asdict(summary),
                    "gpu_before": asdict(gpu_before),
                    "gpu_after": asdict(gpu_after),
                    "metrics_excerpt": kv_hint,
                }
            )

    payload: dict[str, Any] = {
        "run_name": args.run_name,
        "model": args.model,
        "mode": args.mode,
        "requests_per_level": args.requests,
        "max_tokens": args.max_tokens,
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "gpu_hourly_cost_usd": args.gpu_hourly_cost,
        "sweep": results,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run async SSE LLM serving concurrency sweep.")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--mode", choices=["mixed", "shared_prefix"], default="mixed")
    p.add_argument("--concurrency", default="1,2,4,8,16")
    p.add_argument("--requests", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--slo-ttft-ms", type=float, default=500.0)
    p.add_argument("--slo-tpot-ms", type=float, default=50.0)
    p.add_argument("--gpu-hourly-cost", type=float, default=0.35)
    p.add_argument("--output", required=True)
    return p.parse_args()


def main() -> None:
    asyncio.run(run_sweep(parse_args()))


if __name__ == "__main__":
    main()
