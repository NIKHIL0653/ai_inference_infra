"""FastAPI edge gateway: admission control, guardrails, SSE streaming, and Prometheus /metrics."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from serving_stack.config import Settings
from serving_stack.domain.admission import BoundedAdmission, CircuitBreaker, TokenBucket
from serving_stack.domain.errors import InputBudgetError, ServingError
from serving_stack.infrastructure.gpu_telemetry import GpuTelemetryCollector
from serving_stack.infrastructure.logging import configure_logging, get_logger
from serving_stack.infrastructure.vllm_client import VllmClient


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    stream: bool = False


class GatewayMetrics:
    """Isolated Prometheus registry so tests never collide on global collectors."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "gateway_requests_total",
            "Total requests handled by status and error_code",
            ["status", "error_code"],
            registry=self.registry,
        )
        self.rejected_total = Counter(
            "gateway_requests_rejected_total",
            "Requests shed by admission control or guardrails",
            ["reason"],
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "gateway_ttft_seconds",
            "Time to first token in seconds",
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
            registry=self.registry,
        )
        self.tpot_seconds = Histogram(
            "gateway_tpot_seconds",
            "Time per output token in seconds",
            buckets=(0.005, 0.01, 0.02, 0.035, 0.05, 0.1, 0.25, 0.5),
            registry=self.registry,
        )
        self.e2e_seconds = Histogram(
            "gateway_e2e_latency_seconds",
            "End-to-end request latency in seconds",
            buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
            registry=self.registry,
        )
        self.in_flight = Gauge(
            "gateway_in_flight_requests",
            "Currently executing backend requests",
            registry=self.registry,
        )
        self.queue_waiting = Gauge(
            "gateway_queue_waiting_requests",
            "Requests currently queued waiting for a GPU slot",
            registry=self.registry,
        )
        self.gpu_vram_used = Gauge(
            "gpu_vram_used_bytes", "GPU VRAM used bytes", registry=self.registry
        )
        self.gpu_vram_total = Gauge(
            "gpu_vram_total_bytes", "GPU VRAM total bytes", registry=self.registry
        )
        self.gpu_sm_util = Gauge(
            "gpu_sm_utilization_ratio", "GPU SM utilization (0-1)", registry=self.registry
        )
        self.gpu_power_w = Gauge(
            "gpu_power_watts", "GPU power draw in watts", registry=self.registry
        )


def _validate_budgets(req: ChatCompletionRequest, settings: Settings) -> int:
    total_chars = sum(len(m.content) for m in req.messages)
    if total_chars > settings.max_input_chars:
        raise InputBudgetError(
            f"Input length {total_chars} exceeds max_input_chars={settings.max_input_chars}"
        )
    return min(req.max_tokens or settings.max_output_tokens, settings.max_output_tokens)


def create_app(
    settings: Settings | None = None,
    *,
    client: VllmClient | None = None,
    gpu_collector: GpuTelemetryCollector | None = None,
) -> FastAPI:
    """Factory creating the FastAPI admission & observability gateway."""
    cfg = settings or Settings()
    configure_logging(cfg.log_level)
    log = get_logger("serving_stack.gateway")

    rate_limiter = TokenBucket(rate_per_s=cfg.rate_limit_rps, burst=cfg.rate_limit_burst)
    admission = BoundedAdmission(
        max_in_flight=cfg.max_in_flight,
        max_queue_depth=cfg.max_queue_depth,
        queue_wait_timeout_s=cfg.queue_wait_timeout_s,
        rate_limiter=rate_limiter,
    )
    breaker = CircuitBreaker(
        failure_threshold=cfg.cb_failure_threshold,
        recovery_timeout_s=cfg.cb_recovery_timeout_s,
    )
    metrics = GatewayMetrics()
    backend = client or VllmClient(
        base_url=cfg.backend_base_url,
        api_key=cfg.backend_api_key,
        request_timeout_s=cfg.request_timeout_s,
        connect_timeout_s=cfg.connect_timeout_s,
        max_retries=cfg.max_retries,
        retry_base_delay_s=cfg.retry_base_delay_s,
    )
    gpu = gpu_collector or GpuTelemetryCollector(enabled=cfg.enable_gpu_telemetry)

    app = FastAPI(title="T4 LLM Serving Stack Gateway", version="0.1.0")
    app.state.settings = cfg
    app.state.admission = admission
    app.state.breaker = breaker
    app.state.metrics = metrics
    app.state.backend = backend

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next: Any) -> Any:
        # call_next: FastAPI/Starlette middleware callback signature.
        request_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(ServingError)
    async def serving_error_handler(request: Request, exc: ServingError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "unknown")
        headers: dict[str, str] = {"X-Request-ID": request_id}
        if exc.retry_after_s is not None:
            headers["Retry-After"] = str(exc.retry_after_s)
        metrics.requests_total.labels(status=str(exc.http_status), error_code=exc.error_code).inc()
        if exc.http_status == 429:
            metrics.rejected_total.labels(reason=exc.error_code.lower()).inc()
        log.warning(
            "request_rejected",
            request_id=request_id,
            status=exc.http_status,
            error_code=exc.error_code,
            detail=exc.message,
        )
        return JSONResponse(
            status_code=exc.http_status,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "request_id": request_id,
                }
            },
            headers=headers,
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        ok = await backend.healthcheck()
        snap = admission.snapshot()
        return JSONResponse(
            status_code=200 if ok else 503,
            content={
                "status": "ready" if ok else "degraded",
                "circuit_state": breaker.state.value,
                "in_flight": snap.in_flight,
                "waiting": snap.waiting,
            },
        )

    @app.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        snap = admission.snapshot()
        metrics.in_flight.set(snap.in_flight)
        metrics.queue_waiting.set(snap.waiting)
        gpu_snap = gpu.snapshot()
        if gpu_snap.available:
            metrics.gpu_vram_used.set(gpu_snap.vram_used_bytes)
            metrics.gpu_vram_total.set(gpu_snap.vram_total_bytes)
            metrics.gpu_sm_util.set(gpu_snap.sm_util_pct / 100.0)
            metrics.gpu_power_w.set(gpu_snap.power_watts)
        body = generate_latest(metrics.registry).decode("utf-8")
        return PlainTextResponse(content=body, media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, request: Request) -> Any:
        # Return type varies between JSONResponse and StreamingResponse (SSE).
        request_id: str = request.state.request_id
        t0 = time.monotonic()
        max_tokens = _validate_budgets(body, cfg)
        queue_wait_ms = await admission.acquire()

        payload: dict[str, Any] = {
            "model": body.model or cfg.model_name,
            "messages": [m.model_dump() for m in body.messages],
            "max_tokens": max_tokens,
            "temperature": body.temperature,
            "stream": body.stream,
        }

        try:
            breaker.before_call()
        except ServingError:
            admission.release()
            raise

        if not body.stream:
            try:
                result = await backend.complete(payload, request_id)
                breaker.record_success()
                latency_ms = (time.monotonic() - t0) * 1000.0
                metrics.e2e_seconds.observe(latency_ms / 1000.0)
                metrics.requests_total.labels(status="200", error_code="none").inc()
                log.info(
                    "completion_ok",
                    request_id=request_id,
                    model=payload["model"],
                    stream=False,
                    queue_wait_ms=round(queue_wait_ms, 2),
                    latency_ms=round(latency_ms, 2),
                    error_code=None,
                )
                return JSONResponse(content=result, headers={"X-Request-ID": request_id})
            except ServingError as exc:
                breaker.record_failure()
                log.error(
                    "completion_error",
                    request_id=request_id,
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    error_code=exc.error_code,
                )
                raise
            finally:
                admission.release()

        async def event_stream() -> AsyncIterator[str]:
            first_token_t: float | None = None
            chunk_count = 0
            try:
                async for line in backend.stream_complete(payload, request_id):
                    if await request.is_disconnected():
                        log.info("client_disconnected_cancelled", request_id=request_id)
                        break
                    if line.startswith("data:") and line.strip() != "data: [DONE]":
                        if first_token_t is None:
                            first_token_t = time.monotonic()
                            metrics.ttft_seconds.observe(first_token_t - t0)
                        try:
                            parsed = json.loads(line.removeprefix("data:").strip())
                            delta = parsed.get("choices", [{}])[0].get("delta", {})
                            if delta.get("content"):
                                chunk_count += 1
                        except json.JSONDecodeError:
                            pass
                    yield f"{line}\n\n"
                breaker.record_success()
                end_t = time.monotonic()
                e2e_s = end_t - t0
                metrics.e2e_seconds.observe(e2e_s)
                ttft_ms = (first_token_t - t0) * 1000.0 if first_token_t else None
                tpot_ms = (
                    ((end_t - first_token_t) * 1000.0) / max(chunk_count - 1, 1)
                    if first_token_t and chunk_count > 1
                    else None
                )
                if tpot_ms is not None:
                    metrics.tpot_seconds.observe(tpot_ms / 1000.0)
                metrics.requests_total.labels(status="200", error_code="none").inc()
                log.info(
                    "stream_ok",
                    request_id=request_id,
                    model=payload["model"],
                    stream=True,
                    queue_wait_ms=round(queue_wait_ms, 2),
                    ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
                    tpot_ms=round(tpot_ms, 2) if tpot_ms is not None else None,
                    latency_ms=round(e2e_s * 1000.0, 2),
                    chunks=chunk_count,
                    error_code=None,
                )
            except Exception as exc:
                breaker.record_failure()
                code = exc.error_code if isinstance(exc, ServingError) else "STREAM_ERROR"
                metrics.requests_total.labels(status="502", error_code=code).inc()
                log.error(
                    "stream_error",
                    request_id=request_id,
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    error_code=code,
                )
                yield f'data: {{"error": {{"code": "{code}"}}}}\n\n'
            finally:
                admission.release()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"X-Request-ID": request_id, "Cache-Control": "no-cache"},
        )

    return app


app = create_app()
