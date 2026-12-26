"""Integration tests for FastAPI gateway using an in-memory httpx MockTransport."""

from __future__ import annotations

import json

import httpx
from fastapi.testclient import TestClient

from serving_stack.config import Settings
from serving_stack.infrastructure.gpu_telemetry import GpuTelemetryCollector
from serving_stack.infrastructure.vllm_client import VllmClient
from serving_stack.transport.gateway import create_app


def _make_mock_app(
    *,
    rate_limit_burst: int = 10,
    max_input_chars: int = 1000,
    backend_status: int = 200,
) -> TestClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(backend_status)
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                sse = (
                    'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"T4"}}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    backend_status,
                    headers={"content-type": "text/event-stream"},
                    content=sse.encode("utf-8"),
                )
            return httpx.Response(
                backend_status,
                json={
                    "id": "chatcmpl-test",
                    "choices": [{"message": {"role": "assistant", "content": "Hello T4"}}],
                },
            )
        return httpx.Response(404)

    settings = Settings(
        rate_limit_rps=50.0,
        rate_limit_burst=rate_limit_burst,
        max_input_chars=max_input_chars,
        max_retries=0,
        enable_gpu_telemetry=False,
    )
    client = VllmClient(
        base_url="http://mock-vllm",
        max_retries=0,
        transport=httpx.MockTransport(handler),
    )
    app = create_app(
        settings=settings,
        client=client,
        gpu_collector=GpuTelemetryCollector(enabled=False),
    )
    return TestClient(app)


def test_healthz_readyz_and_metrics() -> None:
    tc = _make_mock_app()
    assert tc.get("/healthz").json() == {"status": "ok"}
    ready = tc.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["circuit_state"] == "CLOSED"

    metrics = tc.get("/metrics")
    assert metrics.status_code == 200
    assert "gateway_in_flight_requests" in metrics.text


def test_non_streaming_completion_propagates_request_id() -> None:
    tc = _make_mock_app()
    resp = tc.post(
        "/v1/chat/completions",
        headers={"X-Request-ID": "req-custom-1"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-custom-1"
    assert resp.json()["choices"][0]["message"]["content"] == "Hello T4"


def test_streaming_completion_emits_sse_and_records_metrics() -> None:
    tc = _make_mock_app()
    resp = tc.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "stream"}], "stream": True},
    )
    assert resp.status_code == 200
    assert "Hello " in resp.text
    assert "data: [DONE]" in resp.text

    metrics_text = tc.get("/metrics").text
    assert "gateway_ttft_seconds_count 1.0" in metrics_text


def test_input_budget_rejected_with_400() -> None:
    tc = _make_mock_app(max_input_chars=10)
    resp = tc.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "x" * 20}]},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INPUT_BUDGET_EXCEEDED"


def test_backend_error_returns_502() -> None:
    tc = _make_mock_app(backend_status=503)
    resp = tc.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "fail"}]},
    )
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "BACKEND_UNAVAILABLE"
