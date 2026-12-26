"""Async OpenAI-compatible client for vLLM with timeouts and bounded retries."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx

from serving_stack.domain.errors import BackendTimeoutError, BackendUnavailableError


class VllmClient:
    """Forwards chat-completion requests to vLLM with explicit timeouts & backoff."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        *,
        request_timeout_s: float = 60.0,
        connect_timeout_s: float = 5.0,
        max_retries: int = 2,
        retry_base_delay_s: float = 0.25,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._max_retries = max_retries
        self._retry_base_delay_s = retry_base_delay_s
        self._timeout = httpx.Timeout(request_timeout_s, connect=connect_timeout_s)
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=self._headers,
            timeout=self._timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def healthcheck(self) -> bool:
        try:
            resp = await self._client.get("/health", timeout=3.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def complete(self, payload: dict[str, Any], request_id: str) -> dict[str, Any]:
        # dict[str, Any]: OpenAI chat-completions payload/response envelope varies by model options.
        headers = {"X-Request-ID": request_id}
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client.post(
                    "/v1/chat/completions", json=payload, headers=headers
                )
                if resp.status_code >= 500:
                    raise BackendUnavailableError(f"vLLM returned HTTP {resp.status_code}")
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
                return data
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(self._retry_base_delay_s * (2**attempt))
                    continue
                raise BackendTimeoutError("vLLM request timed out") from exc
            except (httpx.ConnectError, httpx.RemoteProtocolError, BackendUnavailableError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(self._retry_base_delay_s * (2**attempt))
                    continue
                raise BackendUnavailableError("vLLM backend unavailable") from exc
            except httpx.HTTPStatusError as exc:
                raise BackendUnavailableError(
                    f"vLLM HTTP error {exc.response.status_code}"
                ) from exc

        raise BackendUnavailableError("vLLM backend unavailable") from last_exc

    async def stream_complete(
        self, payload: dict[str, Any], request_id: str
    ) -> AsyncIterator[str]:
        """Yield raw SSE lines from vLLM; closing the iterator cancels the HTTP stream."""
        headers = {"X-Request-ID": request_id}
        async with self._client.stream(
            "POST", "/v1/chat/completions", json=payload, headers=headers
        ) as resp:
            if resp.status_code >= 500:
                raise BackendUnavailableError(f"vLLM stream returned HTTP {resp.status_code}")
            if resp.status_code >= 400:
                raise BackendUnavailableError(f"vLLM stream HTTP error {resp.status_code}")
            async for line in resp.aiter_lines():
                if line:
                    yield line
