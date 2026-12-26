"""Layer 1 & 5 domain controls: TokenBucket, BoundedAdmission, and CircuitBreaker."""

from __future__ import annotations

import asyncio
import enum
import time
from collections.abc import Callable
from dataclasses import dataclass

from serving_stack.domain.errors import CircuitOpenError, QueueFullError, RateLimitedError

ClockFn = Callable[[], float]


class CircuitState(enum.StrEnum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class TokenBucket:
    """Async-safe token-bucket rate limiter (no external dependencies)."""

    def __init__(
        self,
        rate_per_s: float,
        burst: int,
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._rate_per_s = rate_per_s
        self._capacity = float(burst)
        self._tokens = float(burst)
        self._clock = clock
        self._last_refill = clock()

    def try_acquire(self, cost: float = 1.0) -> bool:
        now = self._clock()
        elapsed = max(0.0, now - self._last_refill)
        self._last_refill = now
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate_per_s)
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    def retry_after_s(self, cost: float = 1.0) -> float:
        deficit = max(0.0, cost - self._tokens)
        return round(deficit / self._rate_per_s, 3) if self._rate_per_s > 0 else 1.0


@dataclass(frozen=True)
class AdmissionSnapshot:
    in_flight: int
    waiting: int


class BoundedAdmission:
    """Caps concurrent GPU requests and waiting queue depth to protect TTFT SLOs."""

    def __init__(
        self,
        max_in_flight: int,
        max_queue_depth: int,
        queue_wait_timeout_s: float,
        rate_limiter: TokenBucket,
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._max_in_flight = max_in_flight
        self._max_queue_depth = max_queue_depth
        self._queue_wait_timeout_s = queue_wait_timeout_s
        self._rate_limiter = rate_limiter
        self._clock = clock
        self._semaphore = asyncio.Semaphore(max_in_flight)
        self._in_flight = 0
        self._waiting = 0

    def snapshot(self) -> AdmissionSnapshot:
        return AdmissionSnapshot(in_flight=self._in_flight, waiting=self._waiting)

    async def acquire(self) -> float:
        """Acquire an execution slot; returns queue wait time in milliseconds."""
        if not self._rate_limiter.try_acquire():
            raise RateLimitedError(
                "Rate limit exceeded",
                retry_after_s=self._rate_limiter.retry_after_s(),
            )

        if self._in_flight >= self._max_in_flight and self._waiting >= self._max_queue_depth:
            raise QueueFullError("Inference queue is full; shedding load", retry_after_s=1.0)

        t0 = self._clock()
        self._waiting += 1
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self._queue_wait_timeout_s)
        except TimeoutError as exc:
            raise QueueFullError("Timed out waiting for inference slot", retry_after_s=1.0) from exc
        finally:
            self._waiting -= 1

        self._in_flight += 1
        return (self._clock() - t0) * 1000.0

    def release(self) -> None:
        if self._in_flight > 0:
            self._in_flight -= 1
            self._semaphore.release()


class CircuitBreaker:
    """Three-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN) for backend protection."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 15.0,
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False

    @property
    def state(self) -> CircuitState:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self._recovery_timeout_s
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_probe_in_flight = False
        return self._state

    def before_call(self) -> None:
        current = self.state
        if current == CircuitState.OPEN:
            raise CircuitOpenError(
                "Backend circuit breaker is OPEN", retry_after_s=self._recovery_timeout_s
            )
        if current == CircuitState.HALF_OPEN:
            if self._half_open_probe_in_flight:
                raise CircuitOpenError("Circuit breaker probe already in flight", retry_after_s=1.0)
            self._half_open_probe_in_flight = True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._half_open_probe_in_flight = False
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self._half_open_probe_in_flight = False
        if self._state == CircuitState.HALF_OPEN:
            self._trip()
            return
        self._failures += 1
        if self._failures >= self._failure_threshold:
            self._trip()

    def _trip(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock()
