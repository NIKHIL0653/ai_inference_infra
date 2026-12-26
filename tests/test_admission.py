"""Unit tests for TokenBucket, BoundedAdmission, and CircuitBreaker."""

from __future__ import annotations

import asyncio

import pytest

from serving_stack.domain.admission import (
    BoundedAdmission,
    CircuitBreaker,
    CircuitState,
    TokenBucket,
)
from serving_stack.domain.errors import CircuitOpenError, QueueFullError, RateLimitedError


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_token_bucket_refills_and_exhausts() -> None:
    clock = FakeClock()
    bucket = TokenBucket(rate_per_s=2.0, burst=2, clock=clock)
    assert bucket.try_acquire() is True
    assert bucket.try_acquire() is True
    assert bucket.try_acquire() is False
    assert bucket.retry_after_s() == pytest.approx(0.5)

    clock.advance(0.5)
    assert bucket.try_acquire() is True


async def test_bounded_admission_sheds_when_rate_limited() -> None:
    clock = FakeClock()
    bucket = TokenBucket(rate_per_s=1.0, burst=1, clock=clock)
    admission = BoundedAdmission(
        max_in_flight=1,
        max_queue_depth=0,
        queue_wait_timeout_s=0.1,
        rate_limiter=bucket,
        clock=clock,
    )
    await admission.acquire()
    with pytest.raises(RateLimitedError):
        await admission.acquire()
    admission.release()


async def test_bounded_admission_sheds_when_queue_full() -> None:
    clock = FakeClock()
    bucket = TokenBucket(rate_per_s=100.0, burst=100, clock=clock)
    admission = BoundedAdmission(
        max_in_flight=1,
        max_queue_depth=0,
        queue_wait_timeout_s=0.2,
        rate_limiter=bucket,
        clock=clock,
    )
    await admission.acquire()
    with pytest.raises(QueueFullError):
        await admission.acquire()
    admission.release()
    assert admission.snapshot().in_flight == 0


async def test_bounded_admission_queues_and_acquires_on_release() -> None:
    bucket = TokenBucket(rate_per_s=100.0, burst=100)
    admission = BoundedAdmission(
        max_in_flight=1, max_queue_depth=1, queue_wait_timeout_s=1.0, rate_limiter=bucket
    )
    await admission.acquire()

    async def waiter() -> float:
        wait_ms = await admission.acquire()
        admission.release()
        return wait_ms

    task = asyncio.create_task(waiter())
    await asyncio.sleep(0.02)
    assert admission.snapshot().waiting == 1
    admission.release()
    wait_ms = await task
    assert wait_ms >= 0.0


def test_circuit_breaker_transitions_closed_open_half_open_closed() -> None:
    clock = FakeClock()
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=10.0, clock=clock)
    assert cb.state == CircuitState.CLOSED

    cb.record_failure()
    assert cb.state == CircuitState.CLOSED
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    with pytest.raises(CircuitOpenError):
        cb.before_call()

    clock.advance(10.0)
    assert cb.state == CircuitState.HALF_OPEN
    cb.before_call()
    with pytest.raises(CircuitOpenError):
        cb.before_call()

    cb.record_success()
    assert cb.state == CircuitState.CLOSED


def test_circuit_breaker_half_open_failure_reopens() -> None:
    clock = FakeClock()
    cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=5.0, clock=clock)
    cb.record_failure()
    clock.advance(5.0)
    assert cb.state == CircuitState.HALF_OPEN
    cb.before_call()
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
