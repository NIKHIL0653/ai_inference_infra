"""Pure SLO, latency-percentile, Goodput, and unit-economics calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestSample:
    """Single completed or rejected request observation."""

    status: int
    prompt_tokens: int
    completion_tokens: int
    queue_wait_ms: float
    ttft_ms: float | None
    tpot_ms: float | None
    e2e_ms: float
    itl_ms: tuple[float, ...] = ()
    error_code: str | None = None

    def meets_slo(self, ttft_limit_ms: float, tpot_limit_ms: float) -> bool:
        if self.status != 200 or self.ttft_ms is None or self.tpot_ms is None:
            return False
        return self.ttft_ms <= ttft_limit_ms and self.tpot_ms <= tpot_limit_ms


@dataclass(frozen=True)
class SummaryMetrics:
    total_requests: int
    succeeded: int
    rejected_429: int
    failed_other: int
    wall_time_s: float
    output_tok_per_s: float
    total_tok_per_s: float
    goodput_pct: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    ttft_p99_ms: float | None
    tpot_p50_ms: float | None
    tpot_p95_ms: float | None
    tpot_p99_ms: float | None
    itl_p95_ms: float | None
    e2e_p50_ms: float | None
    e2e_p95_ms: float | None
    e2e_p99_ms: float | None
    queue_wait_p95_ms: float | None
    cost_per_1m_output_tokens_usd: float | None


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank linear-interpolated percentile (returns None on empty input)."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    frac = rank - low
    return round(ordered[low] + frac * (ordered[high] - ordered[low]), 3)


def cost_per_1m_output_tokens(output_tok_per_s: float, gpu_hourly_cost_usd: float) -> float | None:
    """Estimate serving cost per 1M output tokens given steady-state throughput."""
    if output_tok_per_s <= 0 or gpu_hourly_cost_usd < 0:
        return None
    cost_per_s = gpu_hourly_cost_usd / 3600.0
    return round((cost_per_s / output_tok_per_s) * 1_000_000.0, 4)


def summarize(
    samples: list[RequestSample],
    wall_time_s: float,
    *,
    slo_ttft_ms: float = 500.0,
    slo_tpot_ms: float = 50.0,
    gpu_hourly_cost_usd: float = 0.35,
) -> SummaryMetrics:
    """Aggregate raw request samples into recruiter- and SRE-grade metrics."""
    total = len(samples)
    ok = [s for s in samples if s.status == 200]
    rejected = sum(1 for s in samples if s.status == 429)
    failed = total - len(ok) - rejected
    safe_wall = max(wall_time_s, 1e-9)

    out_tokens = sum(s.completion_tokens for s in ok)
    all_tokens = sum(s.prompt_tokens + s.completion_tokens for s in ok)
    out_tps = round(out_tokens / safe_wall, 3)
    all_tps = round(all_tokens / safe_wall, 3)

    slo_ok = sum(1 for s in ok if s.meets_slo(slo_ttft_ms, slo_tpot_ms))
    goodput = round((slo_ok / total) * 100.0, 2) if total > 0 else 0.0

    ttfts = [s.ttft_ms for s in ok if s.ttft_ms is not None]
    tpots = [s.tpot_ms for s in ok if s.tpot_ms is not None]
    itls = [val for s in ok for val in s.itl_ms]
    e2es = [s.e2e_ms for s in ok]
    qwaits = [s.queue_wait_ms for s in samples]

    return SummaryMetrics(
        total_requests=total,
        succeeded=len(ok),
        rejected_429=rejected,
        failed_other=failed,
        wall_time_s=round(wall_time_s, 4),
        output_tok_per_s=out_tps,
        total_tok_per_s=all_tps,
        goodput_pct=goodput,
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p95_ms=percentile(ttfts, 95),
        ttft_p99_ms=percentile(ttfts, 99),
        tpot_p50_ms=percentile(tpots, 50),
        tpot_p95_ms=percentile(tpots, 95),
        tpot_p99_ms=percentile(tpots, 99),
        itl_p95_ms=percentile(itls, 95),
        e2e_p50_ms=percentile(e2es, 50),
        e2e_p95_ms=percentile(e2es, 95),
        e2e_p99_ms=percentile(e2es, 99),
        queue_wait_p95_ms=percentile(qwaits, 95),
        cost_per_1m_output_tokens_usd=cost_per_1m_output_tokens(out_tps, gpu_hourly_cost_usd),
    )
