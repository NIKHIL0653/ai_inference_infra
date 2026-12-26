"""Unit tests for SLO Goodput, percentile math, and unit-economics calculations."""

from __future__ import annotations

import pytest

from serving_stack.domain.slo import RequestSample, cost_per_1m_output_tokens, percentile, summarize


def test_percentile_handles_empty_single_and_multiple() -> None:
    assert percentile([], 95) is None
    assert percentile([42.0], 99) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)


def test_cost_per_1m_output_tokens() -> None:
    assert cost_per_1m_output_tokens(0.0, 0.35) is None
    # At 100 tok/s on a $0.35/hr T4: ($0.35/3600)/100 * 1e6 ~= $0.9722 / 1M tokens
    assert cost_per_1m_output_tokens(100.0, 0.35) == pytest.approx(0.9722)


def test_summarize_computes_goodput_and_rejections() -> None:
    samples = [
        RequestSample(200, 100, 50, 1.0, 120.0, 20.0, 1120.0, (19.0, 21.0)),
        RequestSample(200, 100, 50, 2.0, 600.0, 25.0, 1850.0, (24.0, 26.0)),  # violates TTFT SLO
        RequestSample(429, 100, 0, 0.0, None, None, 1.0, (), "OVERLOADED"),
    ]
    summary = summarize(samples, wall_time_s=2.0, slo_ttft_ms=500.0, slo_tpot_ms=50.0)
    assert summary.total_requests == 3
    assert summary.succeeded == 2
    assert summary.rejected_429 == 1
    assert summary.failed_other == 0
    assert summary.output_tok_per_s == 50.0
    assert summary.goodput_pct == pytest.approx(33.33)
    assert summary.ttft_p50_ms == 360.0
    assert summary.cost_per_1m_output_tokens_usd is not None
