"""Tests for deterministic workload generation and benchmark report rendering."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.compare_report import generate_report
from benchmarks.workloads import SHARED_RAG_PREFIX, generate_workload


def test_generate_workload_is_deterministic_and_supports_shared_prefix() -> None:
    a = generate_workload(4, mode="mixed", seed=7)
    b = generate_workload(4, mode="mixed", seed=7)
    assert a == b

    rag = generate_workload(3, mode="shared_prefix", seed=7)
    assert all(item.messages[0]["content"] == SHARED_RAG_PREFIX for item in rag)


def test_generate_report_renders_markdown_table(tmp_path: Path) -> None:
    sample = {
        "run_name": "demo_run",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "sweep": [
            {
                "concurrency": 4,
                "summary": {
                    "output_tok_per_s": 88.5,
                    "ttft_p50_ms": 120.0,
                    "ttft_p95_ms": 210.0,
                    "ttft_p99_ms": 260.0,
                    "tpot_p95_ms": 31.2,
                    "goodput_pct": 95.0,
                    "rejected_429": 1,
                    "cost_per_1m_output_tokens_usd": 1.0985,
                },
            }
        ],
    }
    in_file = tmp_path / "run.json"
    out_md = tmp_path / "summary.md"
    in_file.write_text(json.dumps(sample), encoding="utf-8")

    md = generate_report([in_file], out_md, out_png=None)
    assert "demo_run" in md
    assert "88.50" in md
    assert "95.00%" in md
    assert out_md.exists()
