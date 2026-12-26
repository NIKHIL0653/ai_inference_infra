"""Deterministic golden prompt quality gate comparing FP16 vs AWQ INT4 accuracy."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

GOLDEN_PROMPTS: tuple[tuple[str, str, str], ...] = (
    ("math-1", "What is 17 * 24? Answer with only the integer.", "408"),
    ("math-2", "What is 144 divided by 12? Answer with only the integer.", "12"),
    ("capital-1", "What is the capital of Japan? Answer with one word.", "Tokyo"),
    ("capital-2", "What is the capital of France? Answer with one word.", "Paris"),
    (
        "http-1",
        "Which HTTP status code means Too Many Requests? Answer with only the number.",
        "429",
    ),
    (
        "http-2",
        "Which HTTP status code means Service Unavailable? Answer with only the number.",
        "503",
    ),
    ("gpu-1", "How many bits are in one FP16 value? Answer with only the integer.", "16"),
    ("gpu-2", "How many bits are in one INT4 value? Answer with only the integer.", "4"),
)


@dataclass(frozen=True)
class EvalItemResult:
    case_id: str
    expected: str
    actual: str
    passed: bool
    latency_ms: float


def run_quality_gate(base_url: str, model: str, output_path: Path) -> dict[str, object]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    results: list[EvalItemResult] = []
    with httpx.Client(timeout=60.0) as client:
        for case_id, prompt, expected in GOLDEN_PROMPTS:
            t0 = time.monotonic()
            resp = client.post(
                url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
            )
            latency_ms = (time.monotonic() - t0) * 1000.0
            resp.raise_for_status()
            text = str(resp.json()["choices"][0]["message"]["content"]).strip()
            passed = expected.lower() in text.lower()
            results.append(
                EvalItemResult(
                    case_id=case_id,
                    expected=expected,
                    actual=text,
                    passed=passed,
                    latency_ms=round(latency_ms, 2),
                )
            )

    passed_count = sum(1 for r in results if r.passed)
    payload: dict[str, object] = {
        "model": model,
        "total": len(results),
        "passed": passed_count,
        "accuracy_pct": round((passed_count / len(results)) * 100.0, 2),
        "avg_latency_ms": round(sum(r.latency_ms for r in results) / len(results), 2),
        "results": [asdict(r) for r in results],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Run golden accuracy gate against an OpenAI endpoint.")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    run_quality_gate(args.base_url, args.model, Path(args.output))


if __name__ == "__main__":
    main()
