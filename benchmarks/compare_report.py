"""Generate Markdown comparison tables and Pareto PNG charts from benchmark JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt(val: float | int | None, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.2f}{suffix}" if isinstance(val, float) else f"{val}{suffix}"


def build_markdown_table(runs: list[dict[str, Any]]) -> str:
    header = (
        "| Run | Model | Conc | Output tok/s | TTFT p50/p95/p99 (ms) | "
        "TPOT p95 (ms) | Goodput % | 429s | Est. $/1M tok |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows: list[str] = []
    for run in runs:
        for entry in run.get("sweep", []):
            s = entry["summary"]
            ttft_str = (
                f"{_fmt(s['ttft_p50_ms'])} / {_fmt(s['ttft_p95_ms'])} / {_fmt(s['ttft_p99_ms'])}"
            )
            cost_str = (
                f"${s['cost_per_1m_output_tokens_usd']:.4f}"
                if s.get("cost_per_1m_output_tokens_usd") is not None
                else "—"
            )
            rows.append(
                f"| `{run['run_name']}` | `{run['model']}` | {entry['concurrency']} | "
                f"{_fmt(s['output_tok_per_s'])} | {ttft_str} | {_fmt(s['tpot_p95_ms'])} | "
                f"{_fmt(s['goodput_pct'], '%')} | {s['rejected_429']} | {cost_str} |"
            )
    return "\n".join([header, *rows])


def plot_pareto(runs: list[dict[str, Any]], output_png: Path) -> None:
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    fig, ax = plt.subplots(figsize=(8, 5))
    for run in runs:
        xs: list[float] = []
        ys: list[float] = []
        labels: list[str] = []
        for entry in run.get("sweep", []):
            s = entry["summary"]
            if s.get("ttft_p99_ms") is not None and s.get("output_tok_per_s") is not None:
                xs.append(float(s["output_tok_per_s"]))
                ys.append(float(s["ttft_p99_ms"]))
                labels.append(f"c={entry['concurrency']}")
        if xs:
            ax.plot(xs, ys, marker="o", label=run["run_name"])
            for x, y, lbl in zip(xs, ys, labels, strict=True):
                ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)

    ax.set_xlabel("Output Throughput (tokens/s) — higher is better")
    ax.set_ylabel("TTFT p99 (ms) — lower is better")
    ax.set_title("LLM Serving Pareto Curve (Single T4 GPU)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def generate_report(input_paths: list[Path], out_md: Path, out_png: Path | None = None) -> str:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in input_paths]
    md = "# T4 LLM Serving Benchmark Report\n\n" + build_markdown_table(runs) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    if out_png is not None:
        plot_pareto(runs, out_png)
    return md


def main() -> None:
    p = argparse.ArgumentParser(description="Render Markdown table & Pareto plot from run JSONs.")
    p.add_argument("--inputs", nargs="+", required=True, help="Paths to benchmark JSON files")
    p.add_argument("--out-md", default="benchmarks/results/summary_table.md")
    p.add_argument("--out-png", default="benchmarks/results/pareto_throughput_vs_ttft.png")
    args = p.parse_args()
    generate_report(
        [Path(x) for x in args.inputs],
        Path(args.out_md),
        Path(args.out_png) if args.out_png else None,
    )


if __name__ == "__main__":
    main()
