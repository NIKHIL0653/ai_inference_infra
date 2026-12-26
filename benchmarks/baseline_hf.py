"""Naive HuggingFace transformers baseline (static batching, FP16) for A/B comparison on T4."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from benchmarks.workloads import generate_workload
from serving_stack.domain.slo import RequestSample, summarize


def run_baseline(args: argparse.Namespace) -> None:
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()

    items = generate_workload(
        args.requests, mode=args.mode, seed=args.seed, max_tokens=args.max_tokens
    )
    prompts = [
        tokenizer.apply_chat_template(it.messages, tokenize=False, add_generation_prompt=True)
        for it in items
    ]

    samples: list[RequestSample] = []
    batch_size = max(1, args.batch_size)
    wall_start = time.monotonic()

    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_items = items[start : start + batch_size]
            t0 = time.monotonic()
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
            in_len = int(inputs["input_ids"].shape[1])
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            torch.cuda.synchronize()
            e2e_ms = (time.monotonic() - t0) * 1000.0
            for idx, item in enumerate(batch_items):
                gen_tokens = int(outputs[idx].shape[0]) - in_len
                tpot_ms = e2e_ms / max(gen_tokens, 1)
                # Static batching emits all tokens at batch end; TTFT ~= E2E for baseline.
                samples.append(
                    RequestSample(
                        status=200,
                        prompt_tokens=item.approx_prompt_tokens,
                        completion_tokens=max(gen_tokens, 0),
                        queue_wait_ms=0.0,
                        ttft_ms=round(e2e_ms, 3),
                        tpot_ms=round(tpot_ms, 3),
                        e2e_ms=round(e2e_ms, 3),
                    )
                )

    wall_s = time.monotonic() - wall_start
    summary = summarize(
        samples,
        wall_s,
        slo_ttft_ms=args.slo_ttft_ms,
        slo_tpot_ms=args.slo_tpot_ms,
        gpu_hourly_cost_usd=args.gpu_hourly_cost,
    )
    payload = {
        "run_name": args.run_name,
        "model": args.model,
        "mode": args.mode,
        "requests_per_level": args.requests,
        "max_tokens": args.max_tokens,
        "slo_ttft_ms": args.slo_ttft_ms,
        "slo_tpot_ms": args.slo_tpot_ms,
        "gpu_hourly_cost_usd": args.gpu_hourly_cost,
        "sweep": [{"concurrency": batch_size, "summary": asdict(summary)}],
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Naive HF transformers static-batch A/B baseline.")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--run-name", default="hf_baseline_fp16_3b")
    p.add_argument("--mode", choices=["mixed", "shared_prefix"], default="mixed")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--slo-ttft-ms", type=float, default=500.0)
    p.add_argument("--slo-tpot-ms", type=float, default=50.0)
    p.add_argument("--gpu-hourly-cost", type=float, default=0.35)
    p.add_argument("--output", required=True)
    run_baseline(p.parse_args())


if __name__ == "__main__":
    main()
