"""Deterministic workload generators for variable-length and shared-prefix RAG benchmarks."""

from __future__ import annotations

import random
from dataclasses import dataclass

SHARED_RAG_PREFIX = (
    "You are an enterprise SRE assistant. Answer strictly from the policy below.\n"
    + (
        "Policy section: Maintain P99 TTFT below 500ms and TPOT below 50ms. "
        "Apply bounded queues and return HTTP 429 when KV-cache utilization exceeds 92%. "
        "Log request_id, queue_wait_ms, ttft_ms, tpot_ms, and error_code as structured JSON. "
        "Use float16 on Turing GPUs because native bfloat16 and FlashAttention-2 are unavailable. "
    )
    * 12
)

_TOPICS = (
    "Explain how PagedAttention reduces KV-cache fragmentation in 3 bullet points.",
    "Why does INT4 AWQ quantization improve decode latency on a T4 GPU?",
    "Compare static batching and continuous batching under bursty traffic.",
    "When should an inference gateway return HTTP 429 instead of queueing?",
    "How does automatic prefix caching lower TTFT for multi-turn RAG chat?",
    "What is the difference between TTFT, TPOT, and inter-token latency?",
    "Why is Goodput a better SLA metric than raw tokens per second?",
    "Summarize the trade-offs of chunked prefill when prompts exceed 1000 tokens.",
)


@dataclass(frozen=True)
class PromptItem:
    prompt_id: str
    messages: list[dict[str, str]]
    max_tokens: int
    approx_prompt_tokens: int


def generate_workload(
    count: int,
    *,
    mode: str = "mixed",
    seed: int = 42,
    max_tokens: int = 128,
) -> list[PromptItem]:
    """Generate fixed-seed prompts. Modes: 'mixed' or 'shared_prefix' (for APC testing)."""
    rng = random.Random(seed)
    items: list[PromptItem] = []

    for idx in range(count):
        topic = rng.choice(_TOPICS)
        if mode == "shared_prefix":
            messages = [
                {"role": "system", "content": SHARED_RAG_PREFIX},
                {"role": "user", "content": f"Question {idx}: {topic}"},
            ]
        else:
            repeat = rng.randint(1, 3)
            messages = [{"role": "user", "content": " ".join([topic] * repeat)}]

        approx_tok = max(1, sum(len(m["content"]) for m in messages) // 4)
        items.append(
            PromptItem(
                prompt_id=f"{mode}-{idx:04d}",
                messages=messages,
                max_tokens=max_tokens,
                approx_prompt_tokens=approx_tok,
            )
        )
    return items
