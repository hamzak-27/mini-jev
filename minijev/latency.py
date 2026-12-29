"""Latency per decision: single-pass scoring vs generate-then-parse (spec section 9.4)."""
from __future__ import annotations

import re
import time
from typing import Any, Callable

import numpy as np
import torch

from minijev.model.scoring import score_options

LETTER = re.compile(r"\b([A-J])\b")


def _sync(cuda: bool) -> None:
    if cuda:
        torch.cuda.synchronize()


def _time_batches(run: Callable[[list[str]], Any], prompts: list[str], batch_size: int, warmup: int, cuda: bool):
    """Milliseconds per decision for each batch (batch time / batch size)."""
    batches = [prompts[i : i + batch_size] for i in range(0, len(prompts), batch_size)]
    for i in range(warmup):
        run(batches[i % len(batches)])
    times = []
    for batch in batches:
        _sync(cuda)
        start = time.perf_counter()
        run(batch)
        _sync(cuda)
        times.append(1000 * (time.perf_counter() - start) / len(batch))
    return times


def _summary(times: list[float], batch_size: int) -> dict[str, float]:
    return {
        "batch_size": batch_size,
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "n_batches": len(times),
    }


@torch.no_grad()
def scoring_latency(
    model: Any, tokenizer: Any, prompts: list[str], letter_ids: list[int], batch_size: int = 1, warmup: int = 10
) -> dict[str, float]:
    """One forward pass per batch, scoring the option letters."""
    model.eval()
    cuda = next(model.parameters()).device.type == "cuda"

    def run(batch: list[str]) -> None:
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            score_options(model, tokenizer, batch, letter_ids)

    return _summary(_time_batches(run, prompts, batch_size, warmup, cuda), batch_size)


def parse_letter(text: str) -> str | None:
    """First standalone letter A-J in generated text."""
    match = LETTER.search(text)
    return match.group(1) if match else None


@torch.no_grad()
def generation_latency(
    model: Any, tokenizer: Any, prompts: list[str], batch_size: int = 1, warmup: int = 10, max_new_tokens: int = 16
) -> dict[str, Any]:
    """Baseline: greedy generation of up to 16 tokens, then parse the letter."""
    model.eval()
    cuda = next(model.parameters()).device.type == "cuda"
    letters: list[str | None] = []

    def run(batch: list[str]) -> None:
        inputs = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None, top_k=None,
            )
        texts = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        letters.extend(parse_letter(t) for t in texts)

    times = _time_batches(run, prompts, batch_size, warmup, cuda)
    parsed = letters[-len(prompts) :]  # leave out the warm-up calls
    return {**_summary(times, batch_size), "letters": parsed, "parse_rate": float(np.mean([p is not None for p in parsed]))}
