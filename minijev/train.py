"""A short custom training loop, so the letter-scoring loss stays visible."""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from minijev.calibrate import to_probs
from minijev.config import TrainConfig
from minijev.metrics import nll
from minijev.model.scoring import score_options
from minijev.pipeline import model_input, predict


def soft_targets(example: dict) -> list[float]:
    """DDXPlus differential over the options; all mass on the answer if it has none."""
    target = list(example["differential_over_options"])
    if example["is_none_case"] or target[example["label_idx"]] == 0:
        target = [0.0] * len(target)
        target[example["label_idx"]] = 1.0
    return target


def option_loss(logits: torch.Tensor, examples: list[dict], lam: float = 1.0) -> torch.Tensor:
    """Cross-entropy over the option logits, mixed with KL to the differential when lam < 1.

    Per example: lam * CE + (1 - lam) * KL(target || p). 'None' cases use CE only.
    """
    labels = torch.tensor([e["label_idx"] for e in examples], device=logits.device)
    ce = F.cross_entropy(logits, labels, reduction="none")
    if lam >= 1.0:
        return ce.mean()
    target = torch.tensor([soft_targets(e) for e in examples], device=logits.device, dtype=logits.dtype)
    log_p = F.log_softmax(logits, dim=-1)
    kl = (target * (torch.log(target.clamp_min(1e-12)) - log_p)).sum(dim=-1)
    is_none = torch.tensor([e["is_none_case"] for e in examples], device=logits.device)
    return torch.where(is_none, ce, lam * ce + (1 - lam) * kl).mean()


def _trainable_state(model: Any) -> dict[str, torch.Tensor]:
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}


def train(
    model: Any,
    tokenizer: Any,
    letter_ids: list[int],
    cfg: TrainConfig,
    train_examples: Callable[[int], list[dict]],
    val_examples: list[dict],
    prompt_format: str,
    seed: int = 42,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train the adapters; keep the weights with the best val NLL.

    `train_examples(epoch)` returns that epoch's questions, so findings,
    distractors and letters are re-sampled each epoch. Returns the log and
    timings; the model is left with the best weights loaded.
    """
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    epoch_examples = train_examples(0)
    per_step = cfg.micro_batch * cfg.grad_accum
    total = cfg.epochs * math.ceil(len(epoch_examples) / per_step)
    total = min(total, cfg.max_steps) if cfg.max_steps else total
    warmup = max(1, round(cfg.warmup_frac * total))

    def lr_factor(step: int) -> float:  # linear warm-up, then cosine decay to 0
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    val_labels = np.array([e["label_idx"] for e in val_examples])

    eval_seconds = 0.0

    def validate() -> tuple[float, float]:
        nonlocal eval_seconds
        began = time.perf_counter()
        logits = predict(model, tokenizer, letter_ids, val_examples, prompt_format, cfg.eval_batch)
        probs = to_probs(logits)
        eval_seconds += time.perf_counter() - began
        return nll(probs, val_labels), float((probs.argmax(1) == val_labels).mean())

    rows: list[dict] = []
    best: Optional[dict] = None
    best_nll, best_step = float("inf"), 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    model.train()
    step, epoch, running = 0, 0, []
    while step < total:
        if epoch > 0:
            epoch_examples = train_examples(epoch)
        order = np.random.default_rng([seed, epoch]).permutation(len(epoch_examples))
        for begin in range(0, len(order), per_step):
            group = [epoch_examples[i] for i in order[begin : begin + per_step]]
            loss_sum = 0.0
            for m in range(0, len(group), cfg.micro_batch):
                chunk = group[m : m + cfg.micro_batch]
                inputs = [model_input(tokenizer, e["prompt"], prompt_format) for e in chunk]
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    logits = score_options(model, tokenizer, inputs, letter_ids)
                loss = option_loss(logits, chunk, cfg.soft_label_lambda) * (len(chunk) / len(group))
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            running.append(loss_sum)

            if step % cfg.log_every == 0 or step % cfg.eval_every == 0 or step == total:
                row = {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(np.mean(running)),
                    "lr": scheduler.get_last_lr()[0],
                    "seconds": time.perf_counter() - start,
                    "gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
                }
                running = []
                if step % cfg.eval_every == 0 or step == total:
                    row["val_nll"], row["val_acc"] = validate()
                    model.train()
                    if row["val_nll"] < best_nll:
                        best_nll, best_step, best = row["val_nll"], step, _trainable_state(model)
                rows.append(row)
                extra = f" val_nll {row['val_nll']:.3f} val_acc {row['val_acc']:.3f}" if "val_nll" in row else ""
                log(f"step {step}/{total} loss {row['loss']:.3f} lr {row['lr']:.2e} "
                    f"mem {row['gpu_gb']:.2f} GB {row['seconds']:.0f}s{extra}")
            if step >= total:
                break
        epoch += 1

    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if best is not None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best:
                    p.copy_(best[n].to(p.device))
    model.eval()
    return {
        "log": pd.DataFrame(rows),
        "steps": step,
        "epochs": step * per_step / len(epoch_examples),
        "examples_per_epoch": len(epoch_examples),
        "best_step": best_step,
        "best_val_nll": best_nll,
        "train_seconds": seconds,  # includes validation
        "eval_seconds": eval_seconds,
        "seconds_per_step": (seconds - eval_seconds) / max(step, 1),
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
    }
