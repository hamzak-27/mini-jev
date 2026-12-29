"""Score the option letters with one forward pass. No text is generated."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor


def score_options(model: Any, tokenizer: Any, prompts: list[str], letter_ids: list[int]) -> Tensor:
    """Logits of the option letters as the next token, shape (batch, n_options).

    Used for training and evaluation, so gradients flow unless the caller
    disables them. Prompts are padded on the left, which puts the token after
    'Answer:' at the last position of every row. `logits_to_keep=1` computes
    that position only: full logits (512 x 151k per prompt) would not fit a T4.
    """
    if tokenizer.padding_side != "left":
        raise ValueError('set tokenizer.padding_side = "left"')
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    logits = model(**batch, logits_to_keep=1, use_cache=False).logits
    return logits[:, -1, letter_ids].float()


def _on_cuda(model: Any) -> bool:
    return next(model.parameters()).device.type == "cuda"


@torch.no_grad()
def predict_logits(
    model: Any, tokenizer: Any, prompts: list[str], letter_ids: list[int], batch_size: int = 32
) -> np.ndarray:
    """Option logits for many prompts, in the order given. Batches are grouped by length.

    On CUDA this runs under fp16 autocast, as training does.
    """
    was_training = model.training
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = np.empty((len(prompts), len(letter_ids)), dtype=np.float64)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        with torch.autocast("cuda", dtype=torch.float16, enabled=_on_cuda(model)):
            logits = score_options(model, tokenizer, [prompts[i] for i in idx], letter_ids)
        out[idx] = logits.cpu().numpy()
    model.train(was_training)
    return out
