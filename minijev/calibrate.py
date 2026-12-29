"""Temperature scaling (Guo et al., 2017) and contextual calibration (Zhao et al., 2021)."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn.functional import cross_entropy

T_MIN, T_MAX = 0.05, 20.0


def to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """softmax(logits / T) over the options."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = np.exp(z - z.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """The T > 0 that minimises the NLL of softmax(logits / T). Fit on `val` only.

    Optimises log T with L-BFGS. If that fails or leaves [T_MIN, T_MAX], uses
    a grid search over the same range.
    """
    z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = cross_entropy(z * torch.exp(-log_t), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(torch.exp(log_t.detach()))
    if np.isfinite(temperature) and T_MIN <= temperature <= T_MAX:
        return temperature
    grid = np.geomspace(T_MIN, T_MAX, 600)
    return float(min(grid, key=lambda t: cross_entropy(z / t, y).item()))


def contextual_calibration(logits: np.ndarray, content_free_logits: np.ndarray) -> np.ndarray:
    """Remove letter bias measured on content-free prompts (E0b).

    Divides each letter's probability by its mean probability on the
    content-free prompts. Returned as logits, so softmax gives the result.
    """
    bias = to_probs(np.atleast_2d(content_free_logits)).mean(axis=0)
    return np.asarray(logits, dtype=np.float64) - np.log(bias)
