"""LoRA for one linear layer, written out for teaching (Hu et al., 2022).

The experiments use PEFT; tests check that this layer gives the same output.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    """h = W0 x + (alpha / r) B A x, with W0 frozen and only A and B trained."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        like = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.A = nn.Parameter(torch.empty(r, base.in_features, **like))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **like))  # zero: training starts at the base model
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.dropout(x) @ self.A.T @ self.B.T * self.scale

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Return a plain linear layer with W = W0 + scale * B A."""
        base = self.base
        merged = nn.Linear(
            base.in_features,
            base.out_features,
            bias=base.bias is not None,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        merged.weight.copy_(base.weight + self.scale * self.B @ self.A)
        if base.bias is not None:
            merged.bias.copy_(base.bias)
        return merged


def lora_param_count(shapes: list[tuple[int, int]], r: int) -> int:
    """Trainable parameters for adapted layers given as (in_features, out_features)."""
    return sum(r * (n_in + n_out) for n_in, n_out in shapes)
