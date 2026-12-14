"""Seeding helpers."""
import random
import zlib

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (if installed) Torch on CPU and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def example_rng(seed: int, subset: str, patient_id: int, epoch: int = 0) -> np.random.Generator:
    """Independent generator for one example.

    Depends only on its arguments, so an example is identical in every run and
    does not change with batch order. Training passes the epoch to re-sample.
    """
    return np.random.default_rng([seed, zlib.crc32(subset.encode()), patient_id, epoch])
