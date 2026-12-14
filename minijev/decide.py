"""The rule that turns option probabilities into an action (spec section 7.6)."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

TAU = 0.8  # minimum confidence to act without a clinician
MAX_SEVERE_MASS = 0.15
SEVERE = 2  # severity 1 or 2 counts as severe (lower = more severe)


def severe_mass(probs: Sequence[float], severities: Sequence[Optional[int]]) -> float:
    """Total probability on severe listed conditions, including the top option."""
    return float(sum(p for p, s in zip(probs, severities) if s is not None and s <= SEVERE))


def choose_action(
    probs: Sequence[float],
    severities: Sequence[Optional[int]],
    tau: float = TAU,
    max_severe_mass: float = MAX_SEVERE_MASS,
) -> str:
    """'suggest', 'reject' (confidently none of these) or 'escalate' (to a clinician).

    `severities` holds one value per option, None for 'none of these'.
    """
    top = int(np.argmax(probs))
    if probs[top] < tau:
        return "escalate"
    if severities[top] is None:
        return "reject"
    return "suggest" if severe_mass(probs, severities) < max_severe_mass else "escalate"
