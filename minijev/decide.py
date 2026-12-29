"""Turn option probabilities into an action (spec section 7.6)."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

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


class DecisionModel:
    """A trained (ideally merged) model behind the `decide(patient_row, options)` interface."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        letter_ids: list[int],
        conditions: dict,
        evidences: dict,
        prompt_format: str = "plain",
        temperature: float = 1.0,
        max_findings: Optional[int] = 6,
        tau: float = TAU,
        max_severe_mass: float = MAX_SEVERE_MASS,
    ):
        self.model, self.tokenizer, self.letter_ids = model, tokenizer, letter_ids
        self.severity = {c.name: c.severity for c in conditions.values()}
        self.evidences = evidences
        self.prompt_format, self.temperature, self.max_findings = prompt_format, temperature, max_findings
        self.tau, self.max_severe_mass = tau, max_severe_mass

    def decide(self, patient_row: Mapping[str, Any], options: list[str], seed: int = 0) -> dict[str, Any]:
        """Probabilities over the declared options in one forward pass, and the action.

        `options` are English condition names and may include 'none of these';
        up to ten, in the order they are shown.
        """
        from minijev.calibrate import to_probs
        from minijev.data.decision import NONE_OPTION, format_prompt
        from minijev.data.text import patient_to_text
        from minijev.model.scoring import predict_logits
        from minijev.pipeline import model_input

        if not 2 <= len(options) <= len(self.letter_ids) or len(set(options)) != len(options):
            raise ValueError(f"need 2 to {len(self.letter_ids)} distinct options")
        unknown = [o for o in options if o != NONE_OPTION and o not in self.severity]
        if unknown:
            raise ValueError(f"unknown conditions: {unknown}")
        text = patient_to_text(patient_row, self.evidences, self.max_findings, np.random.default_rng(seed))
        prompt = model_input(self.tokenizer, format_prompt(text, options), self.prompt_format)
        logits = predict_logits(self.model, self.tokenizer, [prompt], self.letter_ids[: len(options)])[0]
        probs = to_probs(logits, self.temperature)
        severities = [None if o == NONE_OPTION else self.severity[o] for o in options]
        top = int(np.argmax(probs))
        return {
            "top_option": options[top],
            "top_prob": float(probs[top]),
            "probs": {o: float(p) for o, p in zip(options, probs)},
            "severe_mass": severe_mass(probs, severities),
            "action": choose_action(probs, severities, self.tau, self.max_severe_mass),
        }
