"""Turn a patient into a lettered multiple-choice question."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import numpy as np

from minijev.config import DataConfig
from minijev.data.ddxplus import Condition, parse_list
from minijev.data.text import format_patient, patient_findings, select_findings
from minijev.seed import example_rng

LETTERS = "ABCDEFGHIJ"
NONE_OPTION = "none of these"


@dataclass(frozen=True)
class SubsetRule:
    """How the options of a subset are built (spec section 6.1)."""

    none_prob: Optional[float]  # None = use the configured training rate
    use_heldout: bool  # may held-out conditions be listed?
    min_other_heldout: int = 0  # held-out distractors that must be listed


SUBSET_RULES = {
    "train_fast": SubsetRule(None, False),
    "train_full": SubsetRule(None, False),
    "val": SubsetRule(None, False),
    "test_seen": SubsetRule(0.0, False),
    "test_unseen": SubsetRule(0.0, True, min_other_heldout=2),
    "test_none": SubsetRule(1.0, True),
}


def format_prompt(patient_text: str, options: list[str]) -> str:
    """Plain prompt. It ends right before the answer letter."""
    lines = "\n".join(f"{letter}) {option}" for letter, option in zip(LETTERS, options))
    return (
        "Decide the most likely condition for this patient.\n"
        f"{patient_text}\nOptions:\n{lines}\nAnswer:"
    )


def reshuffle_options(example: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Same patient text and options, new letter order (letter-bias check)."""
    order = rng.permutation(len(example["options"]))
    patient_text = example["prompt"].split("\nOptions:\n")[0].split("\n", 1)[1]
    options = [example["options"][i] for i in order]
    return {
        **example,
        "prompt": format_prompt(patient_text, options),
        "options": options,
        "label_idx": int(np.flatnonzero(order == example["label_idx"])[0]),
        "severity_by_option": [example["severity_by_option"][i] for i in order],
        "differential_over_options": [example["differential_over_options"][i] for i in order],
    }


def letter_token_ids(tokenizer: Any, letters: str = LETTERS) -> list[int]:
    """Ids of ' A' ... ' J' as they follow 'Answer:'. Raises if any is not one token."""
    prefix = tokenizer.encode("Answer:", add_special_tokens=False)
    ids = []
    for letter in letters:
        full = tokenizer.encode(f"Answer: {letter}", add_special_tokens=False)
        if full[: len(prefix)] != prefix or len(full) != len(prefix) + 1:
            raise ValueError(f"' {letter}' is not a single token after 'Answer:'")
        ids.append(full[-1])
    if len(set(ids)) != len(letters):
        raise ValueError("letter tokens are not distinct")
    return ids


def choose_distractors(
    correct: str,
    differential: list[tuple[str, float]],
    pool: list[str],
    n: int,
    max_hard: int,
    rng: np.random.Generator,
    heldout: frozenset[str] = frozenset(),
    min_heldout: int = 0,
) -> list[str]:
    """`n` wrong conditions: the most likely alternatives first, then random ones."""
    allowed = set(pool) - {correct}
    ranked = sorted(differential, key=lambda kp: kp[1], reverse=True)
    chosen = [k for k, _ in ranked if k in allowed][:max_hard]

    def add_random(candidates: set[str], count: int) -> None:
        options = sorted(candidates - set(chosen))
        chosen.extend(str(k) for k in rng.choice(options, count, replace=False))

    missing = min_heldout - sum(k in heldout for k in chosen)
    if missing > 0:
        add_random(allowed & heldout, missing)
    add_random(allowed, n - len(chosen))
    return chosen


def build_decision_example(
    patient_id: int,
    row: Mapping[str, Any],
    subset: str,
    conditions: dict[str, Condition],
    evidences: dict[str, dict],
    heldout: list[str],
    cfg: DataConfig,
    seed: int = 42,
    epoch: int = 0,
    count_tokens: Optional[Callable[[str], int]] = None,
) -> dict[str, Any]:
    """Build one question. Same arguments give the same example.

    Training passes the epoch to re-sample findings, distractors and letters.
    With `count_tokens`, findings are dropped until the prompt fits
    `cfg.max_tokens`; `n_dropped_findings` records how many.
    """
    rule = SUBSET_RULES[subset]
    rng = example_rng(seed, subset, patient_id, epoch)
    held = frozenset(heldout)
    correct = row["PATHOLOGY"]
    if correct in held and not rule.use_heldout:
        raise ValueError(f"held-out condition {correct!r} in subset {subset}")

    none_prob = cfg.none_prob if rule.none_prob is None else rule.none_prob
    is_none = bool(rng.random() < none_prob)
    differential = [(k, float(p)) for k, p in parse_list(row["DIFFERENTIAL_DIAGNOSIS"])]
    pool = [k for k in conditions if rule.use_heldout or k not in held]
    n_real = cfg.n_options - 1
    keys: list[Optional[str]] = list(
        choose_distractors(
            correct,
            differential,
            pool,
            n_real if is_none else n_real - 1,
            cfg.max_hard_negatives,
            rng,
            held,
            rule.min_other_heldout,
        )
    )
    if not is_none:
        keys.append(correct)
    keys.append(None)  # "none of these"
    keys = [keys[i] for i in rng.permutation(len(keys))]
    options = [NONE_OPTION if k is None else conditions[k].name for k in keys]

    complaint, findings = patient_findings(row, evidences)
    findings = select_findings(findings, cfg.max_findings, rng)
    n_selected = len(findings)
    prompt = format_prompt(format_patient(row, complaint, findings), options)
    while count_tokens is not None and count_tokens(prompt) > cfg.max_tokens:
        if not findings:
            raise ValueError(f"patient {patient_id}: prompt too long without findings")
        findings = findings[:-1]
        prompt = format_prompt(format_patient(row, complaint, findings), options)

    mass = dict(differential)
    weights = [0.0 if k is None else mass.get(k, 0.0) for k in keys]
    total = sum(weights)
    return {
        "patient_id": int(patient_id),
        "prompt": prompt,
        "options": options,
        "label_idx": keys.index(None if is_none else correct),
        "true_condition": conditions[correct].name,
        "true_severity": conditions[correct].severity,  # also known when the condition is not listed
        "is_none_case": is_none,
        "is_heldout_condition": correct in held,
        "severity_by_option": [None if k is None else conditions[k].severity for k in keys],
        "differential_over_options": [w / total for w in weights] if total > 0 else weights,
        "n_dropped_findings": n_selected - len(findings),
    }
