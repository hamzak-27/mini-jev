"""Turn a DDXPlus patient row into a short English description."""
from __future__ import annotations

from typing import Any, Mapping, Optional

import numpy as np

from minijev.data.ddxplus import parse_list

_WORDS = {"Y": "Yes", "N": "No"}


def _value_text(evidence: dict, value: str) -> Optional[str]:
    """English text for one value, or None if it is the 'NA' placeholder."""
    if value.startswith("V_"):
        text = evidence["value_meaning"][value]["en"]
        return None if text == "NA" else _WORDS.get(text, text)
    return f"{value}/10"  # all raw numbers in DDXPlus are 0-10 scales


def render_finding(evidence: dict, values: list[str]) -> Optional[str]:
    """One evidence with its values as a sentence, or None if it says nothing."""
    question = evidence["question_en"].strip()
    if evidence["data_type"] == "B":
        return f"{question} Yes."
    texts = [t for t in (_value_text(evidence, v) for v in values) if t is not None]
    return f"{question} {', '.join(texts)}." if texts else None


def patient_findings(row: Mapping[str, Any], evidences: dict[str, dict]) -> tuple[str, list[str]]:
    """Return (presenting complaint, all other findings) as English sentences."""
    grouped: dict[str, list[str]] = {}
    for entry in parse_list(row["EVIDENCES"]):
        code, _, value = entry.partition("_@_")
        grouped.setdefault(code, [])
        if value:
            grouped[code].append(value)
    initial = row["INITIAL_EVIDENCE"]
    complaint = render_finding(evidences[initial], grouped.pop(initial, []))
    if complaint is None:
        raise ValueError(f"presenting complaint {initial} has no text")
    rendered = (render_finding(evidences[code], values) for code, values in grouped.items())
    return complaint, [f for f in rendered if f is not None]


def select_findings(findings: list[str], max_findings: Optional[int], rng: np.random.Generator) -> list[str]:
    """Random subset of at most `max_findings`, in random order (None = all)."""
    order = rng.permutation(len(findings))
    return [findings[i] for i in order[:max_findings]]


def format_patient(row: Mapping[str, Any], complaint: str, findings: list[str]) -> str:
    """Assemble header, presenting complaint and findings."""
    sex = {"F": "female", "M": "male"}[row["SEX"]]
    lines = [f"Patient: {sex}, {row['AGE']}.", f"Presenting complaint: {complaint}"]
    if findings:
        lines.append("Findings:")
        lines += [f"- {f}" for f in findings]
    return "\n".join(lines)


def patient_to_text(
    row: Mapping[str, Any],
    evidences: dict[str, dict],
    max_findings: Optional[int] = 6,
    rng: Optional[np.random.Generator] = None,
) -> str:
    """Short English description of one patient within the evidence budget."""
    rng = rng if rng is not None else np.random.default_rng(0)
    complaint, findings = patient_findings(row, evidences)
    return format_patient(row, complaint, select_findings(findings, max_findings, rng))
