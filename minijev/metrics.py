"""All evaluation metrics (spec section 9), computed on the option probabilities.

`probs` is (n, n_options), `labels` is (n,). Calibration metrics are written
out by hand; scikit-learn is used only for F1.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sklearn.metrics import f1_score

from minijev.data.decision import NONE_OPTION
from minijev.decide import SEVERE, choose_action


# --- calibration ---------------------------------------------------------------------


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> list[dict[str, float]]:
    """Count, accuracy and mean top-1 confidence per equal-width bin (empty bins left out)."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    # Bin m covers (m / n_bins, (m + 1) / n_bins].
    index = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)
    return [
        {
            "low": m / n_bins,
            "high": (m + 1) / n_bins,
            "count": int((index == m).sum()),
            "accuracy": float(correct[index == m].mean()),
            "confidence": float(confidence[index == m].mean()),
        }
        for m in np.unique(index)
    ]


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error: mean |accuracy - confidence| over bins, weighted by count."""
    bins = reliability_bins(probs, labels, n_bins)
    return sum(b["count"] * abs(b["accuracy"] - b["confidence"]) for b in bins) / len(labels)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log probability of the correct option."""
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Squared distance to the one-hot answer, summed over options (0 to 2)."""
    return float(((probs - np.eye(probs.shape[1])[labels]) ** 2).sum(axis=1).mean())


def risk_coverage(probs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and error rate when answering only the k most confident examples, k = 1..n."""
    order = np.argsort(-probs.max(axis=1), kind="stable")
    wrong = (probs.argmax(axis=1) != labels)[order]
    k = np.arange(1, len(labels) + 1)
    return k / len(labels), np.cumsum(wrong) / k


def aurc(probs: np.ndarray, labels: np.ndarray) -> float:
    """Area under the risk-coverage curve. Lower is better."""
    return float(risk_coverage(probs, labels)[1].mean())


def distance_to_differential(probs: np.ndarray, examples: list[dict[str, Any]]) -> Optional[float]:
    """Mean total variation between model and DDXPlus differential over the real options.

    Skips 'none' cases and examples whose listed options have no differential mass.
    """
    distances = []
    for p, ex in zip(probs, examples):
        d = np.asarray(ex["differential_over_options"], dtype=float)
        if ex["is_none_case"] or d.sum() == 0:
            continue
        q = np.where([o == NONE_OPTION for o in ex["options"]], 0.0, p)
        if q.sum() > 0:
            distances.append(0.5 * np.abs(q / q.sum() - d).sum())
    return float(np.mean(distances)) if distances else None


# --- decision quality ----------------------------------------------------------------


def top_k_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Share of examples whose correct option is among the k most probable."""
    top = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    return float((top == np.asarray(labels)[:, None]).any(axis=1).mean())


def letter_shares(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """How often each letter is predicted and correct, and the largest gap between the two."""
    k = probs.shape[1]
    predicted = np.bincount(probs.argmax(axis=1), minlength=k) / len(labels)
    true = np.bincount(labels, minlength=k) / len(labels)
    return {
        "predicted": predicted.tolist(),
        "true": true.tolist(),
        "max_deviation": float(np.abs(predicted - true).max()),
    }


def changed_after_shuffle(first: list[str], second: list[str]) -> float:
    """Share of patients whose predicted condition changes when the options are re-shuffled."""
    if len(first) != len(second):
        raise ValueError("both runs must cover the same patients")
    return float(np.mean([a != b for a, b in zip(first, second)]))


def accuracy_real_options(probs: np.ndarray, examples: list[dict[str, Any]]) -> Optional[float]:
    """Accuracy on examples whose answer is listed, choosing among real conditions only.

    Separates "picks the wrong condition" from "abstains with none of these".
    """
    hits = []
    for p, ex in zip(probs, examples):
        if ex["is_none_case"]:
            continue
        masked = np.where([o == NONE_OPTION for o in ex["options"]], -np.inf, p)
        hits.append(int(np.argmax(masked)) == ex["label_idx"])
    return float(np.mean(hits)) if hits else None


def _ratio(part: int, whole: int) -> Optional[float]:
    return part / whole if whole else None


def evaluate(examples: list[dict[str, Any]], probs: np.ndarray) -> dict[str, Any]:
    """Every metric for one set of examples from `build_decision_example`.

    A metric that is undefined for the set (such as 'none' recall without
    'none' cases) is None. 'None' precision is only meaningful on `test_seen`
    and `test_none` pooled.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if len(examples) == 0 or len(examples) != len(probs):
        raise ValueError(f"{len(examples)} examples but {len(probs)} rows of probabilities")
    labels = np.array([e["label_idx"] for e in examples])
    predicted_idx = probs.argmax(axis=1)
    correct = predicted_idx == labels
    answers = [e["options"][i] for e, i in zip(examples, labels)]
    predicted = [e["options"][i] for e, i in zip(examples, predicted_idx)]

    is_none = np.array([e["is_none_case"] for e in examples])
    said_none = np.array([p == NONE_OPTION for p in predicted])
    severe = np.array([e["true_severity"] <= SEVERE for e in examples])
    severe_listed = severe & ~is_none  # recall needs the condition to be an option
    actions = np.array([choose_action(p, e["severity_by_option"]) for p, e in zip(probs, examples)])
    severe_misses = severe & (actions == "suggest") & ~correct

    def action_shares(mask: np.ndarray) -> dict[str, Optional[float]]:
        return {a: _ratio(int((actions[mask] == a).sum()), int(mask.sum())) for a in ("suggest", "escalate", "reject")}

    return {
        "n": len(examples),
        "accuracy": float(correct.mean()),
        "top3_accuracy": top_k_accuracy(probs, labels, 3),
        "accuracy_real_options": accuracy_real_options(probs, examples),
        # Averaged over the answers that occur; 'none of these' is its own class.
        "macro_f1": float(f1_score(answers, predicted, labels=sorted(set(answers)), average="macro", zero_division=0)),
        "none_recall": _ratio(int((said_none & is_none).sum()), int(is_none.sum())),
        "none_precision": _ratio(int((said_none & is_none).sum()), int(said_none.sum())),
        "letters": letter_shares(probs, labels),
        "n_severe": int(severe.sum()),
        "severe_recall": _ratio(int((correct & severe_listed).sum()), int(severe_listed.sum())),
        "severe_misses": int(severe_misses.sum()),
        "severe_miss_rate": _ratio(int(severe_misses.sum()), int(severe.sum())),
        "actions": action_shares(np.ones(len(examples), dtype=bool)),
        "actions_severe": action_shares(severe),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "ece": ece(probs, labels),
        "nll": nll(probs, labels),
        "brier": brier(probs, labels),
        "aurc": aurc(probs, labels),
        "distance_to_differential": distance_to_differential(probs, examples),
    }
