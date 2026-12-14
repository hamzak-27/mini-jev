"""Metrics on cases small enough to check by hand."""
import json

import numpy as np
import pytest

from minijev import metrics as M
from minijev.config import DataConfig
from minijev.data.decision import NONE_OPTION, build_decision_example
from minijev.decide import choose_action, severe_mass

PROBS = np.array([[0.7, 0.2, 0.1], [0.5, 0.4, 0.1], [0.1, 0.3, 0.6], [0.9, 0.1, 0.0]])
LABELS = np.array([0, 1, 2, 0])  # right, wrong, right, right


def test_ece_by_hand():
    # Two bins: (0, .5] holds .5 (wrong); (.5, 1] holds .7, .6, .9 (all right, mean 2.2/3).
    assert M.ece(PROBS, LABELS, n_bins=2) == pytest.approx(0.25 * 0.5 + 0.75 * (1 - 2.2 / 3))
    assert [b["count"] for b in M.reliability_bins(PROBS, LABELS, 2)] == [1, 3]


def test_ece_extremes():
    certain = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert M.ece(certain, np.array([0, 0])) == 0
    assert M.ece(certain, np.array([1, 1])) == 1


def test_brier_and_nll_by_hand():
    assert M.brier(PROBS, LABELS) == pytest.approx((0.14 + 0.62 + 0.26 + 0.02) / 4)
    assert M.nll(PROBS, LABELS) == pytest.approx(-np.log([0.7, 0.4, 0.6, 0.9]).mean())


def test_top_k():
    assert M.top_k_accuracy(PROBS, LABELS, 1) == 0.75
    assert M.top_k_accuracy(PROBS, LABELS, 2) == 1.0


def test_risk_coverage_by_hand():
    coverage, risk = M.risk_coverage(PROBS, LABELS)  # confidence order: .9, .7, .6, .5 (the wrong one)
    assert coverage.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == [0, 0, 0, 0.25]
    assert M.aurc(PROBS, LABELS) == 0.0625


def test_letter_shares():
    shares = M.letter_shares(PROBS, LABELS)
    assert shares["predicted"] == [0.75, 0, 0.25]
    assert shares["max_deviation"] == 0.25


def test_changed_after_shuffle():
    assert M.changed_after_shuffle(["a", "b", "c", "d"], ["a", "b", "c", "x"]) == 0.25


def test_actions():
    assert choose_action([0.9, 0.1], [4, 3]) == "suggest"
    assert choose_action([0.7, 0.3], [4, 3]) == "escalate"  # not confident
    assert choose_action([0.9, 0.1], [None, 1]) == "reject"
    assert choose_action([0.82, 0.18], [4, 1]) == "escalate"  # severe alternative
    assert choose_action([0.95, 0.05], [1, 4]) == "escalate"  # confident but severe
    assert severe_mass([0.5, 0.3, 0.2], [2, None, 3]) == 0.5


def example(options, label, severities, true_severity, differential, none_case=False):
    return {
        "options": options,
        "label_idx": label,
        "true_condition": "X" if none_case else options[label],
        "true_severity": true_severity,
        "is_none_case": none_case,
        "severity_by_option": severities,
        "differential_over_options": differential,
    }


def test_evaluate_by_hand():
    options, severities = ["Flu", "MI", NONE_OPTION], [4, 1, None]
    examples = [
        example(options, 0, severities, 4, [0.75, 0.25, 0]),  # right, suggested
        example(options, 1, severities, 1, [0.5, 0.5, 0]),  # severe, missed by a suggestion
        example(options, 1, severities, 1, [0.0, 1.0, 0]),  # severe, right, escalated
        example(options, 2, severities, 2, [1.0, 0.0, 0], none_case=True),  # none, right, rejected
        example(options, 0, severities, 4, [1.0, 0.0, 0]),  # wrongly 'none', escalated
    ]
    probs = np.array([[0.9, 0.1, 0], [0.9, 0.1, 0], [0.1, 0.9, 0], [0.1, 0, 0.9], [0.3, 0.1, 0.6]])
    m = M.evaluate(examples, probs)
    assert m["accuracy"] == 0.6
    assert m["none_recall"] == 1.0
    assert m["none_precision"] == 0.5
    assert (m["n_severe"], m["severe_recall"], m["severe_misses"]) == (3, 0.5, 1)
    assert m["actions"] == {"suggest": 0.4, "escalate": 0.4, "reject": 0.2}
    # F1: Flu 1/2, MI 2/3, none 2/3
    assert m["macro_f1"] == pytest.approx((1 / 2 + 2 / 3 + 2 / 3) / 3)
    # Distances: |.9-.75| = .15, .4, .1, skipped, |.75-1| = .25
    assert m["distance_to_differential"] == pytest.approx((0.15 + 0.4 + 0.1 + 0.25) / 4)
    json.dumps(m)


def test_evaluate_on_real_examples(conditions, evidences, heldout, subset):
    def build(name):
        rows = subset(name).head(200).iterrows()
        return [build_decision_example(i, r, name, conditions, evidences, heldout, DataConfig()) for i, r in rows]

    seen, none = build("test_seen"), build("test_none")
    perfect = M.evaluate(seen + none, np.eye(10)[[e["label_idx"] for e in seen + none]])
    for key in ("accuracy", "macro_f1", "none_recall", "none_precision", "severe_recall"):
        assert perfect[key] == 1
    assert perfect["ece"] == perfect["brier"] == perfect["severe_misses"] == 0
    assert M.evaluate(seen, np.full((200, 10), 0.1))["none_recall"] is None
    json.dumps(perfect)


def test_evaluate_rejects_length_mismatch():
    with pytest.raises(ValueError):
        M.evaluate([], np.empty((0, 10)))
