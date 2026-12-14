import numpy as np
import pytest

from minijev.calibrate import contextual_calibration, fit_temperature, to_probs
from minijev.metrics import ece, nll


@pytest.mark.parametrize("true_t", [0.5, 1.0, 2.5])
def test_recovers_known_temperature(true_t):
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, (20_000, 10))
    labels = np.array([rng.choice(10, p=p) for p in to_probs(logits, true_t)])
    t = fit_temperature(logits, labels)
    assert t == pytest.approx(true_t, rel=0.05)
    before, after = to_probs(logits), to_probs(logits, t)
    assert (before.argmax(1) == after.argmax(1)).all()
    assert nll(after, labels) <= nll(before, labels) + 1e-9
    assert ece(after, labels) < 0.02


def test_perfect_predictions_stay_in_range():
    labels = np.arange(10)
    assert 0.05 <= fit_temperature(np.eye(10) * 5, labels) <= 20


def test_contextual_calibration_removes_letter_bias():
    bias = np.array([2.0, 0.0, 0.0])
    signal = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert (signal + bias).argmax(1).tolist() == [0, 0]
    fixed = to_probs(contextual_calibration(signal + bias, bias))
    np.testing.assert_allclose(fixed, to_probs(signal))
