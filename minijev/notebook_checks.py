"""Checks for the task notebook's exercises.

Each check compares a student's answer with the package's reference version.
An exercise left as TODO (None or NotImplementedError) is reported and skipped,
so "Run all" still works; a wrong answer raises AssertionError with a hint.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import torch
from torch import nn

from minijev import calibrate, metrics
from minijev.model import scoring

TODO = "not implemented yet: the notebook continues with the reference version"


def _todo(name: str) -> bool:
    print(f"[TODO] {name}: {TODO}")
    return False


def _ok(name: str, detail: str = "") -> bool:
    print(f"[OK] {name}" + (f": {detail}" if detail else ""))
    return True


def lora_shapes(facts: dict[str, Any], modules: tuple[str, ...] = ("q_proj", "v_proj")) -> list[tuple[int, int]]:
    """(in_features, out_features) of every adapted layer, from `architecture_facts`."""
    return [tuple(facts[m]) for _ in range(facts["layers"]) for m in modules]


def check_trainable_count(answer: Optional[int], facts: dict[str, Any], r: int = 8) -> bool:
    """Hand count of LoRA parameters for rank r on q_proj and v_proj."""
    name = "trainable parameter count"
    if answer is None:
        return _todo(name)
    expected = sum(r * (n_in + n_out) for n_in, n_out in lora_shapes(facts))
    q_in, q_out = facts["q_proj"]
    v_in, v_out = facts["v_proj"]
    if answer == expected:
        return _ok(name, f"{expected:,}")
    if answer == facts["layers"] * r * 2 * (q_in + q_in):
        hint = f"q_proj and v_proj have different output sizes ({q_out} and {v_out}): Qwen3 uses grouped-query attention"
    elif answer == r * ((q_in + q_out) + (v_in + v_out)):
        hint = f"that is one layer; the model has {facts['layers']}"
    elif answer == facts["layers"] * (q_in * q_out + v_in * v_out):
        hint = "that is the size of the frozen W0 matrices; LoRA trains A (r x in) and B (out x r)"
    else:
        hint = "per layer, A is r x in_features and B is out_features x r, for both q_proj and v_proj"
    raise AssertionError(f"expected {expected:,}, got {answer:,}. Hint: {hint}")


def check_lora_linear(cls: type) -> bool:
    """LoRALinear: unchanged output at init, the right update, and an exact merge."""
    name = "LoRALinear"
    torch.manual_seed(0)
    base = nn.Linear(32, 48)
    w0 = base.weight.detach().clone()
    layer = cls(base, r=4, alpha=8)
    layer.eval()
    x = torch.randn(5, 32)
    try:
        with torch.no_grad():
            out0 = layer(x)
    except NotImplementedError:
        return _todo(name)
    assert out0.shape == (5, 48), f"output shape should be (5, 48), got {tuple(out0.shape)}"
    assert torch.allclose(out0, base(x), atol=1e-6), "with B = 0 the output must equal base(x)"
    trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"A", "B"}, f"only A and B should be trainable, got {sorted(trainable)}"
    with torch.no_grad():
        layer.B.normal_()
        expected = base(x) + (8 / 4) * x @ layer.A.T @ layer.B.T
        got = layer(x)
    assert torch.allclose(got, expected, atol=1e-5), "forward should return W0 x + (alpha / r) * B A x"
    try:
        merged = layer.merge()
    except NotImplementedError:
        print("[OK] LoRALinear.forward")
        return _todo("LoRALinear.merge")
    assert isinstance(merged, nn.Linear), "merge() should return an nn.Linear"
    assert torch.equal(base.weight, w0), "merge() must not change W0 in place: build a new layer"
    with torch.no_grad():
        assert torch.allclose(merged(x), got, atol=1e-5), "merged layer should give the same output as the adapter"
    return _ok(name, "forward and merge match the formula")


def check_score_options(fn: Callable, model: Any, tokenizer: Any, prompts: list[str], letter_ids: list[int]) -> bool:
    """score_options: letter logits at the last position, same as the reference."""
    name = "score_options"
    try:
        with torch.no_grad():
            got = fn(model, tokenizer, prompts, letter_ids)
    except NotImplementedError:
        return _todo(name)
    with torch.no_grad():
        ref = scoring.score_options(model, tokenizer, prompts, letter_ids)
    got = torch.as_tensor(got).float().cpu()
    ref = ref.cpu()
    if got.shape != ref.shape:
        hint = "keep only the letter tokens: logits[:, -1, letter_ids]" if got.ndim == 3 or got.shape[-1] > 100 else ""
        raise AssertionError(f"expected shape {tuple(ref.shape)}, got {tuple(got.shape)}. {hint}")
    if not torch.allclose(got, ref, atol=1e-3, rtol=1e-3):
        raise AssertionError(
            "logits differ from the reference. Hint: use the last position (index -1); padding is on the left, "
            "so it is the token after 'Answer:' in every row. Do not add special tokens."
        )
    return _ok(name, f"{len(prompts)} prompts, shape {tuple(got.shape)}")


def _probs_with_top(top: float, n: int = 10) -> np.ndarray:
    return np.array([top] + [(1 - top) / (n - 1)] * (n - 1))


def check_ece(fn: Callable) -> bool:
    """ECE with 15 equal-width bins on top-1 confidence."""
    name = "ece"
    hand = np.stack([_probs_with_top(0.9)] * 4)
    try:
        value = fn(hand, np.array([0, 0, 1, 1]))
    except NotImplementedError:
        return _todo(name)
    assert value is not None, "ece should return a number"
    assert abs(value - 0.4) < 1e-9, f"4 answers at confidence 0.9, 2 correct: ECE is |0.5 - 0.9| = 0.4, got {value}"
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.full(10, 0.3), size=2000)
    labels = rng.integers(0, 10, size=2000)
    ref = metrics.ece(probs, labels)
    got = fn(probs, labels)
    assert abs(got - ref) < 1e-9, (
        f"expected {ref:.6f}, got {got:.6f}. Hint: weight each bin's |accuracy - confidence| by its share of "
        "examples; bins are (m/15, (m+1)/15], and confidence is the top probability"
    )
    return _ok(name, "matches the hand case and the reference")


def check_fit_temperature(fn: Callable) -> bool:
    """fit_temperature: recovers a known temperature from synthetic logits."""
    name = "fit_temperature"
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 3, size=(3000, 10))
    p = calibrate.to_probs(logits, 2.5)
    labels = np.array([rng.choice(10, p=row) for row in p])
    try:
        t = fn(logits, labels)
    except NotImplementedError:
        return _todo(name)
    assert t is not None and np.isfinite(t) and t > 0, f"T should be a positive number, got {t}"
    ref = calibrate.fit_temperature(logits, labels)
    assert abs(t - ref) / ref < 0.02, (
        f"expected T close to {ref:.3f} (data made with T = 2.5), got {t:.3f}. Hint: minimise the mean NLL of "
        "softmax(logits / T) over T > 0; a grid such as np.geomspace(0.05, 20, 400) is enough"
    )
    return _ok(name, f"T = {t:.3f} (reference {ref:.3f})")
