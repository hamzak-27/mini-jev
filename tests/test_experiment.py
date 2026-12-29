"""Reshuffling, decide(), latency and the real-options metric, with a tiny random Qwen3."""
import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from minijev.config import DataConfig
from minijev.data.decision import NONE_OPTION, build_decision_example, letter_token_ids, reshuffle_options
from minijev.decide import DecisionModel
from minijev.latency import generation_latency, parse_letter, scoring_latency
from minijev.metrics import accuracy_real_options
from minijev.model.load import load_tokenizer


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer("Qwen/Qwen3-0.6B")


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(config).eval()


@pytest.fixture(scope="module")
def example(conditions, evidences, heldout, subset):
    pid, row = next(subset("test_seen").iterrows())
    return build_decision_example(pid, row, "test_seen", conditions, evidences, heldout, DataConfig())


def test_reshuffle_keeps_everything_but_order(example):
    new = reshuffle_options(example, np.random.default_rng(1))
    assert new["options"] != example["options"] and sorted(new["options"]) == sorted(example["options"])
    assert new["options"][new["label_idx"]] == example["options"][example["label_idx"]]
    old_pairs = dict(zip(example["options"], example["severity_by_option"]))
    assert dict(zip(new["options"], new["severity_by_option"])) == old_pairs
    patient = lambda p: p.split("\nOptions:\n")[0]  # noqa: E731
    assert patient(new["prompt"]) == patient(example["prompt"])
    assert new["prompt"].endswith("\nAnswer:")


def test_accuracy_real_options_ignores_none(example):
    probs = np.full(10, 0.05)
    probs[example["options"].index(NONE_OPTION)] = 0.5
    probs[example["label_idx"]] = 0.1
    assert accuracy_real_options(probs[None], [example]) == 1.0
    assert accuracy_real_options(probs[None], [dict(example, is_none_case=True)]) is None


def test_decide(tiny, tok, conditions, evidences, subset, example):
    model = DecisionModel(tiny, tok, letter_token_ids(tok), conditions, evidences, temperature=2.0)
    row = subset("test_seen").loc[example["patient_id"]]
    out = model.decide(row, example["options"])
    assert set(out["probs"]) == set(example["options"])
    assert sum(out["probs"].values()) == pytest.approx(1)
    assert out["top_prob"] == max(out["probs"].values())
    assert out["action"] in {"suggest", "escalate", "reject"}
    few = model.decide(row, example["options"][:3])
    assert len(few["probs"]) == 3
    with pytest.raises(ValueError):
        model.decide(row, ["Flu?", NONE_OPTION])


def test_latency_runs(tiny, tok):
    prompts = ["A) x\nAnswer:", "Patient: male, 3.\nAnswer:"] * 3
    s = scoring_latency(tiny, tok, prompts, letter_token_ids(tok), batch_size=2, warmup=1)
    assert s["n_batches"] == 3 and s["median_ms"] > 0
    g = generation_latency(tiny, tok, prompts, batch_size=3, warmup=1, max_new_tokens=2)
    assert len(g["letters"]) == 6 and 0 <= g["parse_rate"] <= 1


def test_parse_letter():
    assert parse_letter(" C) GERD") == "C"
    assert parse_letter(" The answer is J.") == "J"
    assert parse_letter(" none") is None
