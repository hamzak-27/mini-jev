"""The task notebook's checks accept the reference answers, flag TODOs and reject wrong answers."""
import numpy as np
import pytest
import torch
from torch import nn
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from minijev import calibrate, metrics
from minijev import notebook_checks as nc
from minijev.data.decision import letter_token_ids
from minijev.model.lora_scratch import LoRALinear
from minijev.model.scoring import score_options

FACTS = {"layers": 28, "q_proj": (1024, 2048), "v_proj": (1024, 1024)}
PROMPTS = ["Answer:", "Patient: female, 45.\nFindings:\n- Do you have a cough? Yes.\nAnswer:"]


def test_trainable_count():
    assert nc.check_trainable_count(1_146_880, FACTS)
    assert nc.check_trainable_count(None, FACTS) is False
    for wrong in (917_504, 40_960, 28 * (1024 * 2048 + 1024 * 1024), 123):
        with pytest.raises(AssertionError, match="Hint"):
            nc.check_trainable_count(wrong, FACTS)


class _Todo(nn.Module):
    def __init__(self, base, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base

    def forward(self, x):
        raise NotImplementedError


class _NoScale(LoRALinear):
    def forward(self, x):
        return self.base(x) + x @ self.A.T @ self.B.T


class _InPlaceMerge(LoRALinear):
    @torch.no_grad()
    def merge(self):
        self.base.weight += self.scale * self.B @ self.A
        return self.base


def test_lora_linear():
    assert nc.check_lora_linear(LoRALinear)
    assert nc.check_lora_linear(_Todo) is False
    with pytest.raises(AssertionError, match="alpha / r"):
        nc.check_lora_linear(_NoScale)
    with pytest.raises(AssertionError, match="in place"):
        nc.check_lora_linear(_InPlaceMerge)


@pytest.fixture(scope="module")
def tiny():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tok.padding_side = "left"
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(config).eval(), tok, letter_token_ids(tok)


def test_score_options(tiny):
    model, tok, ids = tiny
    assert nc.check_score_options(score_options, model, tok, PROMPTS, ids)

    def todo(*args):
        raise NotImplementedError

    def first_position(model, tokenizer, prompts, letter_ids):
        batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        return model(**batch).logits[:, 0, letter_ids]

    def full_vocab(model, tokenizer, prompts, letter_ids):
        batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        return model(**batch).logits[:, -1]

    assert nc.check_score_options(todo, model, tok, PROMPTS, ids) is False
    with pytest.raises(AssertionError, match="last position"):
        nc.check_score_options(first_position, model, tok, PROMPTS, ids)
    with pytest.raises(AssertionError, match="letter tokens"):
        nc.check_score_options(full_vocab, model, tok, PROMPTS, ids)


def test_ece():
    assert nc.check_ece(metrics.ece)

    def todo(probs, labels, n_bins=15):
        raise NotImplementedError

    def unweighted(probs, labels, n_bins=15):
        bins = metrics.reliability_bins(probs, labels, n_bins)
        return float(np.mean([abs(b["accuracy"] - b["confidence"]) for b in bins]))

    assert nc.check_ece(todo) is False
    with pytest.raises(AssertionError, match="share of"):
        nc.check_ece(unweighted)


def test_fit_temperature():
    assert nc.check_fit_temperature(calibrate.fit_temperature)

    def grid(logits, labels):
        ts = np.geomspace(0.05, 20, 400)
        return float(min(ts, key=lambda t: metrics.nll(calibrate.to_probs(logits, t), labels)))

    assert nc.check_fit_temperature(grid)
    with pytest.raises(AssertionError, match="2.5"):
        nc.check_fit_temperature(lambda logits, labels: 1.0)
