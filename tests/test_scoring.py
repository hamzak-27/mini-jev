"""Scoring tests: the real Qwen tokenizer with a tiny random Qwen3 model."""
import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from minijev.data.decision import letter_token_ids
from minijev.model.scoring import predict_logits, score_options

PROMPTS = ["Answer:", "Patient: female, 45.\nFindings:\n- Do you have a cough? Yes.\nAnswer:", "A) GERD\nAnswer:"]


@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tok.padding_side = "left"
    return tok


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(config).eval()


@pytest.fixture(scope="module")
def letter_ids(tokenizer):
    return letter_token_ids(tokenizer)


def test_letter_tokens(tokenizer, letter_ids):
    assert len(set(letter_ids)) == 10
    assert [tokenizer.decode([i]) for i in letter_ids] == [f" {c}" for c in "ABCDEFGHIJ"]


def test_matches_full_logits_without_padding(model, tokenizer, letter_ids):
    with torch.no_grad():
        batched = score_options(model, tokenizer, PROMPTS, letter_ids)
        assert batched.shape == (3, 10)
        for row, prompt in zip(batched, PROMPTS):
            full = model(**tokenizer(prompt, return_tensors="pt")).logits
            torch.testing.assert_close(row, full[0, -1, letter_ids], atol=1e-5, rtol=1e-4)


def test_only_last_position_is_computed(model, tokenizer, letter_ids, monkeypatch):
    shapes = []
    hook = model.lm_head.register_forward_hook(lambda m, i, out: shapes.append(tuple(out.shape)))
    score_options(model, tokenizer, PROMPTS, letter_ids)
    hook.remove()
    assert shapes == [(3, 1, 151936)]


def test_predict_keeps_order_and_mode(model, tokenizer, letter_ids):
    model.train()
    out = predict_logits(model, tokenizer, PROMPTS, letter_ids, batch_size=2)
    assert model.training
    model.eval()
    for row, prompt in zip(out, PROMPTS):
        np.testing.assert_allclose(row, predict_logits(model, tokenizer, [prompt], letter_ids)[0], atol=1e-5)


def test_gradients_flow(model, tokenizer, letter_ids):
    score_options(model, tokenizer, PROMPTS, letter_ids).sum().backward()
    assert model.model.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0
    model.zero_grad()


def test_right_padding_rejected(model, letter_ids):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", padding_side="right")
    with pytest.raises(ValueError, match="left"):
        score_options(model, tok, PROMPTS, letter_ids)
