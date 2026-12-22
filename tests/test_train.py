"""Training loop on a tiny random Qwen3 model with PEFT adapters."""
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from minijev.config import LoraSettings, TrainConfig
from minijev.data.decision import letter_token_ids
from minijev.model.load import attach_lora, count_parameters, load_tokenizer
from minijev.pipeline import model_input
from minijev.train import option_loss, soft_targets, train


def fake_example(i, label, none=False):
    options = [f"opt{k}" for k in range(9)] + ["none of these"]
    differential = [0.0] * 10
    differential[label], differential[(label + 1) % 9] = 0.75, 0.25
    return {
        "prompt": f"Case {i}. Pick {label}.\nAnswer:",
        "options": options,
        "label_idx": 9 if none else label,
        "is_none_case": none,
        "differential_over_options": differential,
    }


def test_soft_targets_and_loss():
    examples = [fake_example(0, 2), fake_example(1, 4, none=True)]
    assert soft_targets(examples[0])[2] == 0.75
    assert soft_targets(examples[1])[9] == 1.0
    logits = torch.randn(2, 10)
    ce = torch.nn.functional.cross_entropy(logits, torch.tensor([2, 9]))
    torch.testing.assert_close(option_loss(logits, examples, 1.0), ce)
    one_hot = [dict(e, differential_over_options=[float(k == e["label_idx"]) for k in range(10)]) for e in examples]
    torch.testing.assert_close(option_loss(logits, one_hot, 0.5), ce)  # KL to one-hot = CE
    assert option_loss(logits, examples, 0.5) != ce


def test_chat_format_ends_with_answer():
    tok = load_tokenizer("Qwen/Qwen3-0.6B")
    text = model_input(tok, "Question\nAnswer:", "chat")
    assert text.startswith("<|im_start|>user\nQuestion<|im_end|>") and text.endswith("</think>\n\nAnswer:")
    with pytest.raises(ValueError):
        model_input(tok, "Question", "chat")


def test_loop_learns_and_keeps_base_frozen():
    torch.manual_seed(0)
    tok = load_tokenizer("Qwen/Qwen3-0.6B")
    config = Qwen3Config(
        vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
    )
    base = Qwen3ForCausalLM(config)
    base.requires_grad_(False)
    frozen = base.model.layers[0].self_attn.q_proj.weight.clone()
    model = attach_lora(base, LoraSettings(r=4, alpha=8, dropout=0.0))
    assert count_parameters(model)["trainable"] == 2 * (4 * (32 + 32) + 4 * (32 + 16))

    examples = [fake_example(i, i % 3) for i in range(12)]
    cfg = TrainConfig(lr=2e-2, micro_batch=4, grad_accum=2, epochs=8, eval_every=6, log_every=6, eval_size=12)
    result = train(model, tok, letter_token_ids(tok), cfg, lambda epoch: examples, examples, "plain", log=lambda s: None)

    log = result["log"]
    assert result["steps"] == 8 * 2  # 12 examples, 8 per step -> 2 steps per epoch
    assert log["val_nll"].min() < log["val_nll"].iloc[0] < 2.4
    assert result["best_val_nll"] == log["val_nll"].min()
    assert torch.equal(model.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight, frozen)
