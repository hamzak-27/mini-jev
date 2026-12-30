"""Load the base model and attach LoRA or DoRA adapters with PEFT."""
from __future__ import annotations

from typing import Any, Optional

import torch

from minijev.config import LoraSettings, ModelConfig


def load_tokenizer(name: str) -> Any:
    """Tokenizer with left padding, which scoring needs."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base(cfg: ModelConfig, device: Optional[str] = None) -> Any:
    """Frozen base model: float32 by default, or 4-bit NF4 for QLoRA (CUDA only)."""
    from transformers import AutoModelForCausalLM

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.load_in_4bit:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.name, quantization_config=quant, dtype=torch.float16, device_map={"": 0}
        )
        # No gradient checkpointing: E1 has none, so E4a differs from E1 only by the quantisation.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(cfg.name, dtype=getattr(torch, cfg.dtype)).to(device)
    model.requires_grad_(False)
    model.config.use_cache = False
    return model


def attach_lora(model: Any, cfg: LoraSettings) -> Any:
    """Wrap the model with trainable adapters. A is random, B is zero, so outputs are unchanged."""
    from peft import LoraConfig, get_peft_model

    lora = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        target_modules=list(cfg.target_modules),
        lora_dropout=cfg.dropout,
        bias="none",
        use_dora=cfg.use_dora,
        use_rslora=cfg.use_rslora,
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


def count_parameters(model: Any) -> dict[str, int]:
    """Trainable and total parameters. 4-bit weights are counted as unpacked values."""
    trainable = total = 0
    for p in model.parameters():
        n = p.numel() * (2 if p.dtype == torch.uint8 else 1)  # bitsandbytes packs two values per byte
        total += n
        trainable += n if p.requires_grad else 0
    return {"trainable": trainable, "total": total}


def architecture_facts(model: Any) -> dict[str, Any]:
    """Shapes from the model itself, to compare with the spec (section 4.2)."""
    c = model.config
    attn = model.get_base_model() if hasattr(model, "get_base_model") else model
    attn = attn.model.layers[0].self_attn
    shape = lambda m: (m.in_features, m.out_features)  # noqa: E731
    base = lambda m: getattr(m, "base_layer", m)  # noqa: E731
    return {
        "hidden_size": c.hidden_size,
        "layers": c.num_hidden_layers,
        "query_heads": c.num_attention_heads,
        "kv_heads": c.num_key_value_heads,
        "head_dim": getattr(c, "head_dim", c.hidden_size // c.num_attention_heads),
        "q_proj": shape(base(attn.q_proj)),
        "k_proj": shape(base(attn.k_proj)),
        "v_proj": shape(base(attn.v_proj)),
        "o_proj": shape(base(attn.o_proj)),
        "vocab_size": c.vocab_size,
    }
