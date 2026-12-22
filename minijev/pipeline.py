"""Glue shared by scripts and notebooks: build examples, format inputs, score, save."""
from __future__ import annotations

import platform
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import pandas as pd

from minijev.calibrate import to_probs
from minijev.config import Config
from minijev.data import ddxplus, splits
from minijev.data.decision import build_decision_example
from minijev.model.scoring import predict_logits

ANSWER_CUE = "\nAnswer:"


@lru_cache(maxsize=None)
def resources() -> tuple[dict, dict, list]:
    """Conditions, evidences and held-out condition keys (loaded once)."""
    return ddxplus.load_conditions(), ddxplus.load_evidences(), splits.load_heldout()


def model_input(tokenizer: Any, prompt: str, prompt_format: str) -> str:
    """The text the model reads. Both formats end with 'Answer:', so the letter tokens are the same.

    'chat' puts the question in a user turn and pre-fills the assistant turn
    with 'Answer:', with Qwen3's thinking turned off.
    """
    if prompt_format == "plain":
        return prompt
    if prompt_format != "chat":
        raise ValueError(f"unknown prompt format {prompt_format!r}")
    if not prompt.endswith(ANSWER_CUE):
        raise ValueError("prompt must end with 'Answer:'")
    question = prompt[: -len(ANSWER_CUE)]
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return text + ANSWER_CUE.strip()


def build_examples(
    subset: str, cfg: Config, tokenizer: Any = None, epoch: int = 0, limit: Optional[int] = None
) -> list[dict[str, Any]]:
    """Questions for every patient of a subset (or a fixed random `limit` of them).

    With a tokenizer, findings are dropped from prompts longer than
    `cfg.data.max_tokens`.
    """
    conditions, evidences, heldout = resources()
    df = splits.load_subset(subset)
    if limit is not None and limit < len(df):
        df = df.sample(limit, random_state=cfg.seed)
    count = None
    if tokenizer is not None:
        fmt = cfg.data.prompt_format

        def count(prompt: str) -> int:
            return len(tokenizer.encode(model_input(tokenizer, prompt, fmt), add_special_tokens=False))

    return [
        build_decision_example(
            pid, row, subset, conditions, evidences, heldout, cfg.data, seed=cfg.seed, epoch=epoch, count_tokens=count
        )
        for pid, row in df.iterrows()
    ]


def predict(
    model: Any, tokenizer: Any, letter_ids: list[int], examples: list[dict], prompt_format: str, batch_size: int = 32
) -> np.ndarray:
    """Option logits for a list of examples, shape (n, n_options)."""
    inputs = [model_input(tokenizer, e["prompt"], prompt_format) for e in examples]
    return predict_logits(model, tokenizer, inputs, letter_ids, batch_size)


def predictions_frame(examples: list[dict], logits: np.ndarray, temperature: float = 1.0) -> pd.DataFrame:
    """One row per example with logits, probabilities and flags, so every metric can be recomputed."""
    probs = to_probs(logits, temperature)
    keep = ["patient_id", "label_idx", "true_condition", "true_severity", "is_none_case", "is_heldout_condition"]
    df = pd.DataFrame([{k: e[k] for k in keep} for e in examples])
    df["options"] = [e["options"] for e in examples]
    df["severity_by_option"] = [[-1 if s is None else s for s in e["severity_by_option"]] for e in examples]
    df["logits"] = list(np.asarray(logits, dtype=float))
    df["probs"] = list(probs)
    df["pred_idx"] = probs.argmax(axis=1)
    df["temperature"] = temperature
    return df


def env_info() -> str:
    """Library versions and hardware, for env.txt."""
    import peft
    import torch
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return "\n".join(
        [
            f"python {platform.python_version()}",
            f"torch {torch.__version__}",
            f"transformers {transformers.__version__}",
            f"peft {peft.__version__}",
            f"numpy {np.__version__}",
            f"pandas {pd.__version__}",
            f"gpu {gpu}",
            f"cuda {torch.version.cuda}",
        ]
    )
