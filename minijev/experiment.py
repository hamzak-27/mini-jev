"""One experiment run: (train,) score every evaluation subset, calibrate, measure, save.

Zero-shot, contextual calibration and LoRA runs share this code path, so their
numbers are comparable (spec section 13).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

from minijev.calibrate import contextual_calibration, fit_temperature, to_probs
from minijev.config import Config
from minijev.data.decision import LETTERS, NONE_OPTION, format_prompt, letter_token_ids, reshuffle_options
from minijev.decide import DecisionModel
from minijev.latency import generation_latency, scoring_latency
from minijev.metrics import changed_after_shuffle, evaluate
from minijev.model.load import attach_lora, count_parameters, load_base, load_tokenizer
from minijev.pipeline import build_examples, env_info, model_input, predict, predictions_frame, resources
from minijev.seed import set_seed
from minijev.train import train

TEST_SUBSETS = ("test_seen", "test_unseen", "test_none")
CONTENT_FREE = ("Patient: N/A.", "Patient: unknown.", "")  # Zhao et al. 2021
N_CONTENT_FREE_OPTION_LISTS = 100
N_LATENCY = 200
METHODS = ("zero_shot", "contextual", "lora")


def _labels(examples: list[dict]) -> np.ndarray:
    return np.array([e["label_idx"] for e in examples])


def _predicted_conditions(examples: list[dict], logits: np.ndarray) -> list[str]:
    return [e["options"][i] for e, i in zip(examples, logits.argmax(axis=1))]


def content_free_logits(model: Any, tokenizer: Any, letter_ids: list[int], examples: list[dict], fmt: str, batch: int):
    """Letter logits for prompts without a patient, over real option lists (E0b)."""
    prompts = [
        {"prompt": format_prompt(text, e["options"])}
        for e in examples[:N_CONTENT_FREE_OPTION_LISTS]
        for text in CONTENT_FREE
    ]
    return predict(model, tokenizer, letter_ids, prompts, fmt, batch)


def run_experiment(
    cfg: Config, out: Path, latency: bool = False, limit: Optional[int] = None, log: Callable[[str], None] = print
) -> dict[str, Any]:
    """Run `cfg` and write config.yaml, metrics.json, predictions_*.parquet, env.txt (and train_log.csv, adapter)."""
    if cfg.method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    set_seed(cfg.seed)
    cfg.save(out / "config.yaml")
    (out / "env.txt").write_text(env_info() + "\n", encoding="utf-8")
    fmt, batch = cfg.data.prompt_format, cfg.train.eval_batch
    record: dict[str, Any] = {"run": cfg.run_name, "method": cfg.method, "seed": cfg.seed}

    tokenizer = load_tokenizer(cfg.model.name)
    letter_ids = letter_token_ids(tokenizer)
    model = load_base(cfg.model)
    total_params = count_parameters(model)["total"]
    cuda = next(model.parameters()).device.type == "cuda"
    efficiency: dict[str, Any] = {
        "total_params": total_params,
        "full_finetune_gb_estimate": 16 * total_params / 2**30,
    }

    log(f"[{cfg.run_name}] building evaluation examples")
    examples = {s: build_examples(s, cfg, tokenizer, limit=limit) for s in ("val", *TEST_SUBSETS)}
    examples["test_seen_reshuffled"] = [
        reshuffle_options(e, np.random.default_rng([cfg.seed, 1, e["patient_id"]])) for e in examples["test_seen"]
    ]
    dropped = {s: sum(e["n_dropped_findings"] > 0 for e in ex) for s, ex in examples.items()}

    if cfg.method == "lora":
        model = attach_lora(model, cfg.lora)
        efficiency["trainable_params"] = count_parameters(model)["trainable"]
        efficiency["trainable_pct"] = 100 * efficiency["trainable_params"] / total_params
        log(f"[{cfg.run_name}] training {efficiency['trainable_params']:,} parameters")
        result = train(
            model, tokenizer, letter_ids, cfg.train,
            lambda epoch: build_examples(cfg.data.train_subset, cfg, tokenizer, epoch=epoch),
            examples["val"][: cfg.train.eval_size], fmt, seed=cfg.seed, log=log,
        )
        result["log"].to_csv(out / "train_log.csv", index=False)
        record["training"] = {k: v for k, v in result.items() if k != "log"}
        model.save_pretrained(out / "adapter")
        efficiency["adapter_mb"] = sum(f.stat().st_size for f in (out / "adapter").rglob("*") if f.is_file()) / 2**20
        efficiency.update(
            peak_train_gpu_gb=result["peak_gpu_gb"],
            train_seconds=result["train_seconds"],
            seconds_per_step=result["seconds_per_step"],
        )

    log(f"[{cfg.run_name}] scoring {sum(map(len, examples.values())):,} examples")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    logits = {s: predict(model, tokenizer, letter_ids, ex, fmt, batch) for s, ex in examples.items()}
    efficiency["peak_eval_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    if cfg.method == "contextual":
        free = content_free_logits(model, tokenizer, letter_ids, examples["val"], fmt, batch)
        record["content_free_letter_probs"] = to_probs(free).mean(axis=0).tolist()
        logits = {s: contextual_calibration(z, free) for s, z in logits.items()}

    temperature = fit_temperature(logits["val"], _labels(examples["val"]))
    record["temperature"] = temperature
    subsets: dict[str, Any] = {}
    for s in ("val", *TEST_SUBSETS):
        before = evaluate(examples[s], to_probs(logits[s]))
        after = evaluate(examples[s], to_probs(logits[s], temperature))
        assert before["accuracy"] == after["accuracy"], "temperature scaling changed the accuracy"
        subsets[s] = {"before_T": before, "after_T": after, "n_dropped_findings": dropped[s]}
        predictions_frame(examples[s], logits[s], temperature).to_parquet(out / f"predictions_{s}.parquet")
    record["subsets"] = subsets
    pooled = examples["test_seen"] + examples["test_none"]
    pooled_logits = np.concatenate([logits["test_seen"], logits["test_none"]])
    record["pooled_seen_none"] = evaluate(pooled, to_probs(pooled_logits, temperature))
    shuffled = examples["test_seen_reshuffled"]
    record["letter_bias"] = {
        "changed_condition_share": changed_after_shuffle(
            _predicted_conditions(examples["test_seen"], logits["test_seen"]),
            _predicted_conditions(shuffled, logits["test_seen_reshuffled"]),
        ),
        "accuracy_reshuffled": float((logits["test_seen_reshuffled"].argmax(1) == _labels(shuffled)).mean()),
        **subsets["test_seen"]["before_T"]["letters"],
    }

    if latency:
        log(f"[{cfg.run_name}] measuring latency")
        prompts = [model_input(tokenizer, e["prompt"], fmt) for e in examples["test_seen"][:N_LATENCY]]
        lat: dict[str, Any] = {}
        is_lora = cfg.method == "lora"
        for b in (1, 32):
            lat[f"scoring{'_unmerged' if is_lora else ''}_b{b}"] = scoring_latency(model, tokenizer, prompts, letter_ids, b)
        if is_lora and not cfg.model.load_in_4bit:
            probe = predict(model, tokenizer, letter_ids, examples["test_seen"][:32], fmt, batch)
            model = model.merge_and_unload()
            merged = predict(model, tokenizer, letter_ids, examples["test_seen"][:32], fmt, batch)
            lat["merge_max_abs_logit_diff"] = float(np.abs(probe - merged).max())  # fp16 rounding on CUDA
            lat["merge_argmax_agreement"] = float((probe.argmax(1) == merged.argmax(1)).mean())
            for b in (1, 32):
                lat[f"scoring_merged_b{b}"] = scoring_latency(model, tokenizer, prompts, letter_ids, b)
        labels = _labels(examples["test_seen"][:N_LATENCY])
        for b in (1, 32):
            gen = generation_latency(model, tokenizer, prompts, b)
            letters = gen.pop("letters")
            gen["accuracy"] = float(np.mean([p == LETTERS[y] for p, y in zip(letters, labels)]))
            lat[f"generate_b{b}"] = gen
        record["latency"] = lat

    decider = DecisionModel(
        model, tokenizer, letter_ids, *resources()[:2], prompt_format=fmt,
        temperature=temperature, max_findings=cfg.data.max_findings,
    )
    from minijev.data import splits

    demos = []
    for s, n in (("test_seen", 4), ("test_unseen", 2), ("test_none", 2)):
        rows = splits.load_subset(s)
        for e in examples[s][:n]:
            demos.append({
                "subset": s,
                "patient_id": e["patient_id"],
                "true_condition": e["true_condition"],
                "answer_listed": not e["is_none_case"],
                **decider.decide(rows.loc[e["patient_id"]], e["options"], seed=e["patient_id"]),
            })
    (out / "decisions.json").write_text(json.dumps(demos, indent=2), encoding="utf-8")

    record["efficiency"] = efficiency
    record["seconds_total"] = time.perf_counter() - started
    (out / "metrics.json").write_text(json.dumps(record, indent=2, default=float), encoding="utf-8")
    log(summary_table(record))
    return record


def summary_table(record: dict[str, Any]) -> str:
    """Short text summary of a run."""
    lines = [f"\n{record['run']} (method {record['method']}, seed {record['seed']}, T = {record['temperature']:.3f})"]
    lines.append(f"{'subset':<12} {'acc':>6} {'real':>6} {'F1':>6} {'ECE':>6} {'ECE_T':>6} {'NLL_T':>6} {'none':>6}")
    for s, m in record["subsets"].items():
        b, a = m["before_T"], m["after_T"]
        real = "" if b["accuracy_real_options"] is None else f"{b['accuracy_real_options']:.3f}"
        none = "" if b["none_recall"] is None else f"{b['none_recall']:.3f}"
        lines.append(f"{s:<12} {b['accuracy']:>6.3f} {real:>6} {b['macro_f1']:>6.3f} {b['ece']:>6.3f} "
                     f"{a['ece']:>6.3f} {a['nll']:>6.3f} {none:>6}")
    p = record["pooled_seen_none"]
    lines.append(f"none precision (seen + none pooled): {p['none_precision']}")
    lines.append(f"letter bias: {record['letter_bias']['changed_condition_share']:.3f} of predictions change "
                 f"when options are re-shuffled")
    return "\n".join(lines)


__all__ = ["run_experiment", "summary_table", "NONE_OPTION"]
