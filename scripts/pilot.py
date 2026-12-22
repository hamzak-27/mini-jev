"""Pilot run (spec section 8): verify the model, data and timings before any experiment.

Usage:
    python scripts/pilot.py            # on a T4, about 15 minutes
    python scripts/pilot.py --smoke    # tiny version, checks the script runs (CPU is fine)

Writes outputs/pilot/report.md and the files of a normal run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minijev.calibrate import fit_temperature, to_probs  # noqa: E402
from minijev.config import ROOT, load_config  # noqa: E402
from minijev.data import splits  # noqa: E402
from minijev.data.decision import letter_token_ids  # noqa: E402
from minijev.data.text import patient_to_text  # noqa: E402
from minijev.metrics import evaluate  # noqa: E402
from minijev.model.lora_scratch import lora_param_count  # noqa: E402
from minijev.model.load import architecture_facts, attach_lora, count_parameters, load_base, load_tokenizer  # noqa: E402
from minijev.pipeline import build_examples, env_info, model_input, predict, predictions_frame, resources  # noqa: E402
from minijev.seed import set_seed  # noqa: E402
from minijev.train import train  # noqa: E402

FORMATS = ("plain", "chat")
SATURATED = 0.97  # spec: lower max_findings if seen-test accuracy is above this


def headline(m: dict) -> str:
    return f"accuracy {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}, ECE {m['ece']:.3f}, NLL {m['nll']:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny sizes, to check the script runs")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "pilot"))
    args = parser.parse_args()

    cfg = load_config()
    cfg.run_name = "pilot"
    n_compare, n_test, n_val = 200, None, None
    cfg.train.max_steps = args.steps
    if args.smoke:
        cfg.run_name = "pilot_smoke"
        n_compare, n_test, n_val = 6, 12, 12
        cfg.train.max_steps, cfg.train.micro_batch, cfg.train.grad_accum = 3, 2, 1
        cfg.train.eval_size, cfg.train.eval_every, cfg.train.log_every = 6, 3, 1
    out = Path(args.out + ("_smoke" if args.smoke and args.out.endswith("pilot") else ""))
    out.mkdir(parents=True, exist_ok=True)
    report: list[str] = ["# Pilot report", "", "Research and teaching use only. Not a medical device.", ""]
    record: dict = {}

    def say(line: str = "") -> None:
        print(line, flush=True)
        report.append(line)

    set_seed(cfg.seed)
    env = env_info()
    (out / "env.txt").write_text(env + "\n", encoding="utf-8")
    say("## Environment")
    say("```\n" + env + "\n```")

    # 1. Model, architecture and letter tokens
    tokenizer = load_tokenizer(cfg.model.name)
    letter_ids = letter_token_ids(tokenizer)
    sample_prompt = build_examples("test_seen", cfg, limit=1)[0]["prompt"]
    for fmt in FORMATS:  # the letters must be the same single tokens after either format
        text = model_input(tokenizer, sample_prompt, fmt)
        base_ids = tokenizer.encode(text, add_special_tokens=False)
        for letter, lid in zip("ABCDEFGHIJ", letter_ids):
            ids = tokenizer.encode(f"{text} {letter}", add_special_tokens=False)
            assert ids[:-1] == base_ids and ids[-1] == lid, f"letter {letter} differs in {fmt} format"
    record["letter_token_ids"] = letter_ids

    model = load_base(cfg.model)
    facts = architecture_facts(model)
    total_params = count_parameters(model)["total"]
    model = attach_lora(model, cfg.lora)
    trainable = count_parameters(model)["trainable"]
    shapes = [facts[m] for m in cfg.lora.target_modules] * facts["layers"]
    by_hand = lora_param_count(shapes, cfg.lora.r)
    assert trainable == by_hand, f"PEFT reports {trainable} trainable, hand formula {by_hand}"
    record.update(architecture=facts, total_params=total_params, trainable_params=trainable)
    say("## 1. Model")
    say(f"- `{cfg.model.name}`, {cfg.model.dtype}, on {next(model.parameters()).device}")
    say(f"- architecture: {json.dumps(facts)}")
    say(f"- letter token ids ' A'..' J': {letter_ids} (single and distinct in both prompt formats)")
    say(f"- LoRA r={cfg.lora.r} on {cfg.lora.target_modules}: {trainable:,} trainable "
        f"= hand formula {by_hand:,} ({100 * trainable / total_params:.3f}% of {total_params:,})")
    say(f"- full fine-tuning would need about {16 * total_params / 2**30:.1f} GB for weights, gradients "
        f"and Adam states (16 bytes per parameter)")

    # 2. Data
    conditions, evidences, heldout = resources()
    say("\n## 2. Data")
    say(f"- held-out conditions: {', '.join(conditions[k].name for k in heldout)}")
    for name in splits.SUBSET_SOURCE:
        say(f"- {name}: {len(splits.load_subset(name)):,} patients")
    rows = splits.load_subset("test_seen").sample(5, random_state=cfg.seed)
    say("\nFive converted patients (raw evidence codes, then the text the model reads):")
    for pid, row in rows.iterrows():
        text = patient_to_text(row, evidences, cfg.data.max_findings, np.random.default_rng(pid))
        say(f"\n`{row['EVIDENCES'][:160]}...`\n```\n{text}\n```\nTrue condition: {row['PATHOLOGY']}")

    # 3. Zero-shot with both prompt formats
    say("\n## 3. Zero-shot (E0) prompt formats")
    compare = build_examples("test_seen", cfg, tokenizer, limit=n_compare)
    lengths = [len(tokenizer.encode(model_input(tokenizer, e["prompt"], "chat"))) for e in compare]
    say(f"- prompt tokens (chat format, {len(compare)} examples): median {np.median(lengths):.0f}, "
        f"max {max(lengths)}")
    results = {}
    for fmt in FORMATS:
        start = time.perf_counter()
        logits = predict(model, tokenizer, letter_ids, compare, fmt, cfg.train.eval_batch)
        seconds = time.perf_counter() - start
        m = evaluate(compare, to_probs(logits))
        results[fmt] = m
        say(f"- {fmt}: {headline(m)}; letter max deviation {m['letters']['max_deviation']:.3f}; "
            f"{1000 * seconds / len(compare):.1f} ms per example")
    chosen = max(FORMATS, key=lambda f: (results[f]["accuracy"], -results[f]["nll"]))
    cfg.data.prompt_format = chosen
    record["prompt_format"] = {"chosen": chosen, **{f: results[f]["accuracy"] for f in FORMATS}}
    say(f"- chosen: **{chosen}**, used for all runs from now on")

    test = build_examples("test_seen", cfg, tokenizer, limit=n_test)
    val = build_examples("val", cfg, tokenizer, limit=n_val)
    dropped = sum(e["n_dropped_findings"] > 0 for e in test + val)
    say(f"- prompts over {cfg.data.max_tokens} tokens (findings dropped): {dropped} of {len(test) + len(val)}")
    e0_test = predict(model, tokenizer, letter_ids, test, chosen, cfg.train.eval_batch)
    e0_val = predict(model, tokenizer, letter_ids, val, chosen, cfg.train.eval_batch)
    e0 = evaluate(test, to_probs(e0_test))
    say(f"- E0 on all of test_seen ({len(test)}): {headline(e0)}")
    predictions_frame(test, e0_test).to_parquet(out / "predictions_e0_test_seen.parquet")

    # 4. LoRA training
    say(f"\n## 4. LoRA training (E1, {cfg.train.max_steps} steps on {cfg.data.train_subset})")
    eval_set = val[: cfg.train.eval_size]
    result = train(
        model, tokenizer, letter_ids, cfg.train,
        lambda epoch: build_examples(cfg.data.train_subset, cfg, tokenizer, epoch=epoch),
        eval_set, chosen, seed=cfg.seed,
    )
    result["log"].to_csv(out / "train_log.csv", index=False)
    model.save_pretrained(out / "adapter")
    adapter_mb = sum(f.stat().st_size for f in (out / "adapter").rglob("*") if f.is_file()) / 2**20
    summary = {k: v for k, v in result.items() if k != "log"}
    record["training"] = {**summary, "adapter_mb": adapter_mb}
    peak = f"{summary['peak_gpu_gb']:.2f} GB" if summary["peak_gpu_gb"] is not None else "n/a (CPU)"
    say(f"- {summary['steps']} steps ({summary['epochs']:.2f} epochs), "
        f"{summary['seconds_per_step']:.2f} s per step without validation, {summary['train_seconds'] / 60:.1f} min total")
    say(f"- peak GPU memory {peak}; adapter on disk {adapter_mb:.1f} MB; best val NLL "
        f"{summary['best_val_nll']:.3f} at step {summary['best_step']}")

    # 5. Evaluation and the saturation check
    say("\n## 5. Evaluation")
    e1_test = predict(model, tokenizer, letter_ids, test, chosen, cfg.train.eval_batch)
    e1_val = predict(model, tokenizer, letter_ids, val, chosen, cfg.train.eval_batch)
    labels = np.array([e["label_idx"] for e in val])
    t0, t1 = fit_temperature(e0_val, labels), fit_temperature(e1_val, labels)
    e1, e1_t = evaluate(test, to_probs(e1_test)), evaluate(test, to_probs(e1_test, t1))
    assert e1["accuracy"] == e1_t["accuracy"], "temperature scaling changed the accuracy"
    predictions_frame(test, e1_test, t1).to_parquet(out / "predictions_e1_test_seen.parquet")
    record["metrics"] = {"e0_test_seen": e0, "e1_test_seen": e1, "e1_test_seen_T": e1_t, "T_e0": t0, "T_e1": t1}
    say(f"- E0: {headline(e0)}")
    say(f"- E1: {headline(e1)}")
    say(f"- E1 after temperature scaling (T = {t1:.3f}, fitted on val): {headline(e1_t)}")
    say(f"- zero-shot temperature on val: T = {t0:.3f}")
    if e1["accuracy"] > SATURATED:
        say(f"- **accuracy above {SATURATED:.0%}: lower `max_findings` to 4 or 3 and rerun the pilot**")
    else:
        say(f"- accuracy is below {SATURATED:.0%}: keep `max_findings = {cfg.data.max_findings}`")

    cfg.save(out / "config.yaml")
    (out / "metrics.json").write_text(json.dumps(record, indent=2, default=float), encoding="utf-8")
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nWrote {out / 'report.md'}")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
