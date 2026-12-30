"""Collect every run's metrics into one table and draw the plots of spec section 10.

Usage:
    python scripts/aggregate_results.py [--outputs outputs] [--figures docs/figures] [--tables docs/results]

Writes results.csv (one row per run), summary.md (mean +- std over seeds per experiment)
and fig*.png. A plot whose runs are missing is skipped with a note.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minijev.calibrate import to_probs  # noqa: E402
from minijev.config import ROOT  # noqa: E402
from minijev.metrics import reliability_bins, risk_coverage  # noqa: E402

# Plain style (spec section 10): black and grey, one accent colour.
ACCENT, INK, MUTED, LIGHT = "#257de0", "#191919", "#666666", "#bdbdbd"
MODULE_LABELS = {
    ("q_proj",): "q",
    ("q_proj", "v_proj"): "q,v",
    ("q_proj", "k_proj", "v_proj", "o_proj"): "q,k,v,o",
    ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"): "all linear",
}


def experiment_of(run: str) -> str:
    """Run name without the seed suffix: the unit that seeds are averaged over."""
    return re.sub(r"_seed\d+$", "", run)


def flat_row(run_dir: Path) -> dict[str, Any]:
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    c = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    sub = m["subsets"]
    seen_b, seen_a = sub["test_seen"]["before_T"], sub["test_seen"]["after_T"]
    eff, tr = m.get("efficiency", {}), m.get("training", {})
    lat = m.get("latency", {})
    lora = c["lora"]
    return {
        "run": m["run"],
        "experiment": experiment_of(m["run"]),
        "seed": m["seed"],
        "method": m["method"],
        "model": c["model"]["name"].split("/")[-1],
        "4bit": c["model"]["load_in_4bit"],
        "r": lora["r"] if m["method"] == "lora" else None,
        "modules": MODULE_LABELS.get(tuple(lora["target_modules"]), ",".join(lora["target_modules"]))
        if m["method"] == "lora" else None,
        "dora": lora["use_dora"],
        "max_findings": c["data"]["max_findings"],
        "train_subset": c["data"]["train_subset"],
        "soft_label_lambda": c["train"]["soft_label_lambda"],
        "temperature": m["temperature"],
        "seen_acc": seen_b["accuracy"],
        "seen_acc_real_options": seen_b["accuracy_real_options"],
        "seen_top3": seen_b["top3_accuracy"],
        "seen_macro_f1": seen_b["macro_f1"],
        "seen_ece_before_T": seen_b["ece"],
        "seen_ece_after_T": seen_a["ece"],
        "seen_nll_after_T": seen_a["nll"],
        "seen_brier_after_T": seen_a["brier"],
        "seen_aurc_after_T": seen_a["aurc"],
        "seen_distance_to_differential": seen_a["distance_to_differential"],
        "seen_severe_recall": seen_b["severe_recall"],
        "seen_severe_miss_rate": seen_a["severe_miss_rate"],
        "seen_suggest_share": seen_a["actions"]["suggest"],
        "unseen_acc": sub["test_unseen"]["before_T"]["accuracy"],
        "none_recall": sub["test_none"]["before_T"]["none_recall"],
        "none_precision_pooled": m["pooled_seen_none"]["none_precision"],
        "letter_changed_share": m["letter_bias"]["changed_condition_share"],
        "letter_max_deviation": m["letter_bias"]["max_deviation"],
        "trainable_params": eff.get("trainable_params"),
        "trainable_pct": eff.get("trainable_pct"),
        "adapter_mb": eff.get("adapter_mb"),
        "peak_train_gb": eff.get("peak_train_gpu_gb"),
        "peak_eval_gb": eff.get("peak_eval_gpu_gb"),
        "train_minutes": tr["train_seconds"] / 60 if tr else None,
        "seconds_per_step": tr.get("seconds_per_step"),
        "train_steps": tr.get("steps"),
        "best_step": tr.get("best_step"),
        "latency_merged_b1_ms": lat.get("scoring_merged_b1", lat.get("scoring_b1", {})).get("median_ms"),
        "latency_generate_b1_ms": lat.get("generate_b1", {}).get("median_ms"),
    }


def load_results(outputs: Path) -> pd.DataFrame:
    rows = [flat_row(d) for d in sorted(outputs.iterdir())
            if (d / "metrics.json").exists() and not d.name.endswith("_smoke")]
    if not rows:
        raise SystemExit(f"no finished runs in {outputs}")
    return pd.DataFrame(rows)


SUMMARY_COLUMNS = [
    ("seen_acc", "acc", 3), ("seen_macro_f1", "F1", 3), ("seen_top3", "top3", 3),
    ("seen_ece_before_T", "ECE", 3), ("seen_ece_after_T", "ECE_T", 3), ("temperature", "T", 2),
    ("unseen_acc", "unseen", 3), ("none_recall", "none rec", 3), ("none_precision_pooled", "none prec", 3),
    ("seen_severe_miss_rate", "sev miss", 4), ("letter_changed_share", "shuffle chg", 3),
    ("trainable_params", "params", 0), ("peak_train_gb", "GB", 2), ("train_minutes", "min", 1),
]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds for each experiment (std is blank for one seed)."""
    keys = [k for k, _, _ in SUMMARY_COLUMNS]
    g = df.groupby("experiment", sort=False)
    mean, std = g[keys].mean(), g[keys].std(ddof=1)
    out = mean.add_suffix("_mean").join(std.add_suffix("_std"))
    out.insert(0, "n_seeds", g.size())
    return out


def summary_markdown(summary: pd.DataFrame) -> str:
    head = "| experiment | seeds | " + " | ".join(lab for _, lab, _ in SUMMARY_COLUMNS) + " |"
    lines = [
        "# Results (test_seen unless named; ECE_T, severe misses after temperature scaling)",
        "",
        "Generated by `scripts/aggregate_results.py`. Mean ± std over seeds where there are several.",
        "",
        head,
        "|" + " --- |" * (len(SUMMARY_COLUMNS) + 2),
    ]
    for exp, row in summary.iterrows():
        cells = []
        for key, _, digits in SUMMARY_COLUMNS:
            mu, sd = row[f"{key}_mean"], row[f"{key}_std"]
            if pd.isna(mu):
                cells.append("")
            elif digits == 0:
                cells.append(f"{mu:,.0f}")
            elif pd.isna(sd):
                cells.append(f"{mu:.{digits}f}")
            else:
                cells.append(f"{mu:.{digits}f} ± {sd:.{digits}f}")
        lines.append(f"| {exp} | {int(row['n_seeds'])} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- plots


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8, "axes.axisbelow": True, "savefig.dpi": 160, "savefig.bbox": "tight",
        "lines.linewidth": 2,
    })
    return plt


def _save(fig, path: Path, made: list[str]) -> None:
    fig.savefig(path, facecolor="white")
    fig.clf()
    made.append(path.name)


def _predictions(outputs: Path, run: str, subset: str) -> Optional[pd.DataFrame]:
    p = outputs / run / f"predictions_{subset}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _bar_labels(ax, bars, fmt: str) -> None:
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)


def plot_zero_shot_vs_lora(plt, df, figures, made, notes):
    runs = [("e0_zero_shot", "E0 zero-shot"), ("e0b_contextual", "E0b contextual"), ("e1_lora_default", "E1 LoRA")]
    rows = [df[df.run == r] for r, _ in runs]
    if any(r.empty for r in rows):
        return notes.append("fig1: needs E0, E0b and E1")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (key, title) in zip(axes, [("seen_acc", "Top-1 accuracy"), ("seen_macro_f1", "Macro-F1"),
                                       ("seen_ece_before_T", "ECE (before T, lower is better)")]):
        vals = [float(r[key].iloc[0]) for r in rows]
        bars = ax.bar([lab for _, lab in runs], vals, color=[LIGHT, LIGHT, ACCENT], width=0.6)
        _bar_labels(ax, bars, "{:.2f}")
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.grid(axis="x", visible=False)
    fig.suptitle("LoRA turns a near-chance zero-shot model into a usable one (test_seen)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, figures / "fig1_zero_shot_vs_lora.png", made)


def _rank_points(df: pd.DataFrame) -> pd.DataFrame:
    e2 = df[df.experiment.str.match(r"^e2_r\d+$") | (df.experiment == "e1_lora_default")]
    return e2.groupby("r").agg(acc=("seen_acc", "mean"), sd=("seen_acc", "std"), n=("seen_acc", "size"),
                               params=("trainable_params", "mean")).reset_index()


def plot_rank(plt, df, figures, made, notes):
    pts = _rank_points(df)
    if len(pts) < 3:
        return notes.append("fig2: needs the E2 runs")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.errorbar(pts.r, pts.acc, yerr=pts.sd.fillna(0), color=ACCENT, marker="o", markersize=7, capsize=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(pts.r, [str(int(r)) for r in pts.r])
    ax.set_xlabel("LoRA rank r (alpha = 2r, q and v)")
    ax.set_ylabel("Top-1 accuracy, test_seen")
    seeds = int(pts.n.max())
    best = pts.loc[pts.acc.idxmax()]
    ax.set_title(f"Accuracy vs rank (mean ± std over {seeds} seeds); best at r = {int(best.r)}", loc="left")
    _save(fig, figures / "fig2_accuracy_vs_rank.png", made)


def plot_params(plt, df, figures, made, notes):
    pts = _rank_points(df)
    e3 = df[df.experiment.str.startswith("e3_")]
    if len(pts) < 3 and e3.empty:
        return notes.append("fig3: needs E2 or E3 runs")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(pts.params, pts.acc, color=MUTED, marker="o", markersize=7, label="E2: rank sweep on q,v")
    for _, p in pts.iterrows():
        ax.annotate(f"r={int(p.r)}", (p.params, p.acc), xytext=(0, -14), textcoords="offset points",
                    ha="center", fontsize=8.5, color=MUTED)
    e1 = df[df.run == "e1_lora_default"]
    e3_pts = pd.concat([e3, e1])
    if not e3.empty:
        ax.scatter(e3_pts.trainable_params, e3_pts.seen_acc, color=ACCENT, s=60, zorder=3,
                   edgecolor="white", linewidth=2, label="E3: target modules at r=8")
        for _, p in e3_pts.iterrows():
            ax.annotate(p.modules, (p.trainable_params, p.seen_acc), xytext=(6, 4), textcoords="offset points",
                        fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Top-1 accuracy, test_seen")
    ax.set_title("Accuracy vs trainable parameters", loc="left")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, figures / "fig3_accuracy_vs_params.png", made)


def plot_variants(plt, df, figures, made, notes):
    names = [("e1_lora_default", "LoRA r=8"), ("e4a_qlora_0p6b", "QLoRA 0.6B"), ("e4b_qlora_1p7b", "QLoRA 1.7B"),
             ("e5_dora_r2", "DoRA r=2"), ("e5_dora_r8", "DoRA r=8")]
    rows = [(lab, df[df.run == r].iloc[0]) for r, lab in names if (df.run == r).any()]
    if len(rows) < 2:
        return notes.append("fig4: needs E4 or E5 runs")
    labels = [lab for lab, _ in rows]
    colors = [ACCENT if lab == "LoRA r=8" else LIGHT for lab in labels]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title, fmt in [(axes[0], "seen_acc", "Top-1 accuracy, test_seen", "{:.3f}"),
                                (axes[1], "peak_train_gb", "Peak GPU memory in training (GB)", "{:.1f}")]:
        bars = ax.bar(labels, [float(r[key]) for _, r in rows], color=colors, width=0.6)
        _bar_labels(ax, bars, fmt)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    axes[0].set_ylim(0, 1)
    fig.suptitle("LoRA vs QLoRA vs DoRA", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, figures / "fig4_lora_qlora_dora.png", made)


def plot_reliability(plt, outputs, figures, made, notes):
    e0, e1 = _predictions(outputs, "e0_zero_shot", "test_seen"), _predictions(outputs, "e1_lora_default", "test_seen")
    if e0 is None or e1 is None:
        return notes.append("fig5: needs E0 and E1 predictions")
    panels = [("E0 zero-shot, before T", e0, 1.0), ("E1 LoRA, before T", e1, 1.0),
              (f"E1 LoRA, after T = {e1.temperature.iloc[0]:.2f}", e1, float(e1.temperature.iloc[0]))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (title, d, t) in zip(axes, panels):
        probs = to_probs(np.stack(d.logits.to_numpy()), t)
        labels = d.label_idx.to_numpy()
        bins = reliability_bins(probs, labels)
        mids = [(b["low"] + b["high"]) / 2 for b in bins]
        acc = [b["accuracy"] for b in bins]
        conf = [b["confidence"] for b in bins]
        width = 1 / 15
        ax.bar(mids, acc, width=width * 0.92, color=ACCENT, label="accuracy")
        ax.bar(mids, np.array(conf) - np.array(acc), bottom=acc, width=width * 0.92, color="none",
               edgecolor=MUTED, hatch="///", linewidth=0.8, label="gap to confidence")
        ax.plot([0, 1], [0, 1], color=INK, linewidth=1, linestyle="--")
        ece = sum(b["count"] * abs(b["accuracy"] - b["confidence"]) for b in bins) / len(labels)
        ax.set_title(f"{title}\nECE = {ece:.3f}", loc="left", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.15)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_xlabel("Top-1 confidence")
        for b, m in zip(bins, mids):
            ax.annotate(str(b["count"]), (m, max(b["accuracy"], b["confidence"])), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=MUTED,
                        rotation=90)
    axes[0].set_ylabel("Accuracy in bin")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)
    fig.suptitle("Reliability on test_seen (15 bins; numbers are bin counts)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, figures / "fig5_reliability.png", made)


def plot_risk_coverage(plt, outputs, figures, made, notes):
    series = [("test_seen", ACCENT), ("test_unseen", MUTED)]
    data = [(s, c, _predictions(outputs, "e1_lora_default", s)) for s, c in series]
    if any(d is None for _, _, d in data):
        return notes.append("fig6: needs E1 predictions")
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for subset, color, d in data:
        probs = np.stack(d.probs.to_numpy())  # stored after temperature scaling
        cov, risk = risk_coverage(probs, d.label_idx.to_numpy())
        ax.plot(cov, risk, color=color)
        ax.annotate(f"{subset}  (error {risk[-1]:.2f} at full coverage)", (1, risk[-1]), xytext=(-6, 6),
                    textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, None)
    ax.set_xlabel("Coverage (share of patients answered, most confident first)")
    ax.set_ylabel("Error rate on answered")
    ax.set_title("Risk–coverage for E1 after temperature scaling", loc="left")
    _save(fig, figures / "fig6_risk_coverage.png", made)


def plot_latency(plt, outputs, figures, made, notes):
    p = outputs / "e1_lora_default" / "metrics.json"
    lat = json.loads(p.read_text(encoding="utf-8")).get("latency") if p.exists() else None
    if not lat or "scoring_merged_b1" not in lat:
        return notes.append("fig7: needs E1 latency")
    kinds = [("scoring_merged", "Scoring, merged"), ("scoring_unmerged", "Scoring, unmerged"),
             ("generate", "Generate + parse")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9))
    for ax, b in zip(axes, (1, 32)):
        vals = [lat[f"{k}_b{b}"]["median_ms"] for k, _ in kinds]
        bars = ax.barh([lab for _, lab in kinds], vals, color=[ACCENT, LIGHT, LIGHT], height=0.6)
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.0f} ms", (v, bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.2)
        ax.set_title(f"Batch size {b}", loc="left")
        ax.set_xlabel("Median ms per decision (T4)")
        ax.grid(axis="y", visible=False)
    ratio = lat["generate_b1"]["median_ms"] / lat["scoring_merged_b1"]["median_ms"]
    fig.suptitle(f"One forward pass is {ratio:.0f}× faster than generating the answer (batch 1)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, figures / "fig7_latency.png", made)


def plot_confusions(plt, outputs, figures, made, notes, top: int = 15):
    d = _predictions(outputs, "e1_lora_default", "test_seen")
    if d is None:
        return notes.append("fig8: needs E1 predictions")
    pred = [o[i] for o, i in zip(d.options, d.pred_idx)]
    wrong = pd.DataFrame({"true": d.true_condition, "pred": pred})
    wrong = wrong[wrong.true != wrong.pred]
    pairs = wrong.value_counts().head(top).iloc[::-1]
    per_class = d.true_condition.value_counts()
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(pairs) + 1.2))
    labels = [f"{t}  →  {p}" for t, p in pairs.index]
    bars = ax.barh(labels, pairs.to_numpy(), color=ACCENT, height=0.65)
    for bar, (t, _), v in zip(bars, pairs.index, pairs.to_numpy()):
        ax.annotate(f"{v} of {per_class[t]}", (v, bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8.5)
    ax.set_xlabel("Patients (test_seen)")
    ax.set_xlim(0, pairs.max() * 1.25)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"E1: the {len(pairs)} most frequent confusions (true → predicted)", loc="left")
    _save(fig, figures / "fig8_confusions.png", made)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default=str(ROOT / "outputs"))
    parser.add_argument("--figures", default=str(ROOT / "docs" / "figures"))
    parser.add_argument("--tables", default=str(ROOT / "docs" / "results"))
    args = parser.parse_args()
    outputs, figures, tables = Path(args.outputs), Path(args.figures), Path(args.tables)
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    df = load_results(outputs)
    df.to_csv(tables / "results.csv", index=False)
    summary = summarise(df)
    (tables / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    print(summary_markdown(summary))

    plt = _plt()
    made: list[str] = []
    notes: list[str] = []
    plot_zero_shot_vs_lora(plt, df, figures, made, notes)
    plot_rank(plt, df, figures, made, notes)
    plot_params(plt, df, figures, made, notes)
    plot_variants(plt, df, figures, made, notes)
    plot_reliability(plt, outputs, figures, made, notes)
    plot_risk_coverage(plt, outputs, figures, made, notes)
    plot_latency(plt, outputs, figures, made, notes)
    plot_confusions(plt, outputs, figures, made, notes)
    print(f"{len(df)} runs; wrote {', '.join(made) or 'no plots'} to {figures}")
    for n in notes:
        print("skipped", n)


if __name__ == "__main__":
    main()
