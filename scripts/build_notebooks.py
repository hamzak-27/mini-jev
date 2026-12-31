"""Write the task and solution notebooks from one list of cells, so they cannot drift apart.

Usage:
    python scripts/build_notebooks.py

A Task cell has a student version (TODOs) and a solution version. Solution-only
cells add E0b and the results of all experiments (spec section 12).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks"


@dataclass
class Md:
    text: str


@dataclass
class Code:
    src: str


@dataclass
class Task:
    task: str
    solution: str


@dataclass
class SolutionOnly:
    cell: object


CELLS: list[object] = []


def md(text: str) -> None:
    CELLS.append(Md(text.strip("\n")))


def code(src: str) -> None:
    CELLS.append(Code(src.strip("\n")))


def task(student: str, solution: str) -> None:
    CELLS.append(Task(student.strip("\n"), solution.strip("\n")))


def solution_only(cell_fn, text: str) -> None:
    cell_fn(text)
    CELLS[-1] = SolutionOnly(CELLS[-1])


# ============================================================================ 0. title
md(r'''
# Mini-Jev: LoRA fine-tuning a small LLM into a calibrated clinical decision model

**Research and teaching use only. Not a medical device.** All patients are synthetic (DDXPlus, Fansi Tchango et al., 2022). Nothing here is medical advice.

A frozen **Qwen3-0.6B** reads a patient description and a list of 10 possible conditions (one of them "none of these"). It answers with a probability for each option in **one forward pass**: no text is generated. We

1. measure how badly the model does with no training (zero-shot),
2. train **LoRA** adapters (0.19% of the weights) on the decision task,
3. check whether its probabilities can be trusted (**calibration**) and fix them with **temperature scaling**,
4. wrap it in a **decide-or-escalate** rule: suggest a condition only when it is confident and no dangerous condition is likely.

**How to work through it.** Cells marked **Task** have `TODO`s. Each is followed by a check cell: `[OK]` means you got it, an `AssertionError` gives a hint, and `[TODO]` means you have not tried yet (the notebook then continues with the reference version, so *Run all* always works).

**Runtime.** Colab free tier: *Runtime → Change runtime type → T4 GPU*, then run the cells in order. The whole notebook takes about 25 minutes on a T4 (of which about 5 minutes are training).
''')

# ============================================================================ 1. setup
md(r'''
## 1. Setup
Gets the code (the `minijev` package with the data pipeline and reference versions of everything), installs pinned library versions and checks the GPU. The model and data are public: no Hugging Face login is needed.
''')
code(r'''
import os, sys, time
T_START = time.time()
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not os.path.exists("/content/mini-jev"):
        !git clone -q https://github.com/hamzak-27/mini-jev.git /content/mini-jev
    %cd /content/mini-jev
    !pip install -q -r requirements.txt
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")  # run from the repository root
sys.path.insert(0, os.getcwd())
''')
code(r'''
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch import nn

from minijev.config import load_config
from minijev.seed import set_seed
from minijev.pipeline import resources, build_examples, predict, env_info
from minijev.data import splits
from minijev.data.text import patient_findings, patient_to_text
from minijev.data.decision import LETTERS, NONE_OPTION, letter_token_ids
from minijev.model.load import load_tokenizer, load_base, attach_lora, count_parameters, architecture_facts
from minijev.calibrate import to_probs
from minijev import metrics, calibrate, notebook_checks as check
from minijev.train import train
from minijev.decide import DecisionModel, TAU, MAX_SEVERE_MASS

GPU = torch.cuda.is_available()
SMOKE = not GPU  # without a GPU everything runs at toy size, only to check the code
print(env_info())
print("GPU:", torch.cuda.get_device_name(0) if GPU else "none (smoke mode: tiny sizes, results meaningless)")

cfg = load_config()  # configs/default.yaml: r = 8, alpha = 16, q_proj + v_proj, 1 epoch on train_fast
LIMIT = None
if SMOKE:
    LIMIT = 16
    cfg.train.max_steps, cfg.train.micro_batch, cfg.train.grad_accum = 2, 2, 1
    cfg.train.eval_size, cfg.train.eval_every, cfg.train.log_every = 6, 2, 1
set_seed(cfg.seed)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
ACCENT, GREY = "#257de0", "#bdbdbd"
''')

# ============================================================================ 2. why PEFT
md(r'''
## 2. Why parameter-efficient fine-tuning?
Full fine-tuning updates every weight. With the Adam optimiser in fp32 each parameter needs about **16 bytes**: 4 for the weight, 4 for its gradient and 8 for Adam's two moment estimates (activations come on top). Let's load the model and see what that means.
''')
code(r'''
tokenizer = load_tokenizer(cfg.model.name)
model = load_base(cfg.model)  # fp32, frozen
facts = architecture_facts(model)
total = count_parameters(model)["total"]
print(pd.Series(facts).to_string())
print(f"\ntotal parameters: {total:,}")
print(f"full fine-tuning needs about 16 x {total:,} bytes = {16 * total / 2**30:.1f} GB before activations")
print("a free Colab T4 has 15 GB; the 1.7B model would need about 27 GB")
''')
md(r'''
LoRA (Hu et al., 2022) freezes the weights and learns a **low-rank update** for some of the linear layers. For a layer `W0` of shape `out x in` it trains two small matrices: `A` (`r x in`) and `B` (`out x r`). That is `r * (in + out)` parameters instead of `in * out`.

We adapt `q_proj` and `v_proj` in every attention block with `r = 8`. Note from the facts above that Qwen3 uses **grouped-query attention**: 16 query heads but only 8 key/value heads, so `q_proj` and `v_proj` have different output sizes.

**Task 1.** Compute by hand how many parameters LoRA trains. Use the numbers printed above (you may write the arithmetic as a Python expression).
''')
task(r'''
N_TRAINABLE = None  # TODO: layers x (r x (in + out) for q_proj  +  r x (in + out) for v_proj)
''', r'''
r = 8
N_TRAINABLE = facts["layers"] * (r * (1024 + 2048) + r * (1024 + 1024))
''')
code(r'''
check.check_trainable_count(N_TRAINABLE, facts, r=cfg.lora.r)
n = sum(cfg.lora.r * (i + o) for i, o in check.lora_shapes(facts))
print(f"LoRA trains {n:,} parameters = {100 * n / total:.2f}% of the model; the adapter file is about {4 * n / 2**20:.1f} MB")
''')

# ============================================================================ 3. LoRA theory
md(r'''
## 3. LoRA in one equation
For an adapted layer the output is

$$h = W_0 x + \frac{\alpha}{r} B A x$$

* `W0` is frozen. Only `A` and `B` get gradients.
* **Initialisation:** `A` is random (Kaiming uniform) and `B = 0`. So at step 0 the update `BA` is zero and the model is exactly the base model; training starts from what the model already knows.
* **Rank `r`** limits the update to an `r`-dimensional subspace. Aghajanyan et al. (2021) showed that fine-tuning has a low *intrinsic dimension*: a few hundred well-chosen directions recover most of the gain. Hence small ranks work.
* **Scale `alpha / r`**: we keep `alpha = 2r`, so the scale stays 2 when the rank changes and the learning rate does not need retuning.
* **Merging:** after training, `W = W0 + (alpha / r) B A` is an ordinary matrix of the same shape. The merged model has **no extra latency** and no extra parameters.

**Task 2.** Implement `forward` and `merge`. `__init__` is given.
''')
task(r'''
import math

class LoRALinear(nn.Module):
    """h = W0 x + (alpha / r) B A x, with W0 frozen and only A and B trained."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        like = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.A = nn.Parameter(torch.empty(r, base.in_features, **like))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **like))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # TODO: base output plus the scaled low-rank update. x has shape (..., in_features).
        # Apply self.dropout to x on the LoRA path only.
        raise NotImplementedError

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        # TODO: return a NEW nn.Linear with weight W0 + scale * B @ A (and the same bias).
        # Do not change self.base in place.
        raise NotImplementedError
''', r'''
import math

class LoRALinear(nn.Module):
    """h = W0 x + (alpha / r) B A x, with W0 frozen and only A and B trained."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        like = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.A = nn.Parameter(torch.empty(r, base.in_features, **like))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, **like))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + self.dropout(x) @ self.A.T @ self.B.T * self.scale

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        base = self.base
        merged = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None,
                           device=base.weight.device, dtype=base.weight.dtype)
        merged.weight.copy_(base.weight + self.scale * self.B @ self.A)
        if base.bias is not None:
            merged.bias.copy_(base.bias)
        return merged
''')
code(r'''
check.check_lora_linear(LoRALinear)
''')
md(r'''
For the experiments we use the **PEFT** library, which implements the same layer (the repository's tests check that PEFT and the from-scratch layer give identical outputs) plus saving, loading and merging for whole models.
''')

# ============================================================================ 4. data
md(r'''
## 4. The data: DDXPlus
DDXPlus has 1.3 million synthetic patients over **49 conditions**, each with a severity from 1 (most severe) to 5. A patient is a list of **evidence codes** (symptoms and antecedents) plus the condition and a *differential diagnosis* (the probabilities a rule-based system assigns to other conditions).

We hold out **8 conditions** (one per severity level and a few more) that are never used for training: they test whether the model can say "none of these" or recognise a condition it has never been trained on.
''')
code(r'''
conditions, evidences, heldout = resources()
names_heldout = sorted(conditions[k].name for k in heldout)
print(f"{len(conditions)} conditions; held out from training: {', '.join(names_heldout)}")

test_rows = splits.load_subset("test_seen")
row = test_rows.iloc[0]
print("\nRaw record:")
print({k: row[k] for k in ("AGE", "SEX", "PATHOLOGY", "INITIAL_EVIDENCE")})
print("EVIDENCES:", row["EVIDENCES"][:160], "...")
complaint, findings = patient_findings(row, evidences)
print(f"\n{len(findings)} findings in total. As text, with a budget of {cfg.data.max_findings} random findings:\n")
print(patient_to_text(row, evidences, cfg.data.max_findings, np.random.default_rng(0)))
''')
md(r'''
Each finding becomes one English line (binary questions "... Yes.", categorical and multi-choice answers by their value, scales as "x/10"). We show at most **6 findings** per patient, so the task is not trivially easy (with all findings a model gets close to the rule-based system).

## 5. The decision format
Each question lists 10 options as letters A to J: the true condition, up to 5 **hard negatives** from the patient's differential, random others and always "none of these". For 10% of training questions the true condition is removed, so the right answer is "none of these".
''')
code(r'''
def examples_for(subset):
    return build_examples(subset, cfg, tokenizer, limit=LIMIT)

ex = {s: examples_for(s) for s in ("val", "test_seen", "test_unseen", "test_none")}
print({s: len(v) for s, v in ex.items()})
e = ex["test_seen"][0]
print("\n" + e["prompt"])
print(f"\ncorrect answer: {LETTERS[e['label_idx']]} ({e['true_condition']})")
''')
md(r'''
The model answers with the **next token after `Answer:`**. Each of `" A"` ... `" J"` is a single token in Qwen's vocabulary, so one forward pass gives a logit for every option, and a softmax over these 10 logits gives a probability distribution over the options. No generation, no parsing, and the probabilities are exactly what calibration needs.

Two details make batching work: prompts are **padded on the left**, so the last position of every row is the token after `Answer:`; and `logits_to_keep=1` asks the model for the last position only (the full logits would be 512 x 151,936 numbers per prompt).
''')
code(r'''
letter_ids = letter_token_ids(tokenizer)
print("letter token ids:", letter_ids)
print("decoded:", [tokenizer.decode([i]) for i in letter_ids])
print("padding side:", tokenizer.padding_side)
''')
md(r'''
**Task 3.** Implement `score_options`: the logits of the letter tokens at the last position, shape `(batch, n_options)`.
''')
task(r'''
def score_options(model, tokenizer, prompts, letter_ids):
    """Logits of the option letters as the next token, shape (len(prompts), len(letter_ids))."""
    # TODO 1: tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False), moved to model.device
    # TODO 2: one forward pass: model(**batch, logits_to_keep=1, use_cache=False).logits
    # TODO 3: the last position, letter tokens only, as float
    raise NotImplementedError
''', r'''
def score_options(model, tokenizer, prompts, letter_ids):
    """Logits of the option letters as the next token, shape (len(prompts), len(letter_ids))."""
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    logits = model(**batch, logits_to_keep=1, use_cache=False).logits
    return logits[:, -1, letter_ids].float()
''')
code(r'''
check.check_score_options(score_options, model, tokenizer, [x["prompt"] for x in ex["test_seen"][:4]], letter_ids)
''')

# ============================================================================ 6. E0
md(r'''
## 6. Zero-shot baseline (E0)
How well does the untrained model do? Chance is 10%. (From here on the package's batched `predict` is used: it is the same computation as `score_options`, sorted by length and in fp16 on the GPU.)
''')
code(r'''
t0 = time.time()
logits_e0 = {s: predict(model, tokenizer, letter_ids, v, cfg.data.prompt_format, cfg.train.eval_batch) for s, v in ex.items()}
labels = {s: np.array([x["label_idx"] for x in v]) for s, v in ex.items()}
print(f"scored {sum(map(len, ex.values())):,} questions in {time.time() - t0:.0f} s")

def summary(examples, probs):
    m = metrics.evaluate(examples, probs)
    none_share = np.mean([x["options"][i] == NONE_OPTION for x, i in zip(examples, probs.argmax(1))])
    return {"accuracy": m["accuracy"], "macro-F1": m["macro_f1"], "top-3": m["top3_accuracy"],
            "answers 'none'": none_share, "mean confidence": m["mean_confidence"]}

pd.DataFrame({s: summary(ex[s], to_probs(logits_e0[s])) for s in ("test_seen", "test_unseen", "test_none")}).round(3)
''')
md(r'''
The base model is near chance on conditions that are listed, and it answers **"none of these"** most of the time, whatever the patient. It looks good on `test_none` only for that reason. It is also **confident** while being wrong, which is the calibration problem.
''')
solution_only(md, r'''
### E0b: contextual calibration (Zhao et al., 2021)
Maybe the model just prefers some letters. Contextual calibration estimates that bias with *content-free* prompts (here `Patient: N/A.` with real option lists) and divides it out.
''')
solution_only(code, r'''
from minijev.experiment import content_free_logits
free = content_free_logits(model, tokenizer, letter_ids, ex["val"], cfg.data.prompt_format, cfg.train.eval_batch)
print("mean letter probabilities on content-free prompts:", np.round(to_probs(free).mean(0), 3))
logits_e0b = {s: calibrate.contextual_calibration(z, free) for s, z in logits_e0.items()}
pd.DataFrame({"E0": summary(ex["test_seen"], to_probs(logits_e0["test_seen"])),
              "E0b": summary(ex["test_seen"], to_probs(logits_e0b["test_seen"]))}).round(3)
''')
solution_only(md, r'''
Removing the letter bias barely changes accuracy: the model's problem is not which *letter* it prefers but that it does not know how to use the patient description for this task.
''')

# ============================================================================ 7. E1
md(r'''
## 7. LoRA training (E1)
Attach PEFT LoRA adapters (`r = 8`, `alpha = 16`, `q_proj` and `v_proj`, dropout 0.05) and train for one epoch on `train_fast` (120 patients per training condition, 4,920 questions; a fresh set of options each epoch).

* **Loss:** cross-entropy over the 10 option logits (not over the whole vocabulary).
* **Optimiser:** AdamW, learning rate 2e-4, 3% warm-up then cosine decay, effective batch 16 (8 x 2 accumulation), gradient clipping at 1.0.
* **Precision:** fp32 base weights, fp16 autocast with a gradient scaler (the T4 has no bf16).
* Every 100 steps we score 500 `val` questions and keep the weights with the best validation NLL.

This takes about 5 minutes on a T4.
''')
code(r'''
set_seed(cfg.seed)
model = attach_lora(model, cfg.lora)
model.print_trainable_parameters()
print("matches the hand count:", count_parameters(model)["trainable"] == sum(cfg.lora.r * (i + o) for i, o in check.lora_shapes(facts)))
if GPU:
    torch.cuda.reset_peak_memory_stats()

result = train(
    model, tokenizer, letter_ids, cfg.train,
    lambda epoch: build_examples(cfg.data.train_subset, cfg, tokenizer, epoch=epoch, limit=LIMIT),
    ex["val"][: cfg.train.eval_size], cfg.data.prompt_format, seed=cfg.seed,
)
print(f"\n{result['steps']} steps in {result['train_seconds'] / 60:.1f} min, {result['seconds_per_step']:.2f} s/step")
if GPU:
    print(f"peak GPU memory {result['peak_gpu_gb']:.1f} GB (full fine-tuning: about 9 GB before activations)")
''')
code(r'''
log = result["log"]
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(log.step, log.loss, color=GREY, label="training loss")
v = log.dropna(subset=["val_nll"])
ax.plot(v.step, v.val_nll, color=ACCENT, marker="o", label="validation NLL")
ax.set_xlabel("optimizer step"); ax.set_ylabel("loss"); ax.legend(frameon=False)
ax.set_title("Training converges within one epoch", loc="left");
''')

# ============================================================================ 8. evaluation
md(r'''
## 8. Evaluation and calibration
Score all subsets with the trained adapters.
''')
code(r'''
t0 = time.time()
logits_e1 = {s: predict(model, tokenizer, letter_ids, v, cfg.data.prompt_format, cfg.train.eval_batch) for s, v in ex.items()}
print(f"scored in {time.time() - t0:.0f} s")
pd.DataFrame({
    "E0 test_seen": summary(ex["test_seen"], to_probs(logits_e0["test_seen"])),
    "E1 test_seen": summary(ex["test_seen"], to_probs(logits_e1["test_seen"])),
    "E1 test_unseen": summary(ex["test_unseen"], to_probs(logits_e1["test_unseen"])),
    "E1 test_none": summary(ex["test_none"], to_probs(logits_e1["test_none"])),
}).round(3)
''')
md(r'''
LoRA lifts accuracy on listed conditions from near chance to around 80%. On **unseen** conditions (in the options, but never trained on) and on **"none of these"** cases it does much worse: the adapters learned the training conditions, not a general skill. Keep this in mind for the decision rule.

### Calibration
A model is *calibrated* if, among the answers it gives with confidence 0.8, about 80% are right. The **expected calibration error** (Guo et al., 2017) bins the answers by top-1 confidence into 15 equal-width bins `(m/15, (m+1)/15]` and averages the gap between accuracy and confidence, weighted by bin size:

$$\mathrm{ECE} = \sum_{m} \frac{|B_m|}{n}\,\big|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\big|$$

**Task 4.** Implement `ece(probs, labels, n_bins=15)`. `probs` has shape `(n, 10)`, `labels` has shape `(n,)`.
''')
task(r'''
def ece(probs, labels, n_bins=15):
    # TODO: confidence = top probability, correct = (argmax == label);
    # bin m holds confidences in (m / n_bins, (m + 1) / n_bins]; sum |acc - conf| * count / n over non-empty bins
    raise NotImplementedError
''', r'''
def ece(probs, labels, n_bins=15):
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    index = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)
    total = 0.0
    for m in range(n_bins):
        in_bin = index == m
        if in_bin.any():
            total += in_bin.sum() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(total / len(labels))
''')
code(r'''
ece_fn = ece if check.check_ece(ece) else metrics.ece
print(f"ECE on test_seen: E0 {ece_fn(to_probs(logits_e0['test_seen']), labels['test_seen']):.3f}, "
      f"E1 {ece_fn(to_probs(logits_e1['test_seen']), labels['test_seen']):.3f}")
''')
md(r'''
### Temperature scaling
The simplest fix for miscalibration: divide all logits by one number `T > 0` before the softmax. `T > 1` softens over-confident probabilities, `T < 1` sharpens them. The argmax, and so the accuracy, does not change. `T` is fitted on **validation** data by minimising the negative log-likelihood (NLL) of the correct options, then applied to the test sets.

**Task 5.** Implement `fit_temperature(logits, labels)`. A grid search is fine.
''')
task(r'''
def fit_temperature(logits, labels):
    # TODO: return the T > 0 that minimises the mean NLL of softmax(logits / T) at the labels.
    # Useful: to_probs(logits, T) and metrics.nll(probs, labels); try np.geomspace(0.05, 20, 400).
    raise NotImplementedError
''', r'''
def fit_temperature(logits, labels):
    grid = np.geomspace(0.05, 20, 400)
    losses = [metrics.nll(to_probs(logits, t), labels) for t in grid]
    return float(grid[int(np.argmin(losses))])
''')
code(r'''
fit_fn = fit_temperature if check.check_fit_temperature(fit_temperature) else calibrate.fit_temperature
T_e0 = fit_fn(logits_e0["val"], labels["val"])
T_e1 = fit_fn(logits_e1["val"], labels["val"])
rows = {}
for name, z, t in (("E0", logits_e0, T_e0), ("E1", logits_e1, T_e1)):
    p0, p1 = to_probs(z["test_seen"]), to_probs(z["test_seen"], t)
    y = labels["test_seen"]
    rows[name] = {"T (fitted on val)": t, "ECE before": ece_fn(p0, y), "ECE after": ece_fn(p1, y),
                  "NLL before": metrics.nll(p0, y), "NLL after": metrics.nll(p1, y),
                  "accuracy": metrics.evaluate(ex["test_seen"], p1)["accuracy"]}
pd.DataFrame(rows).round(3)
''')
md(r'''
**Task 6.** Draw a reliability diagram: for each bin, a bar with the accuracy, the gap to the bin's mean confidence, and the diagonal `accuracy = confidence`. `metrics.reliability_bins` gives you `low`, `high`, `count`, `accuracy` and `confidence` for each non-empty bin. (Not checked automatically: compare with the solution.)
''')
task(r'''
def draw_reliability(ax, probs, labels, title):
    bins = metrics.reliability_bins(probs, labels)
    # TODO: bars of b["accuracy"] at the bin centres (width 1/15), the gap up to b["confidence"],
    # the diagonal, axis labels, and the ECE in the title
    ax.set_title(title + " (TODO)")
''', r'''
def draw_reliability(ax, probs, labels, title):
    bins = metrics.reliability_bins(probs, labels)
    mids = np.array([(b["low"] + b["high"]) / 2 for b in bins])
    acc = np.array([b["accuracy"] for b in bins])
    conf = np.array([b["confidence"] for b in bins])
    ax.bar(mids, acc, width=1 / 15 * 0.92, color=ACCENT, label="accuracy")
    ax.bar(mids, conf - acc, bottom=acc, width=1 / 15 * 0.92, color="none", edgecolor="#666666",
           hatch="///", linewidth=0.8, label="gap to confidence")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("top-1 confidence")
    ax.set_title(f"{title}\nECE = {metrics.ece(probs, labels):.3f}", loc="left", fontsize=10)
''')
code(r'''
y = labels["test_seen"]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
draw_reliability(axes[0], to_probs(logits_e0["test_seen"]), y, "E0 zero-shot, before T")
draw_reliability(axes[1], to_probs(logits_e1["test_seen"]), y, "E1 LoRA, before T")
draw_reliability(axes[2], to_probs(logits_e1["test_seen"], T_e1), y, f"E1 LoRA, after T = {T_e1:.2f}")
axes[0].set_ylabel("accuracy in bin"); axes[0].legend(frameon=False, loc="upper left")
fig.tight_layout()
''')
md(r'''
Zero-shot is badly over-confident (bars far below the diagonal) and needs a large `T`. The LoRA model is already close to the diagonal after one epoch, so its `T` is close to 1: training with cross-entropy on held-out-style questions gave calibrated probabilities almost for free.

### Selective prediction
If the model may abstain when unsure, how much does accuracy improve? The **risk–coverage curve** (Geifman and El-Yaniv, 2017) answers only the most confident share of questions and plots the error on those.
''')
code(r'''
fig, ax = plt.subplots(figsize=(6, 3.6))
for s, color in (("test_seen", ACCENT), ("test_unseen", "#666666")):
    cov, risk = metrics.risk_coverage(to_probs(logits_e1[s], T_e1), labels[s])
    ax.plot(cov, risk, color=color, label=s)
ax.set_xlabel("coverage (share answered, most confident first)"); ax.set_ylabel("error on answered")
ax.legend(frameon=False); ax.set_title("E1: abstaining on low confidence cuts the error", loc="left");
''')

# ============================================================================ 9. decide
md(r'''
## 9. Decide or escalate
A probability is only useful if it changes what happens next. After training we **merge** the adapters into the weights (no extra latency) and put the model behind one function, `decide(patient, options)`:

* **escalate** to a clinician if the top probability is below `tau = 0.8`;
* **reject** if the top answer is "none of these" (with confidence ≥ tau): the condition is probably not on the list;
* otherwise **suggest** the top condition, unless the probability mass on **severe** conditions (severity ≤ 2, including the top one) is at least 0.15, in which case **escalate**.

So a dangerous condition is never just "suggested" on weak evidence: severe cases go to a human unless the model is very sure and nothing else severe is plausible.
''')
code(r'''
model = model.merge_and_unload()
decider = DecisionModel(model, tokenizer, letter_ids, conditions, evidences, prompt_format=cfg.data.prompt_format,
                        temperature=T_e1, max_findings=cfg.data.max_findings)
rows = []
for subset, n in (("test_seen", 5), ("test_none", 3)):
    table = splits.load_subset(subset)
    for x in ex[subset][:n]:
        d = decider.decide(table.loc[x["patient_id"]], x["options"], seed=x["patient_id"])
        rows.append({"subset": subset, "true condition": x["true_condition"], "listed": not x["is_none_case"],
                     "top option": d["top_option"], "p(top)": round(d["top_prob"], 3),
                     "severe mass": round(d["severe_mass"], 3), "action": d["action"]})
pd.DataFrame(rows)
''')
code(r'''
m = metrics.evaluate(ex["test_seen"], to_probs(logits_e1["test_seen"], T_e1))
print("test_seen actions:", {k: round(v, 3) for k, v in m["actions"].items()})
print("severe patients:  ", {k: round(v, 3) for k, v in m["actions_severe"].items()})
print(f"severe patients given a wrong suggestion: {m['severe_misses']} of {m['n_severe']}")
''')

# ============================================================================ solution: all experiments
solution_only(md, r'''
## 10. All experiments (E0 to E9)
The runs below were made with `scripts/run_batch.py` on a Colab T4 (`notebooks/runs/`), all on `train_fast` with the same splits, prompts and evaluation code; each changes one thing from E1. Set `RUN_ALL = True` to rerun them here (about 5.5 hours of T4 time); otherwise the saved results are loaded.
''')
solution_only(code, r'''
RUN_ALL = False
from pathlib import Path
from IPython.display import Image, Markdown, display
if RUN_ALL:
    for group in ("seeds_rank_a", "rank_b", "ablations", "qlora_full"):
        !python scripts/run_batch.py --group {group}
    !python scripts/aggregate_results.py
summary_md = Path("docs/results/summary.md")
display(Markdown(summary_md.read_text(encoding="utf-8")) if summary_md.exists() else "no saved results yet")
''')
solution_only(code, r'''
for png in sorted(Path("docs/figures").glob("fig*.png")):
    print(png.name)
    display(Image(filename=str(png), width=820))
''')

# ============================================================================ summary
md(r'''
## Summary
* LoRA trains **0.19%** of the weights (1.1 M parameters, a 4 MB file) in about 5 minutes on a free GPU and turns a near-chance zero-shot model into a ~80% accurate one on this task.
* One forward pass over the option letters gives a probability per option: no generation, no parsing, and directly usable for calibration and decisions.
* The trained model is **well calibrated** (`T ≈ 1`); the zero-shot model is not.
* It generalises poorly to **unseen conditions** and rarely says **"none of these"** when the answer is missing. Confidence thresholds and escalation are the safety net, not the accuracy.

## Questions
1. Why must `B` start at zero, and what would go wrong if both `A` and `B` were random?
2. Merging removes the adapter's latency. When would you *not* merge (think of serving several adapters on one base model)?
3. Temperature scaling cannot change accuracy. Why not, and what *can* it change?
4. The model is calibrated on `test_seen` but much less on `test_unseen`. What does that tell you about using a validation set to fit `T`?
5. "None" recall is low. Propose two changes to the training data or loss that might raise it, and how you would measure the cost.
6. Is a high share of *escalate* a failure? What would a clinician want from this system?
''')
code(r'''
print(f"notebook finished in {(time.time() - T_START) / 60:.1f} min")
''')


# ============================================================================ write


def _cell(kind: str, src: str) -> dict:
    lines = src.splitlines(True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def build(solution: bool) -> dict:
    cells = []
    for c in CELLS:
        if isinstance(c, SolutionOnly):
            if not solution:
                continue
            c = c.cell
        if isinstance(c, Md):
            cells.append(_cell("markdown", c.text))
        elif isinstance(c, Code):
            cells.append(_cell("code", c.src))
        else:
            head = "# Task (solution)\n" if solution else "# Task: fill in the TODOs, then run the check below\n"
            cells.append(_cell("code", head + (c.solution if solution else c.task)))
    if solution:
        cells[0] = _cell("markdown", cells[0]["source"][0].replace("# Mini-Jev:", "# Mini-Jev (solution):", 1)
                         + "".join(cells[0]["source"][1:]))
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    for name, solution in (("01_task_notebook", False), ("02_solution_notebook", True)):
        path = OUT / f"{name}.ipynb"
        path.write_text(json.dumps(build(solution), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
