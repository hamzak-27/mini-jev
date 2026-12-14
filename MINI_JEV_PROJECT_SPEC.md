# Mini-Jev: LoRA Fine-Tuning a Small LLM into a Calibrated Clinical Decision Model

This file is the full build specification for a coding agent. It describes what to build, how each part must behave, the data, the metrics, the experiments and the deliverables. Where something is marked **VERIFY**, check it in code before relying on it; do not assume.

---

## 0. TL;DR for the agent

- **Topic of the course:** LoRA / parameter-efficient fine-tuning (PEFT). LoRA is the subject; the decision model is the application.
- **What we build:** take `Qwen/Qwen3-0.6B`, freeze it, add LoRA adapters (r=8, alpha=16, on `q_proj` and `v_proj`), and train it so that, given a patient description plus a declared list of 10 lettered options (A–J), the probability of the correct letter is maximised. One forward pass gives a probability for every option. No text generation.
- **Data:** DDXPlus (synthetic patients, 49 conditions, differential diagnoses, severity per condition).
- **After training:** temperature scaling for calibration, merge the adapter, decide or escalate using a confidence + severity rule.
- **Evaluate:** decision quality, clinical safety, calibration, efficiency (LoRA's parameter/memory/latency claims).
- **Deliverables:** a Python package + scripts for experiments, a **task notebook** (theory + small coding tasks) and a **solution notebook** (full, reproducible). The task notebook must produce first meaningful results **within one hour on a free Google Colab T4**.

---

## 1. Context and goals

### 1.1 Course requirements
- Applied AI Lab (M.Sc. Applied AI), topic: LoRA / PEFT.
- Final presentation: **19 January 2027**, 20-minute mini-lecture (motivation, method, results, implementation) + live notebook demo + experimental results.
- Deliverables:
  - **Task notebook:** theory and explanations + small coding tasks for students.
  - **Solution notebook:** complete implementation, training and reproducible results.
  - Notebook must produce **first meaningful results within one hour on Google Colab** (free T4).

### 1.2 The idea ("Mini-Jev")
Jev (TypeSafe AI, Sept 2026) is a commercial "System One" decision model: it takes a state plus declared questions with fixed answer spaces and returns typed answers with calibrated probabilities in one pass, instead of generating text. Its architecture and training are **not published**. This project is **inspired by** that interface, not a replication:

- **Declared options in** (lettered list in the prompt, can change per call).
- **Probabilities out** (softmax over the option-letter logits, one forward pass).
- **Calibrated** (temperature scaling; optional soft-label training on DDXPlus differentials).
- **Escalation** on low confidence or likely severe condition.

### 1.3 Research questions
1. **RQ1 (LoRA + multiple-choice prompting):** How much does LoRA improve a small LLM's diagnostic decision accuracy over zero-shot?
2. **RQ2 (LoRA):** How small can the rank be, and which modules matter? (plus QLoRA and DoRA as variants)
3. **RQ3 (generalisation / abstention):** Does the model choose correctly among conditions it never saw in training, and answer "none of these" when the correct condition is not listed?
4. **RQ4 (calibration):** Are its probabilities calibrated (vs outcomes and vs DDXPlus differentials), and do temperature scaling or soft-label training improve them?

### 1.4 Non-goals
- Not a medical device; research/teaching use only. Every notebook and README must state this.
- No real patient data.
- No reinforcement learning (Jev's RLCD is not public; we use supervised fine-tuning + temperature scaling).
- No text generation in the main pipeline (only as a latency baseline).

---

## 2. Papers the implementation follows

| Paper | What the code takes from it |
| --- | --- |
| **LoRA** — Hu et al., ICLR 2022 (arXiv 2106.09685) | h = W0·x + (alpha/r)·B·A·x; A random, B = 0 init; alpha/r scaling; adapt `q_proj` + `v_proj`; merge after training; rank and target-module ablations |
| **Multiple-choice prompting** — Robinson, Rytting, Wingate, ICLR 2023 (arXiv 2210.12353) | Show all options with letters; score the probability of the answer letter (multiple-choice symbol binding) |
| **On Calibration of Modern Neural Networks** — Guo et al., ICML 2017 (arXiv 1706.04599) | ECE (15 bins), reliability diagrams, temperature scaling fitted on validation NLL |
| **DDXPlus** — Fansi Tchango et al., NeurIPS 2022 D&B (arXiv 2205.09148) | Dataset, evidence/condition dictionaries, differential diagnoses, severity |
| QLoRA — Dettmers et al., 2023 | E4: 4-bit NF4 base + LoRA |
| DoRA — Liu et al., ICML 2024 | E5: `use_dora=True` |
| Intrinsic dimension — Aghajanyan et al., ACL 2021 | Theory for "low rank is enough" (notebook text only) |
| LLMs are not robust MC selectors — Zheng et al., ICLR 2024 | Shuffle options every epoch; letter-bias check |
| Calibrate Before Use — Zhao et al., ICML 2021 | E0b: contextual calibration baseline |
| Laplace-LoRA — Yang et al., ICLR 2024 | Motivation that LoRA models get overconfident (optional stretch) |
| Kadavath et al., 2022 | "None of the above" options are hard; measure separately |
| Geifman & El-Yaniv, NeurIPS 2017 | Risk–coverage curve |
| CLINC150 — Larson et al., 2019 | Out-of-scope ("none") evaluation idea; fallback dataset |

---

## 3. Environment and setup

| Item | Requirement |
| --- | --- |
| Hardware target | Google Colab free tier, **NVIDIA T4, 16 GB**, no bf16 support → use fp16 autocast |
| Python | 3.10+ (match current Colab) |
| Core libraries | `torch`, `transformers`, `peft`, `datasets`, `huggingface_hub`, `accelerate`, `bitsandbytes` (QLoRA only), `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pyyaml`, `tqdm` |
| Version pinning | Pin exact versions in `requirements.txt` after the pilot; first notebook cell installs them. Require a `transformers` version that supports Qwen3 and `logits_to_keep` (**VERIFY**) |
| Auth | DDXPlus on Hugging Face may be gated: user accepts terms once, then `huggingface_hub.login()` with a read token (from Colab secrets, never hard-coded) |
| Seeds | One `set_seed(seed)` helper: Python `random`, NumPy, Torch (CPU + CUDA). Default seed 42; experiments with multiple seeds use 42, 43, 44 |
| Outputs | Everything saved under `outputs/<run_name>/` (config, metrics JSON, predictions parquet/CSV, plots, adapter weights). In Colab, optionally mounted to Google Drive |

---

## 4. Model

### 4.1 Choice
- **Main model:** `Qwen/Qwen3-0.6B` (Apache 2.0, ungated).
- **QLoRA models (E4 only):** `Qwen/Qwen3-0.6B` (E4a) and `Qwen/Qwen3-1.7B` (E4b), both loaded in 4-bit NF4.
- **Fallback if Qwen3 causes problems:** `Qwen/Qwen2.5-0.5B-Instruct`.

Why Qwen3-0.6B: small enough for one hour on a T4; standard dense transformer with separate q/k/v/o and MLP projections (maps directly onto the LoRA paper's target modules); weak zero-shot at the task, so LoRA's effect is visible; open licence; good HF/PEFT support. Its "thinking mode" is irrelevant because we never generate.

Rejected (document in notebook): Qwen3.5 (hybrid attention, LoRA mapping unclear), Gemma (fp16 overflow issues on T4), Llama 3.2 1B (gated, no clear gain), SmolLM2 (weaker), MedGemma 4B (too large for 1 h; already medical), BERT-style classifiers (cannot read a changing option list).

### 4.2 Architecture facts (VERIFY from `model.config` and print them in the notebook)
Expected for Qwen3-0.6B: hidden size 1024, 28 decoder layers, 16 query heads, 8 KV heads, head dim 128 → `q_proj`: 1024→2048, `k_proj`/`v_proj`: 1024→1024.

Expected LoRA trainable parameters at r=8 on q+v:
- per layer: 8·(1024+2048) + 8·(1024+1024) = 24,576 + 16,384 = 40,960
- 28 layers: **≈ 1,146,880 (≈ 0.2% of the model)**

The notebook must compute this by hand **and** compare with `model.print_trainable_parameters()`.

### 4.3 Precision
- Load base model in **fp32** for LoRA runs (≈ 2.4 GB, fits a T4) and train with `torch.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler`. This is the most stable option on a T4. LoRA parameters stay fp32.
- If memory is tight, load base in fp16 and keep LoRA params in fp32 (PEFT does this by default when `autocast_adapter_dtype=True`; **VERIFY**).
- QLoRA: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)` + `prepare_model_for_kbit_training` + gradient checkpointing.

---

## 5. Dataset: DDXPlus

### 5.1 What it is
~1.3M synthetic patients generated from a medical knowledge base and a rule-based diagnosis system (Mila + Dialogue Health Technologies). 49 pathologies, 110 symptoms + 113 antecedents (223 evidences). CC-BY licence. Research use only.

### 5.2 Source and files (VERIFY schema at load time; fail loudly if it differs)
- Preferred: a Hugging Face mirror of DDXPlus (e.g. `aai530-group6/ddxplus`; check availability, splits and whether it is gated). Alternative: the official release files from the DDXPlus authors (figshare / GitHub `mila-iqia/ddxplus`).
- Patient CSVs (train / validate / test), columns:
  - `AGE` (int), `SEX` ("M"/"F")
  - `PATHOLOGY` — ground-truth condition name
  - `EVIDENCES` — list (string-encoded) of evidence codes, e.g. `["E_91", "E_55_@_V_89", "E_55_@_V_167", "E_56_@_4"]`
  - `INITIAL_EVIDENCE` — the presenting complaint code (a binary symptom)
  - `DIFFERENTIAL_DIAGNOSIS` — list (string-encoded) of `[condition_name, probability]` pairs
- `release_evidences.json` — per evidence code: English question (`question_en`), `data_type` (`B` binary, `C` categorical, `M` multi-choice), `is_antecedent`, `possible-values`, `value_meaning` (code → `{en, fr}`), `default_value`.
- `release_conditions.json` — per condition: English name (`cond-name-eng`), French name (`cond-name-fr`), `icd10-id`, `severity` (**lower = more severe**, scale 1–5; VERIFY), symptom/antecedent lists.

**Name mapping (VERIFY):** `PATHOLOGY` and differential names may be the French/internal condition keys. Always map them to English through `release_conditions.json` before building prompts. Build one canonical mapping `condition_key → english_name, icd10, severity` and use it everywhere.

**Parsing:** use `ast.literal_eval` (or `json.loads` after normalising quotes) for list columns. Never `eval`.

### 5.3 Converting a patient to text (`patient_to_text`)
Input: one patient row + evidence dictionary + `max_findings` + rng.
Output: a short English description.

Rules:
1. Header: `Patient: {female|male}, {AGE}.`
2. `Presenting complaint:` → English question of `INITIAL_EVIDENCE` rewritten as a finding (see 4).
3. Findings: from `EVIDENCES` excluding the initial one, group entries by base code (`E_55_@_V_89` → base `E_55`, value `V_89`).
4. Rendering per type:
   - `B` binary: `"{question_en} Yes."` (only positive binaries appear in the list). Optional nicer phrasing is allowed but must be deterministic.
   - `C` categorical: `"{question_en} {value_meaning[v]['en'] or raw value}."` (numeric scales like pain intensity 0–10 keep the number).
   - `M` multi-choice: join all values: `"{question_en} {v1}, {v2}."`
5. **Evidence budget:** keep the presenting complaint + a random subset of at most `max_findings` other grouped findings (default **6**). Training: re-sample each epoch. Evaluation: fixed per-example seed so every run sees identical text.
6. Keep total prompt ≤ 512 tokens; if longer, drop findings until it fits (log how often).

Example (illustrative):
```
Patient: female, 45.
Presenting complaint: Do you have pain somewhere, related to your reason for consulting? Yes.
Findings:
- Characterize your pain: sharp.
- Does the pain increase when you breathe in deeply? Yes.
- Do you have a fever (either felt or measured with a thermometer)? Yes.
- Do you have a cough? Yes.
```

Unit test: run on 20 random patients and print; assert no raw `E_` codes or `V_` codes remain in the text.

### 5.4 Splits and sampling
- Use the official train / validate / test splits.
- **Held-out conditions:** choose **8 of 49** with a fixed seed, stratified across severity levels, and only from conditions with enough test patients (≥ 300; VERIFY counts). Save the list to `data/heldout_conditions.json`. Held-out conditions must **never** appear in training prompts, neither as the answer nor as a distractor.
- **Stratified sampling** (data is imbalanced; URTI, viral pharyngitis, anemia dominate): cap per condition.

| Subset | Source split | Content | Size |
| --- | --- | --- | --- |
| `train_fast` | train | 41 seen conditions, ≈ 120 patients each | ≈ 5,000 |
| `train_full` | train | 41 seen conditions, ≈ 600 each (or all if fewer) | 20–30k |
| `val` | validate | seen conditions, stratified; 10% "none" cases, as in training, so T is fitted on a realistic mix | ≈ 2,000 |
| `test_seen` | test | seen conditions, ≈ 60 each | ≈ 2,500 |
| `test_unseen` | test | 8 held-out conditions, ≈ 100 each, correct option **listed** | ≈ 800 |
| `test_none` | test | mix of seen + held-out patients, correct option **removed** | ≈ 1,000 |

All sampled patient IDs saved to `data/splits/*.json` so every run uses identical data.

---

## 6. Decision construction (`build_decision_example`)

Each patient becomes a 10-option multiple-choice question.

### 6.1 Options
- `K = 10` options labelled **A–J**.
- Composition (normal case):
  - 1 correct condition (`PATHOLOGY`)
  - up to **5 hard negatives** from that patient's `DIFFERENTIAL_DIAGNOSIS` (highest-probability ones excluding the correct one; exclude held-out conditions during training)
  - fill with **random** conditions from the allowed pool until 9 conditions
  - **"none of these"** always present as one option
- **Shuffle** all 10 (including "none of these") with the example's rng, so "none of these" can be any letter.
- **"None" cases:** with probability **0.10** in training, remove the correct condition and replace it with another distractor; the correct answer becomes "none of these". In `test_none` this happens for every example.
- **Distractor pool:** `train`, `val` and `test_seen` use seen conditions only. `test_unseen` and `test_none` draw from all 49 conditions, and every `test_unseen` example lists at least **2 other held-out conditions** as distractors, so the answer is never the only unfamiliar name.
- Training: re-sample distractors and letter order **every epoch**. Evaluation: fixed seed per example.

### 6.2 Prompt template (freeze after pilot)
```
Decide the most likely condition for this patient.
{patient_text}
Options:
A) {option_1}
B) {option_2}
...
J) {option_10}
Answer:
```
- Option names in English from `release_conditions.json`.
- Pilot task: compare plain prompt vs Qwen chat template (`apply_chat_template`, `enable_thinking=False`, assistant turn pre-filled with `Answer:`) for **zero-shot** accuracy; pick the better, then use it for **all** runs.

### 6.3 Letter tokens (VERIFY)
- Target tokens are the letters as they would follow `Answer:` — i.e. `" A"` … `" J"` with a leading space.
- Assert each is a **single** token id and all 10 ids are distinct. If not, fall back to tokens without space, or to digits `1`–`10` scored by summed sub-token log-probs.
- Store `letter_token_ids: List[int]` in the config output.

### 6.4 Example record (output of the builder)
```python
{
  "patient_id": int,
  "prompt": str,
  "options": List[str],          # 10 English names, in letter order; one is "none of these"
  "label_idx": int,              # 0..9, index of correct letter
  "true_condition": str,         # English name
  "true_severity": int,          # severity of the true condition, also when it is not listed
  "is_none_case": bool,
  "is_heldout_condition": bool,
  "severity_by_option": List[Optional[int]],   # None for "none of these"
  "differential_over_options": List[float],    # DDXPlus differential renormalised over the listed real options; 0 for "none"
}
```

---

## 7. Scoring and training

### 7.1 Scoring (`score_options`)
- Tokenise with **left padding** (`tokenizer.padding_side = "left"`), so the last position is the token right after `Answer:`'s prefix.
- Forward with `logits_to_keep=1` (VERIFY the argument name for the installed transformers; older name `num_logits_to_keep`). **Never** materialise full-sequence logits: 512 × 151k vocab × batch would exhaust memory.
- Fallback if `logits_to_keep` is unavailable: run the base transformer for hidden states, take the last hidden vector `h` (batch × 1024), and compute `h @ lm_head.weight[letter_token_ids].T`.
- Output: `option_logits` of shape `(batch, 10)`; probabilities `softmax(option_logits / T)`.

### 7.2 Loss
- **Hard-label (default):** cross-entropy over the 10 option logits with target `label_idx`.
- **Soft-label (E8):** for non-"none" examples, target = `differential_over_options` (renormalised; if the true condition has zero mass, put 1.0 on it). Loss = `lambda * CE(hard) + (1 - lambda) * KL(target || softmax(logits))`, default `lambda = 0.5`. "None" examples use hard CE only.

### 7.3 LoRA configuration (default run E1)
| Setting | Value |
| --- | --- |
| `r` | 8 |
| `lora_alpha` | 16 (scale 2) |
| `target_modules` | `["q_proj", "v_proj"]` |
| `lora_dropout` | 0.05 |
| `bias` | `"none"` |
| init | PEFT default (A random, B = 0) |
| optimizer | AdamW, lr **2e-4**, weight decay 0.0 |
| schedule | cosine decay, 3% linear warm-up |
| batch | effective 16 (e.g. 8 × grad-accum 2); reduce micro-batch if OOM |
| max length | 512 tokens |
| epochs | 1 (`train_fast`), 2–3 (`train_full`) |
| grad clipping | 1.0 |
| precision | see §4.3 |
| eval | on `val` every N steps; keep best checkpoint by val NLL |

### 7.4 Training loop
Write a **short custom PyTorch loop** (≈ 40 lines), not HF `Trainer`, so the letter-scoring loss is visible to students. Log every 20 steps: loss, val accuracy (subset), learning rate, GPU memory. Save adapter with `model.save_pretrained`.

### 7.5 Calibration (`fit_temperature`)
- Collect `option_logits` on `val` from the trained model (and separately from the zero-shot model).
- Fit one scalar `T > 0` minimising NLL of `softmax(logits / T)`; optimise `log T` with L-BFGS (or grid search over 0.25–5.0 as fallback).
- Report T; apply it on all test sets. Assert accuracy is unchanged before/after scaling.

### 7.6 Merge and inference
- `model = model.merge_and_unload()` after training for inference and latency measurements.
- `decide(patient_row, options) -> dict`:
```python
{"top_option": str, "top_prob": float, "probs": Dict[str, float],
 "severe_mass": float, "action": "suggest" | "escalate" | "reject"}
```
- **Escalation rule (defaults, configurable):**
  - `action = "reject"` if the top option is "none of these" and its prob ≥ `tau`;
  - `action = "suggest"` if top is a condition with prob ≥ `tau = 0.8` **and** `severe_mass < 0.15`, where `severe_mass` = total probability on **all** listed conditions with severity ≤ 2, **including the top option** (so a confident severe diagnosis is escalated, matching §1.2);
  - otherwise `action = "escalate"` (to a clinician).

---

## 8. Experiments (final project; the midterm only presented the plan)

Each run changes **one** thing from E1. Same data splits, prompts, seeds and evaluation code for all runs.

| ID | Run | Change vs E1 | RQ |
| --- | --- | --- | --- |
| E0 | Zero-shot | no training | RQ1 |
| E0b | Zero-shot + contextual calibration | Zhao et al.: estimate per-letter bias with content-free input (e.g. `Patient: N/A`), divide it out | RQ1 |
| E1 | **LoRA default** | r=8, q+v, hard labels | RQ1 |
| E2 | Rank sweep | r ∈ {1, 2, 4, 8, 16, 32}, alpha = 2r (keep scale 2) | RQ2 |
| E3 | Target modules | q only / q+v / q,k,v,o / all linear incl. MLP (`gate_proj`, `up_proj`, `down_proj`) | RQ2 |
| E4a | QLoRA, same model | Qwen3-0.6B in 4-bit + LoRA r=8 q+v (isolates the effect of quantisation) | RQ2 |
| E4b | QLoRA, larger model | Qwen3-1.7B in 4-bit + LoRA r=8 q+v (vs E4a: isolates the effect of model size) | RQ2 |
| E5 | DoRA | `use_dora=True` at r ∈ {2, 8} | RQ2 |
| E6 | Generalisation + abstention | evaluate E1 on `test_unseen` and `test_none` | RQ3 |
| E7 | Temperature scaling | before vs after, for E0 and E1 | RQ4 |
| E8 | Soft labels | differential-based loss (§7.2) | RQ4 |
| E9 | Evidence budget | `max_findings` ∈ {3, 6, all} | context |

- **Training set:** all runs E1–E9 use `train_fast`, so they are comparable. One additional final E1 run uses `train_full` and is reported separately.
- E1 and E2 with **3 seeds** (42, 43, 44); report mean ± std.
- Optional stretch (only if time): LoRA ensemble of 3 seeds for calibration; rsLoRA (`use_rslora=True`) line in the rank plot.

**Pilot run (do first, before anything else):**
1. Load model + tokenizer, print architecture facts, verify letter tokens.
2. Load DDXPlus, verify schema, print 5 converted patients.
3. Build 200 examples; run E0 zero-shot on them; time it.
4. Train E1 for 300 steps on `train_fast`; time per step; peak memory.
5. Check accuracy is not near 100% with `max_findings=6`. If seen-test accuracy > 97%, lower `max_findings` to 4 or 3 and record the decision.
6. Write all numbers to `outputs/pilot/report.md`.

---

## 9. Evaluation metrics (`evaluate(predictions) -> dict`)

All computed on the **10-option probabilities** after scoring. Save per-example predictions (probs, label, flags) so every metric can be recomputed.

### 9.1 Decision quality
| Metric | Definition | Why / source |
| --- | --- | --- |
| Top-1 accuracy | share where argmax == label | headline; LoRA, Robinson et al., DDXPlus |
| Macro-F1 | F1 per true condition (by name, across option positions), unweighted mean; "none of these" counted as its own class | imbalance |
| Top-3 accuracy | label in top-3 options | differential-style shortlist |
| Unseen-condition accuracy | top-1 on `test_unseen` | RQ3 |
| "None" recall | share of `test_none` answered "none of these" | RQ3; CLINC150 OOS idea; Kadavath et al. |
| "None" precision | of all "none" answers, share correct; computed on `test_seen` + `test_none` pooled (on `test_none` alone it is always 100%) | false rejections |
| Letter-bias check | (a) distribution of predicted letters vs true letters (chi-square or max deviation); (b) accuracy after re-shuffling options with a different seed; report the share of examples whose predicted *condition* changes | Zheng et al. |

### 9.2 Clinical safety
| Metric | Definition |
| --- | --- |
| Severe-condition recall | recall over patients whose true condition has severity ≤ 2 |
| Severe misses after escalation | count/share of severity ≤ 2 patients where `action == "suggest"` and the suggestion is wrong |
| Action distribution | share suggest / escalate / reject, overall and for severe cases |

### 9.3 Confidence / calibration
| Metric | Definition | Source |
| --- | --- | --- |
| ECE (15 equal-width bins) | Σ_m (|B_m|/n)·|acc(B_m) − conf(B_m)| using top-1 confidence | Guo et al. |
| Reliability diagram | accuracy vs confidence per bin + gap bars + diagonal; bin counts shown | Guo et al. |
| NLL | −mean log p(label) | proper scoring rule |
| Brier score | mean over examples of Σ_k (p_k − y_k)² over the 10 options | Brier (1950) |
| Distance to differential | total variation ½·Σ_k |p_k − d_k| between model probs over listed real options (renormalised, excluding "none") and `differential_over_options`; non-none examples only | DDXPlus |
| Risk–coverage curve + AURC | sort by confidence; for each threshold, coverage (share answered) and accuracy on answered; area under risk curve | Geifman & El-Yaniv |

Implement ECE, temperature scaling and the reliability diagram **from scratch** (they are student tasks); scikit-learn only for F1/confusion matrix.

### 9.4 Efficiency (the LoRA/PEFT claims)
| Metric | How |
| --- | --- |
| Trainable params (count, %) | hand formula + `print_trainable_parameters()` |
| Full-fine-tuning memory estimate | ≈ 16 bytes × total params (weights + grads + 2 Adam states, fp32) — printed as a comparison |
| Peak GPU memory | `torch.cuda.reset_peak_memory_stats()` before; `max_memory_allocated()` after training |
| Training time | wall-clock per epoch and per step |
| Adapter size on disk | MB of saved adapter |
| Latency per decision | median and p95 ms, batch 1 and batch 32, on 200 test prompts after 10 warm-up calls, `torch.cuda.synchronize()` around timing: (a) single-pass scoring, merged LoRA; (b) unmerged LoRA; (c) generate-then-parse baseline (`generate` up to 16 new tokens, greedy, parse the letter) |

---

## 10. Plots (saved as PNG, used in the final slides)
1. Zero-shot vs LoRA: accuracy, macro-F1, ECE (bar chart).
2. Accuracy vs rank r (E2), with error bars over seeds; x-axis log2.
3. Accuracy vs trainable parameters (E2 + E3 points).
4. LoRA vs QLoRA vs DoRA: accuracy and peak memory.
5. Reliability diagrams: E0, E1 before T, E1 after T (side by side).
6. Risk–coverage curve for E1 (after T).
7. Latency comparison (single pass merged / unmerged / generate).
8. Confusion matrix of the most confused condition pairs (top 15).

Style: plain, readable, black/grey with one accent colour, labelled axes with units, titles that state the finding.

---

## 11. Repository layout

```
mini-jev/
  README.md                    # what, why, how to run, research-use disclaimer
  requirements.txt             # pinned after pilot
  configs/
    default.yaml               # E1 settings
    experiments/*.yaml         # E0..E9 overrides
  minijev/
    __init__.py
    config.py                  # dataclass + YAML loading
    seed.py                    # set_seed
    data/
      ddxplus.py               # download/load, schema checks, condition map
      text.py                  # patient_to_text
      splits.py                # held-out conditions, stratified sampling, save/load ids
      decision.py              # build_decision_example, letter tokens
    model/
      load.py                  # load base (fp32/fp16/4-bit), attach LoRA/DoRA via PEFT
      lora_scratch.py          # teaching implementation of LoRALinear (used by tests + task notebook)
      scoring.py               # score_options (logits_to_keep / fallback)
    train.py                   # custom training loop, hard/soft loss
    calibrate.py               # fit_temperature, contextual calibration (E0b)
    decide.py                  # decide(), escalation rule
    metrics.py                 # all metrics in §9
    latency.py                 # latency benchmark
    plots.py                   # all plots in §10
  scripts/
    pilot.py
    run_experiment.py          # --config configs/experiments/e2_rank.yaml
    aggregate_results.py       # collects outputs/*/metrics.json into results table + plots
  notebooks/
    01_task_notebook.ipynb
    02_solution_notebook.ipynb
  tests/
    test_text.py               # no raw codes left, deterministic with seed
    test_decision.py           # 10 options, 1 none, label valid, held-out never in train
    test_lora_scratch.py       # zero init == base output; merge == unmerged output
    test_metrics.py            # ECE/Brier on hand-computed toy cases; T scaling keeps argmax
    test_scoring.py            # letter tokens single + distinct; shapes
  outputs/                     # gitignored
```

### 11.1 `LoRALinear` from scratch (teaching module, must pass tests)
```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        # freeze base; A: (r, in_features) random (kaiming_uniform), B: (out_features, r) zeros
        # scale = alpha / r
    def forward(self, x):
        # base(x) + dropout(x) @ A.T @ B.T * scale
    def merge(self) -> nn.Linear:
        # return a plain Linear with W = W0 + scale * B @ A
```
Tests: output equals `base(x)` at init; after random B, `merge()(x)` ≈ `forward(x)` (atol 1e-5); trainable params == r·(in+out).

---

## 12. Notebooks

### 12.1 Task notebook (`01_task_notebook.ipynb`) — must run end-to-end on free Colab T4 in **< 60 min**
Structure (markdown theory + code; TODO cells with `assert` checks that tell students if they got it right):
1. **Setup** — installs, HF login, seed, GPU check. Research-use disclaimer.
2. **Why PEFT** — memory of full fine-tuning vs LoRA. *Task:* compute trainable params by hand for r=8 on q+v of Qwen3-0.6B.
3. **LoRA theory** — h = W0x + (alpha/r)BAx, A/B shapes, r, alpha, B=0 init, merging, intrinsic dimension intuition.
4. **Task: implement `LoRALinear`** (forward + merge) — checked by asserts.
5. **The data** — load a small DDXPlus slice, show raw codes vs converted text.
6. **Decision format** — multiple-choice prompting, option building. *Task:* implement `score_options` (last-position logits for 10 letters → softmax).
7. **Zero-shot baseline (E0)** on ≈ 500 test examples.
8. **LoRA training (E1)** with PEFT on `train_fast` (1 epoch, capped steps so it fits the budget).
9. **Evaluation** — accuracy, macro-F1. *Task:* implement ECE and draw the reliability diagram. *Task:* fit temperature T.
10. **Decide or escalate** — run `decide()` on a few patients; explain the rule.
11. **Summary + questions** for students.

Time budget (estimates; confirm in pilot): setup + data 8 min, E0 3 min, E1 training 15 min, evaluation 5 min, calibration + plots 2 min → ≈ 35 min, with slack.

### 12.2 Solution notebook (`02_solution_notebook.ipynb`)
- All tasks solved.
- Runs E0, E0b, E1 live (fast setting) and **loads saved results** of E2–E9 from `outputs/` (or reruns them with a flag `RUN_ALL=True`, which takes longer).
- Produces all plots from §10 and a final results table.
- Fully reproducible: fixed seeds, pinned versions, saved split ids.

---

## 13. Reproducibility and quality rules
- Every run writes `config.yaml`, `metrics.json`, `predictions.parquet`, `train_log.csv`, `env.txt` (library versions, GPU name).
- No metric computed on data used for training or for fitting T.
- Held-out conditions verified absent from every training prompt (test asserts it).
- Same evaluation code path for zero-shot and LoRA models.
- No hard-coded secrets; HF token from environment / Colab secrets.
- Type hints and docstrings on public functions; `pytest` must pass.
- Log and report anything dropped (over-length prompts, unmapped conditions, unparsable rows).

---

## 14. Expected outcomes (hypotheses, NOT results — replace with measured numbers)
- E0 zero-shot: low top-1 (roughly 20–35% with 10 options; chance 10%).
- E1 LoRA: large jump (plausibly 70–90%, depending on `max_findings`).
- E2: accuracy plateaus around r = 4–8; r = 1–2 slightly lower.
- E3: q+v close to all-linear at a fraction of the parameters.
- E4: 1.7B 4-bit a few points above 0.6B at similar memory.
- E5: DoRA gain mostly at low rank.
- E6: lower accuracy on unseen conditions; "none" recall below seen-class accuracy.
- E7: LoRA model overconfident before T; ECE drops after T, accuracy unchanged.
- E8: better calibration / distance to differential, similar top-1.
- Latency: single-pass scoring tens of ms per patient on T4; generate-then-parse several times slower; merged LoRA same speed as base.

Main risk: task too easy with full evidence → flat ablations. Control with `max_findings` (pilot step 5).

---

## 15. Risks and mitigations
| Risk | Mitigation |
| --- | --- |
| Letters not single tokens | fallback to no-space letters or digits with summed log-probs (§6.3) |
| Full-logit memory blow-up | `logits_to_keep=1` or hidden-state × selected lm_head rows (§7.1) |
| fp16 NaNs on T4 | fp32 base + autocast + GradScaler; grad clip 1.0; lower lr to 1e-4 |
| Accuracy saturates | lower `max_findings`; more hard negatives |
| Letter-position bias | shuffle each epoch; letter-bias check |
| Gated / missing HF mirror | use official release files; document both paths |
| Condition names in French | always map via `release_conditions.json` |
| Colab slower than estimated | cap steps; reduce `train_fast` to 80 per condition |
| QLoRA install issues on Colab | treat E4 as optional; document versions that work |

---

## 16. Milestones (final presentation 19 Jan 2027)
| By | Milestone |
| --- | --- |
| 7 Dec 2026 | Pilot run done; schema, tokens, timings, `max_findings` decided; `requirements.txt` pinned |
| 14 Dec 2026 | Data pipeline + tests; E0, E0b, E1 working end to end with metrics |
| 31 Dec 2026 | E2–E9 run; results aggregated; all plots |
| 10 Jan 2027 | Task and solution notebooks complete; full Colab dry-run under 60 min |
| 15 Jan 2027 | Final slides and demo rehearsed |

---

## 17. Definition of done
- [ ] `pytest` passes.
- [ ] Pilot report exists with verified schema, token ids, timings and the chosen `max_findings`.
- [ ] E0–E9 metrics saved; aggregate table + all §10 plots generated.
- [ ] Task notebook runs top to bottom on a fresh free Colab T4 in < 60 min and shows: trainable-parameter count, zero-shot vs LoRA accuracy, a reliability diagram, temperature T, and a `decide()` example.
- [ ] Solution notebook reproduces reported numbers from saved split ids and seeds.
- [ ] README explains setup, how to run each experiment, and the research-use disclaimer.
