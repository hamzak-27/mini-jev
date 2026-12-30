# Mini-Jev

LoRA fine-tuning of a small LLM (`Qwen/Qwen3-0.6B`) into a calibrated decision model. Given a patient
description and ten lettered options, one forward pass gives a probability for each option.

> **Research and teaching use only.** This is not a medical device and must not be used for clinical
> decisions. All patients are synthetic (DDXPlus).

The full specification is in [MINI_JEV_PROJECT_SPEC.md](MINI_JEV_PROJECT_SPEC.md).

## Setup

```
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

On Linux or Colab the interpreter is `.venv/bin/python`, or use `pip install -r requirements.txt` directly.

## Data

```
.venv/Scripts/python.exe scripts/prepare_data.py
.venv/Scripts/python.exe -m pytest
```

The subsets are already in `data/subsets/`, so this step is only needed to rebuild them. The script downloads [DDXPlus](https://huggingface.co/datasets/aai530-group6/ddxplus) (about 850 MB, CC-BY 4.0)
at a pinned revision, chooses the eight held-out conditions and samples every subset. A patient's id is its row
number in the source CSV. The chosen conditions and ids are stored in `data/heldout_conditions.json` and
`data/splits/`, so every run uses the same patients.

If the mirror is unavailable, the authors publish the original release on
[figshare](https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374). Check that its row order matches
before using the stored ids.

## Pilot run (Colab T4)

[Open the pilot notebook in Colab](https://colab.research.google.com/github/hamzak-27/mini-jev/blob/main/notebooks/runs/00_pilot.ipynb),
choose a T4 GPU runtime and run all cells (about 15 minutes). It writes `outputs/pilot/report.md`.

Locally, `python scripts/pilot.py --smoke` runs a tiny version on CPU to check the code.

## Status

- [x] Repository, configuration and data pipeline
- [x] Scoring, LoRA from scratch, metrics, calibration
- [x] Training loop and pilot script
- [x] Pilot run on a T4: plain prompt, `max_findings = 6`, E0 7.9% → E1 81.2% (see `docs/pilot/report.md`)
- [x] Experiment runner; E0, E0b, E1 configs and Colab notebook (`notebooks/runs/01_e0_e1.ipynb`)
- [x] E0, E0b, E1 run on a T4: E1 81.6% on test_seen, 37.5% on unseen conditions, "none" recall 38% (`docs/results/`)
- [x] E2 to E9 configs, resumable batch runner and four Colab notebooks (`notebooks/runs/02_*` to `05_*`)
- [x] Aggregation and plots (`scripts/aggregate_results.py` → `docs/results/summary.md`, `docs/figures/`)
- [ ] Experiments E2 to E9 run
- [ ] Task and solution notebooks
