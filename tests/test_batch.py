"""Batch groups and result aggregation."""
import importlib.util
from pathlib import Path

import pandas as pd

from minijev.config import ROOT, load_config


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


batch = _script("run_batch")
aggregate = _script("aggregate_results")


def test_every_experiment_config_loads():
    for path in sorted((ROOT / "configs" / "experiments").glob("*.yaml")):
        cfg = load_config(path)
        assert cfg.run_name == path.stem, path.name


def test_groups_cover_the_plan_once():
    names = [batch.run_name(c, s, False) for runs in batch.GROUPS.values() for c, s in runs]
    assert len(names) == len(set(names))
    assert len(names) == 2 + 15 + 8 + 3  # E1 seeds, E2 x 3 seeds, ablations, QLoRA + train_full
    for config, _ in (pair for runs in batch.GROUPS.values() for pair in runs):
        assert (ROOT / config).exists()
    assert "e2_r4_seed43" in names and "e1_lora_default_seed44" in names and "e2_r4" in names


def test_rank_sweep_keeps_scale_two():
    for r in batch.RANKS:
        cfg = load_config(ROOT / f"configs/experiments/e2_r{r}.yaml")
        assert cfg.lora.alpha == 2 * cfg.lora.r == 2 * r


def test_experiment_of_strips_only_the_seed():
    assert aggregate.experiment_of("e2_r16_seed43") == "e2_r16"
    assert aggregate.experiment_of("e2_r16") == "e2_r16"
    assert aggregate.experiment_of("e1_lora_default_seed44") == "e1_lora_default"


def test_summary_mean_and_std_over_seeds():
    keys = [k for k, _, _ in aggregate.SUMMARY_COLUMNS]
    rows = [dict.fromkeys(keys, 0.0) | {"experiment": "e2_r4", "seen_acc": a} for a in (0.7, 0.8, 0.9)]
    rows.append(dict.fromkeys(keys, 0.0) | {"experiment": "e0_zero_shot", "seen_acc": 0.1})
    s = aggregate.summarise(pd.DataFrame(rows))
    assert s.loc["e2_r4", "n_seeds"] == 3
    assert abs(s.loc["e2_r4", "seen_acc_mean"] - 0.8) < 1e-12
    assert abs(s.loc["e2_r4", "seen_acc_std"] - 0.1) < 1e-12
    assert pd.isna(s.loc["e0_zero_shot", "seen_acc_std"])
    assert "0.800 ± 0.100" in aggregate.summary_markdown(s)


def test_run_names_work_from_any_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert batch.run_name("configs/experiments/e2_r4.yaml", 43, False) == "e2_r4_seed43"
