"""Held-out conditions and stratified subsets. Only row ids are stored."""
from __future__ import annotations

import json
from typing import Iterable

import numpy as np
import pandas as pd

from minijev.config import ROOT
from minijev.data.ddxplus import REPO_ID, REVISION, Condition, load_patients

SPLIT_DIR = ROOT / "data" / "splits"
SUBSET_DIR = ROOT / "data" / "subsets"  # small, committed: no download needed
HELDOUT_FILE = ROOT / "data" / "heldout_conditions.json"

# Columns that make two patients identical.
PATIENT_COLUMNS = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES", "INITIAL_EVIDENCE"]

SUBSET_SOURCE = {
    "train_fast": "train",
    "train_full": "train",
    "val": "validate",
    "test_seen": "test",
    "test_unseen": "test",
    "test_none": "test",
}


def choose_heldout(
    conditions: dict[str, Condition], test_counts: dict[str, int], n: int = 8, min_test: int = 300, seed: int = 42
) -> list[str]:
    """Pick `n` conditions: one per severity level, the rest in proportion to level size."""
    rng = np.random.default_rng(seed)
    levels = sorted({c.severity for c in conditions.values()})
    eligible = {
        s: sorted(k for k, c in conditions.items() if c.severity == s and test_counts.get(k, 0) >= min_test)
        for s in levels
    }
    total = sum(len(v) for v in eligible.values())
    share = {s: n * len(eligible[s]) / total for s in levels}
    quota = {s: 1 for s in levels}
    while sum(quota.values()) < n:
        quota[max(levels, key=lambda s: share[s] - quota[s])] += 1
    return sorted(str(k) for s in levels for k in rng.choice(eligible[s], quota[s], replace=False))


def sample_per_condition(
    pathology: pd.Series, keys: Iterable[str], n: int, rng: np.random.Generator, exclude: Iterable[int] = ()
) -> dict[str, list[int]]:
    """Up to `n` random row ids per condition, in random order within each."""
    exclude = set(exclude)
    groups = pathology.groupby(pathology).groups
    picked = {}
    for key in keys:
        ids = np.array([i for i in groups.get(key, []) if i not in exclude], dtype=int)
        picked[key] = [int(i) for i in rng.permutation(ids)[:n]]
    return picked


def drop_copies(df: pd.DataFrame, *others: pd.DataFrame) -> pd.DataFrame:
    """Remove patients that also occur in `others` (the generator repeats some)."""
    seen = set().union(*(set(pd.util.hash_pandas_object(o[PATIENT_COLUMNS], index=False)) for o in others))
    return df[~pd.util.hash_pandas_object(df[PATIENT_COLUMNS], index=False).isin(seen).to_numpy()]


def make_subsets(
    train: pd.Series, validate: pd.Series, test: pd.Series, seen: list[str], heldout: list[str], seed: int = 42
) -> dict[str, list[int]]:
    """Sample every subset from the PATHOLOGY columns of the official splits.

    `train_fast` is contained in `train_full`; the three test subsets are disjoint.
    """
    rng = np.random.default_rng(seed)

    def flat(groups: dict[str, list[int]]) -> list[int]:
        return sorted(i for ids in groups.values() for i in ids)

    full = sample_per_condition(train, seen, 600, rng)
    out = {
        "train_fast": flat({k: ids[:120] for k, ids in full.items()}),
        "train_full": flat(full),
        "val": flat(sample_per_condition(validate, seen, 49, rng)),
        "test_seen": flat(sample_per_condition(test, seen, 60, rng)),
        "test_unseen": flat(sample_per_condition(test, heldout, 100, rng)),
    }
    used = set(out["test_seen"]) | set(out["test_unseen"])
    # About half seen and half held-out patients, so both can be reported.
    out["test_none"] = sorted(
        flat(sample_per_condition(test, seen, 12, rng, used))
        + flat(sample_per_condition(test, heldout, 63, rng, used))
    )
    return out


def save_subset(name: str, ids: list[int], seed: int) -> None:
    """Write the row ids of a subset, with what is needed to reproduce it."""
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "subset": name,
        "source_split": SUBSET_SOURCE[name],
        "repo": REPO_ID,
        "revision": REVISION,
        "seed": seed,
        "n": len(ids),
        "patient_ids": ids,
    }
    (SPLIT_DIR / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")


def load_heldout() -> list[str]:
    """Keys of the held-out conditions."""
    return json.loads(HELDOUT_FILE.read_text(encoding="utf-8"))["conditions"]


def load_subset(name: str) -> pd.DataFrame:
    """Patients of a subset, indexed by `patient_id`. Rows are stored as parquet."""
    ids = json.loads((SPLIT_DIR / f"{name}.json").read_text(encoding="utf-8"))["patient_ids"]
    cache = SUBSET_DIR / f"{name}.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        if list(df.index) == ids:
            return df
    df = load_patients(SUBSET_SOURCE[name]).loc[ids]
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df
