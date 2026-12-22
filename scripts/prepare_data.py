"""Choose held-out conditions, sample all subsets and cache their rows.

Usage: python scripts/prepare_data.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minijev.data import ddxplus, splits  # noqa: E402

SEED = 42
MIN_TEST = 300


def main() -> None:
    conditions = ddxplus.load_conditions()
    ddxplus.load_evidences()
    frames = {s: ddxplus.load_patients(s) for s in ddxplus.SPLIT_FILES}
    for name, df in frames.items():
        print(f"{name}: {len(df):,} patients")

    counts = frames["test"]["PATHOLOGY"].value_counts().to_dict()
    heldout = splits.choose_heldout(conditions, counts, min_test=MIN_TEST, seed=SEED)
    seen = [k for k in conditions if k not in heldout]
    record = {
        "seed": SEED,
        "min_test_patients": MIN_TEST,
        "conditions": heldout,
        "severity": {k: conditions[k].severity for k in heldout},
    }
    splits.HELDOUT_FILE.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("held out:", record["severity"])

    # No evaluation patient may also be a training patient, nor a test patient a validation one.
    train = splits.drop_copies(frames["train"], frames["validate"], frames["test"])
    validate = splits.drop_copies(frames["validate"], frames["test"])
    print(f"copies removed: {len(frames['train']) - len(train):,} train, "
          f"{len(frames['validate']) - len(validate):,} validate")
    pathologies = [df["PATHOLOGY"] for df in (train, validate, frames["test"])]
    subsets = splits.make_subsets(*pathologies, seen, heldout, SEED)
    splits.SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in subsets.items():
        rows = frames[splits.SUBSET_SOURCE[name]].loc[ids]
        splits.save_subset(name, ids, SEED)
        rows.to_parquet(splits.SUBSET_DIR / f"{name}.parquet")
        per = rows["PATHOLOGY"].value_counts()
        print(f"{name}: {len(ids):,} patients, {len(per)} conditions, {per.min()}-{per.max()} each")


if __name__ == "__main__":
    main()
