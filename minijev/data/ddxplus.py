"""Download and load DDXPlus, with schema checks that fail loudly."""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from minijev.config import ROOT

REPO_ID = "aai530-group6/ddxplus"
REVISION = "2ad986acc1ec62fb4a94171acc43f4fdd5bfde53"  # pinned so row ids stay valid
RAW_DIR = ROOT / "data" / "raw"
SPLIT_FILES = {"train": "train.csv", "validate": "validate.csv", "test": "test.csv"}
COLUMNS = {"AGE", "SEX", "PATHOLOGY", "EVIDENCES", "INITIAL_EVIDENCE", "DIFFERENTIAL_DIAGNOSIS"}

# Misspelt in the source file; corrected for display only.
NAME_FIXES = {"Larygospasm": "Laryngospasm"}


@dataclass(frozen=True)
class Condition:
    key: str  # name used in the patient files
    name: str  # English name shown in prompts
    icd10: str
    severity: int  # 1 (most severe) to 5


def ensure_file(filename: str) -> Path:
    """Return the local path of a dataset file, downloading it if missing."""
    path = RAW_DIR / filename
    if not path.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(REPO_ID, filename, repo_type="dataset", revision=REVISION, local_dir=RAW_DIR)
    return path


def load_conditions() -> dict[str, Condition]:
    """Canonical map: condition key -> English name, ICD-10 code, severity."""
    raw = json.loads(ensure_file("release_conditions.json").read_text(encoding="utf-8"))
    conditions = {}
    for key, c in raw.items():
        name = c["cond-name-eng"]
        conditions[key] = Condition(key, NAME_FIXES.get(name, name), c["icd10-id"], int(c["severity"]))
    if len(conditions) != 49:
        raise ValueError(f"expected 49 conditions, found {len(conditions)}")
    if len({c.name for c in conditions.values()}) != 49:
        raise ValueError("English condition names are not unique")
    if not all(1 <= c.severity <= 5 for c in conditions.values()):
        raise ValueError("severity outside 1-5")
    return conditions


def load_evidences() -> dict[str, dict]:
    """Evidence dictionary: code -> question, type and value meanings."""
    evidences = json.loads(ensure_file("release_evidences.json").read_text(encoding="utf-8"))
    if len(evidences) != 223:
        raise ValueError(f"expected 223 evidences, found {len(evidences)}")
    for code, e in evidences.items():
        if e["data_type"] not in {"B", "C", "M"} or not e["question_en"]:
            raise ValueError(f"unexpected evidence entry: {code}")
    return evidences


def load_patients(split: str) -> pd.DataFrame:
    """Load one official split. The index is `patient_id`, the row number in the CSV."""
    df = pd.read_csv(ensure_file(SPLIT_FILES[split]))
    if set(df.columns) != COLUMNS:
        raise ValueError(f"unexpected columns in {split}: {sorted(df.columns)}")
    if df.isna().any().any():
        raise ValueError(f"missing values in {split}")
    if not set(df["SEX"]) <= {"M", "F"}:
        raise ValueError(f"unexpected SEX values in {split}")
    unknown = set(df["PATHOLOGY"]) - set(load_conditions())
    if unknown:
        raise ValueError(f"unmapped conditions in {split}: {sorted(unknown)}")
    df.index.name = "patient_id"
    return df


def parse_list(value: str) -> list:
    """Parse a string-encoded list column."""
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError(f"expected a list, got {value[:80]!r}")
    return parsed
