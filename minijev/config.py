"""Typed configuration, loaded from YAML."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


@dataclass
class DataConfig:
    max_findings: Optional[int] = 6
    n_options: int = 10
    max_hard_negatives: int = 5
    none_prob: float = 0.10
    max_tokens: int = 512
    train_subset: str = "train_fast"


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-0.6B"
    load_in_4bit: bool = False


@dataclass
class LoraSettings:
    r: int = 8
    alpha: int = 16
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    dropout: float = 0.05
    use_dora: bool = False
    use_rslora: bool = False


@dataclass
class TrainConfig:
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_frac: float = 0.03
    micro_batch: int = 8
    grad_accum: int = 2
    epochs: int = 1
    grad_clip: float = 1.0
    soft_label_lambda: float = 1.0


@dataclass
class Config:
    run_name: str = "e1_lora_default"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraSettings = field(default_factory=LoraSettings)
    train: TrainConfig = field(default_factory=TrainConfig)

    def save(self, path: str | Path) -> None:
        """Write the full configuration as YAML."""
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False), encoding="utf-8")


def _apply(obj: Any, values: dict, where: str = "") -> None:
    known = {f.name for f in fields(obj)}
    for key, value in values.items():
        if key not in known:
            raise KeyError(f"unknown config key: {where}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _apply(current, value or {}, f"{where}{key}.")
        else:
            setattr(obj, key, value)


def load_config(*paths: str | Path) -> Config:
    """Load the default config, then apply each override file in order."""
    cfg = Config()
    for path in (DEFAULT_CONFIG, *paths):
        _apply(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return cfg
