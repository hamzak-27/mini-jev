import pytest

from minijev.config import Config, load_config


def test_default_yaml_matches_dataclass_defaults():
    assert load_config() == Config()


def test_override_and_round_trip(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text("lora: {r: 2, alpha: 4}\n")
    cfg = load_config(path)
    assert (cfg.lora.r, cfg.lora.alpha, cfg.lora.dropout) == (2, 4, 0.05)
    cfg.save(tmp_path / "saved.yaml")
    assert load_config(tmp_path / "saved.yaml") == cfg


def test_unknown_key_fails(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text("lora: {rank: 2}\n")
    with pytest.raises(KeyError, match="lora.rank"):
        load_config(path)
