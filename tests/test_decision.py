import pytest

from minijev.config import DataConfig
from minijev.data.decision import LETTERS, NONE_OPTION, SUBSET_RULES, build_decision_example


@pytest.fixture(scope="session")
def build(conditions, evidences, heldout, subset):
    def run(name, limit=None, epoch=0, cfg=DataConfig(), count_tokens=None):
        df = subset(name)
        df = df if limit is None else df.sample(limit, random_state=0)
        return [
            build_decision_example(
                pid, row, name, conditions, evidences, heldout, cfg, epoch=epoch, count_tokens=count_tokens
            )
            for pid, row in df.iterrows()
        ]

    return run


@pytest.mark.parametrize("name", SUBSET_RULES)
def test_structure(build, name):
    for ex in build(name, 500):
        assert len(ex["options"]) == len(set(ex["options"])) == 10
        assert ex["options"].count(NONE_OPTION) == 1
        answer = ex["options"][ex["label_idx"]]
        assert answer == (NONE_OPTION if ex["is_none_case"] else ex["true_condition"])
        assert (ex["true_condition"] in ex["options"]) != ex["is_none_case"]
        none_idx = ex["options"].index(NONE_OPTION)
        assert ex["severity_by_option"][none_idx] is None
        assert ex["differential_over_options"][none_idx] == 0
        total = sum(ex["differential_over_options"])
        assert total == 0 or total == pytest.approx(1)
        assert ex["prompt"].endswith("\nAnswer:")
        for letter, option in zip(LETTERS, ex["options"]):
            assert f"\n{letter}) {option}\n" in ex["prompt"]


@pytest.mark.parametrize("name", ["train_fast", "train_full", "val", "test_seen"])
def test_heldout_never_listed_with_seen_subsets(build, conditions, heldout, name):
    names = {conditions[k].name for k in heldout}
    for epoch in range(2):
        for ex in build(name, epoch=epoch):
            assert not names & set(ex["options"])
            assert not ex["is_heldout_condition"]


def test_heldout_patient_rejected_in_training(conditions, evidences, heldout, subset):
    pid, row = next(subset("test_unseen").iterrows())
    with pytest.raises(ValueError, match="held-out"):
        build_decision_example(pid, row, "train_fast", conditions, evidences, heldout, DataConfig())


def test_unseen_lists_other_heldout(build, conditions, heldout):
    names = {conditions[k].name for k in heldout}
    for ex in build("test_unseen"):
        assert ex["is_heldout_condition"] and not ex["is_none_case"]
        assert len((names & set(ex["options"])) - {ex["true_condition"]}) >= 2


def test_none_rates(build):
    assert all(e["is_none_case"] for e in build("test_none"))
    assert not any(e["is_none_case"] for e in build("test_seen"))
    for name in ("train_fast", "val"):
        examples = build(name)
        assert 0.07 < sum(e["is_none_case"] for e in examples) / len(examples) < 0.13


def test_resampled_per_epoch_but_deterministic(build):
    first = build("train_fast", 50)
    assert first == build("train_fast", 50)
    assert all(a["prompt"] != b["prompt"] for a, b in zip(first, build("train_fast", 50, epoch=1)))


def test_letters_balanced(build):
    labels = [e["label_idx"] for e in build("train_fast")]
    for i in range(10):
        assert 0.08 < labels.count(i) / len(labels) < 0.12


def test_long_prompts_drop_findings(build):
    cfg = DataConfig(max_findings=None, max_tokens=120)
    examples = build("val", 200, cfg=cfg, count_tokens=lambda s: len(s.split()))
    assert any(e["n_dropped_findings"] > 0 for e in examples)
    assert all(len(e["prompt"].split()) <= 120 for e in examples)
