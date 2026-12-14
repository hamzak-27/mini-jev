from minijev.data.splits import PATIENT_COLUMNS


def test_heldout_choice(conditions, heldout):
    assert len(set(heldout)) == 8
    assert {conditions[k].severity for k in heldout} == {1, 2, 3, 4, 5}


def test_subsets(heldout, subset):
    for name in ("train_fast", "train_full", "val", "test_seen"):
        assert subset(name)["PATHOLOGY"].nunique() == 41
        assert not set(subset(name)["PATHOLOGY"]) & set(heldout)
    assert set(subset("test_unseen")["PATHOLOGY"]) == set(heldout)
    assert set(subset("train_fast").index) <= set(subset("train_full").index)
    seen, unseen, none = (set(subset(n).index) for n in ("test_seen", "test_unseen", "test_none"))
    assert not seen & unseen and not seen & none and not unseen & none


def test_no_patient_shared_between_train_val_and_test(subset):
    def patients(*names):
        return {tuple(r) for n in names for r in subset(n)[PATIENT_COLUMNS].to_numpy()}

    train, val, test = patients("train_full"), patients("val"), patients("test_seen", "test_unseen", "test_none")
    assert not train & val and not train & test and not val & test
