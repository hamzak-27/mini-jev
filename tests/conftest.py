"""Shared fixtures. Run scripts/prepare_data.py once before the tests."""
import pytest

from minijev.data import ddxplus, splits


@pytest.fixture(scope="session")
def conditions():
    return ddxplus.load_conditions()


@pytest.fixture(scope="session")
def evidences():
    return ddxplus.load_evidences()


@pytest.fixture(scope="session")
def heldout():
    return splits.load_heldout()


@pytest.fixture(scope="session")
def subset():
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = splits.load_subset(name)
        return cache[name]

    return get
