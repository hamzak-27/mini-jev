"""The committed notebooks are what scripts/build_notebooks.py writes, and differ only where intended."""
import importlib.util
import json
import sys

from minijev.config import ROOT

spec = importlib.util.spec_from_file_location("build_notebooks", ROOT / "scripts" / "build_notebooks.py")
build_notebooks = importlib.util.module_from_spec(spec)
sys.modules["build_notebooks"] = build_notebooks  # dataclasses look up their module
spec.loader.exec_module(build_notebooks)


def _code(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_committed_notebooks_are_up_to_date():
    for name, solution in (("01_task_notebook", False), ("02_solution_notebook", True)):
        on_disk = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
        assert on_disk == build_notebooks.build(solution), f"{name} is stale: run python scripts/build_notebooks.py"


def test_task_notebook_has_todos_and_solution_has_none():
    task, solution = build_notebooks.build(False), build_notebooks.build(True)
    task_cells = [c for c in _code(task) if c.startswith("# Task")]
    solution_cells = [c for c in _code(solution) if c.startswith("# Task")]
    assert len(task_cells) == len(solution_cells) == 6
    assert all("TODO" in c for c in task_cells)
    assert not any("TODO" in c or "NotImplementedError" in c for c in solution_cells)
    assert "contextual_calibration" in "".join(_code(solution))
    assert "contextual_calibration" not in "".join(_code(task))
