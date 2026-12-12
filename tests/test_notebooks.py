"""Execute every lesson.ipynb and solution.ipynb under modules/ with the ds_learning kernel.

assignment.ipynb is skipped on purpose: it contains the learner's blanks.
DSLEARN_STRICT=1 makes any FAIL from the grader raise, so a solution must pass all its checks.
Progress is written to a temp file so tests never touch the learner's progress.
"""
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(
    p for p in (REPO / "modules").rglob("*.ipynb")
    if p.name in ("lesson.ipynb", "solution.ipynb") and ".ipynb_checkpoints" not in p.parts
)


def test_notebooks_found():
    assert NOTEBOOKS, "no lesson/solution notebooks found under modules/"


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: str(p.relative_to(REPO)))
def test_notebook_runs(nb_path, tmp_path, monkeypatch):
    monkeypatch.setenv("DSLEARN_PROGRESS", str(tmp_path / "progress.json"))
    monkeypatch.setenv("DSLEARN_STRICT", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(nb_path, as_version=4)
    client = NotebookClient(
        nb, timeout=900, kernel_name="ds_learning",
        resources={"metadata": {"path": str(nb_path.parent)}},
    )
    client.execute()
