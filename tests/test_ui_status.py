"""Unit tests for the shared module status and notebook-path helpers in dslearn.ui."""
import json

import pytest

from dslearn import ui
from dslearn.course_map import MODULES


@pytest.fixture
def progress_file(tmp_path, monkeypatch):
    """Point the grader at a temp progress file (never the learner's progress/progress.json)."""
    path = tmp_path / "progress.json"
    monkeypatch.setenv("DSLEARN_PROGRESS", str(path))

    def write(modules: dict) -> None:
        path.write_text(json.dumps({"modules": modules}), encoding="utf-8")
    return write


def _r(passed: bool) -> dict:
    return {"passed": passed, "time": "2026-01-01T00:00:00"}


def test_not_started_when_no_progress_file(progress_file):
    assert ui.module_status("m07_linear_regression") == ("Not started", 0, 0, [])


def test_not_started_when_module_missing(progress_file):
    progress_file({"m01_linear_algebra": {"a": _r(True)}})
    assert ui.module_status("m07_linear_regression") == ("Not started", 0, 0, [])


def test_in_progress_lists_failing_checks(progress_file):
    progress_file({"m07_linear_regression": {"slope": _r(True), "intercept": _r(False), "r2": _r(False)}})
    status, n_pass, n_total, failing = ui.module_status("m07_linear_regression")
    assert (status, n_pass, n_total) == ("In progress", 1, 3)
    assert failing == ["intercept", "r2"]


def test_done_when_all_checks_pass(progress_file):
    progress_file({"m00_demo": {"mean": _r(True), "std": _r(True)}})
    assert ui.module_status("m00_demo") == ("Done", 2, 2, [])


def test_explicit_progress_dict_skips_file(progress_file):
    progress_file({"m00_demo": {"mean": _r(False)}})
    assert ui.module_status("m00_demo", {"m00_demo": {"mean": _r(True)}})[0] == "Done"


def test_corrupt_progress_file_is_not_started(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    path.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("DSLEARN_PROGRESS", str(path))
    assert ui.module_status("m00_demo")[0] == "Not started"


@pytest.mark.parametrize("module_id", [mid for mid, *_ in MODULES])
def test_notebook_paths_resolve_for_every_module(module_id):
    nbs = ui.module_notebooks(module_id)
    assert list(nbs) == ["lesson", "assignment", "solution"]
    for kind, rel in nbs.items():
        assert rel.startswith("modules/") and rel.endswith(f"/{module_id}/{kind}.ipynb")
        assert (ui.REPO_ROOT / rel).is_file()


def test_unknown_module_has_no_notebooks():
    assert ui.module_dir("m99_missing") is None
    assert ui.module_notebooks("m99_missing") == {}


PAGES = sorted((ui.REPO_ROOT / "app" / "pages").glob("[0-9][0-9]_*.py"))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_each_page_draws_one_panel_at_top(page):
    """Exactly one Assignment & status card per page, drawn before the first demo / step content."""
    src = page.read_text(encoding="utf-8")
    calls = src.count("page_header(") + src.count("assignment_panel(\"")
    assert calls == 1, f"{page.name}: {calls} panel sources"
    first = min(i for i in (src.find("page_header("), src.find("assignment_panel(\"")) if i >= 0)
    content = [j for j in (src.find(m) for m in ("demo_block(\"", "step_card(", "st.expander(")) if j >= 0]
    assert content and first < min(content), f"{page.name}: panel is not before the first demo / step content"


def test_module_nav_no_longer_draws_panel():
    import inspect
    assert "assignment_panel" not in inspect.getsource(ui.module_nav)
    assert "assignment_panel(module_id)" in inspect.getsource(ui.page_header)
