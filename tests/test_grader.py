"""Unit tests for dslearn.grader."""
import json

import numpy as np
import pytest

from dslearn import grader
from dslearn.data import resistor_values


@pytest.fixture(autouse=True)
def tmp_progress(tmp_path, monkeypatch):
    path = tmp_path / "progress.json"
    monkeypatch.setenv("DSLEARN_PROGRESS", str(path))
    monkeypatch.delenv("DSLEARN_STRICT", raising=False)
    monkeypatch.delenv("DSLEARN_NO_PROGRESS", raising=False)
    grader.set_module("test_module")
    yield path
    grader._module_override = None


def test_check_scalar_pass_and_fail(capsys, tmp_progress):
    assert grader.check("a", 1.0000001, 1.0)
    assert not grader.check("b", 2.0, 1.0)
    out = capsys.readouterr().out
    assert "PASS  a" in out and "FAIL  b" in out
    data = json.loads(tmp_progress.read_text())
    assert data["modules"]["test_module"]["a"]["passed"] is True
    assert data["modules"]["test_module"]["b"]["passed"] is False


def test_check_hints(capsys):
    grader.check("sign", -3.0, 3.0)
    grader.check("none", None, 3.0)
    grader.check("nan", float("nan"), 3.0)
    out = capsys.readouterr().out
    assert "sign is flipped" in out
    assert "None" in out
    assert "NaN" in out


def test_check_str_and_bool():
    assert grader.check("s", "ohm", "ohm")
    assert not grader.check("s2", "Ohm", "ohm")
    assert grader.check("t", True, True)
    assert not grader.check("t2", False, True)


def test_check_array(capsys):
    assert grader.check_array("arr", [1.0, 2.0], np.array([1.0, 2.0]))
    assert not grader.check_array("shape", np.ones((2, 3)), np.ones((3, 2)))
    assert not grader.check_array("vals", [1.0, 2.5], [1.0, 2.0])
    out = capsys.readouterr().out
    assert "transposed" in out
    assert "index (1,)" in out


def test_check_function(capsys):
    assert grader.check_function("sq", lambda x: x * x, [(2, 4), (3, 9)])
    assert grader.check_function("add", lambda a, b: a + b, [((1, 2), 3), ({"a": 1, "b": 1}, 2)])
    assert grader.check_function("vec", lambda x: np.asarray(x) * 2, [(([1, 2],), [2, 4])])
    assert not grader.check_function("bad", lambda x: x + 1, [(2, 4)])

    def todo(x):
        raise NotImplementedError

    assert not grader.check_function("todo", todo, [(1, 1)])
    assert not grader.check_function("boom", lambda x: 1 / 0, [(1, 1)])
    out = capsys.readouterr().out
    assert "not written yet" in out
    assert "ZeroDivisionError" in out


def test_strict_mode_raises(monkeypatch):
    monkeypatch.setenv("DSLEARN_STRICT", "1")
    with pytest.raises(AssertionError):
        grader.check("strict", 1.0, 2.0)


def test_summary(capsys):
    grader.check("x", 1, 1)
    grader.check("y", 1, 2)
    s = grader.summary()
    assert s == {"module": "test_module", "passed": 1, "total": 2}


def test_resistor_values_seeded():
    a = resistor_values(2000, 1000.0, 3.0, seed=7)
    b = resistor_values(2000, 1000.0, 3.0, seed=7)
    assert np.array_equal(a, b)
    assert abs(a.mean() - 1000.0) < 1.0
    assert abs(a.std() - 10.0) < 0.6
    with pytest.raises(ValueError):
        resistor_values(0)
