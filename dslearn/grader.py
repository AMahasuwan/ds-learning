"""Auto-checks for assignment notebooks.

Every check prints one line, PASS or FAIL, with a plain-English hint on failure,
and records the result in progress/progress.json (read by the Streamlit home page).

Environment variables:
    DSLEARN_PROGRESS  path of the progress file (default: <repo>/progress/progress.json)
    DSLEARN_MODULE    module id to record under (default: name of the current folder)
    DSLEARN_STRICT    if "1", a FAIL raises AssertionError (used by the notebook tests); nothing is recorded
    DSLEARN_NO_PROGRESS  if "1", nothing is recorded (set for the whole pytest session in tests/conftest.py)

Progress is also never recorded from lesson.ipynb / solution.ipynb (when the front end exposes the
notebook name) or by a pytest run aimed at the default progress file: only the learner's assignment counts.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROGRESS = REPO_ROOT / "progress" / "progress.json"
_module_override: str | None = None


def set_module(module_id: str) -> None:
    """Record all following checks under this module id, e.g. "m07_linear_regression"."""
    global _module_override
    _module_override = module_id


def _module_id() -> str:
    return _module_override or os.environ.get("DSLEARN_MODULE") or Path.cwd().name


def progress_path() -> Path:
    return Path(os.environ.get("DSLEARN_PROGRESS", DEFAULT_PROGRESS))


def load_progress() -> dict:
    path = progress_path()
    if not path.exists():
        return {"modules": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"modules": {}}


def _notebook_name() -> str:
    """File name of the running notebook when the front end exposes it (VS Code / Jupyter), else ""."""
    try:
        from IPython import get_ipython
        ns = getattr(get_ipython(), "user_ns", {}) or {}
    except Exception:
        return ""
    return Path(str(ns.get("__vsc_ipynb_file__") or ns.get("__session__") or "")).name


def recording_enabled() -> bool:
    """Only the learner's own work counts: never record from tests, strict runs or lesson/solution notebooks."""
    if os.environ.get("DSLEARN_NO_PROGRESS") == "1" or os.environ.get("DSLEARN_STRICT") == "1":
        return False
    if os.environ.get("PYTEST_CURRENT_TEST") and progress_path() == DEFAULT_PROGRESS:
        return False  # a test may record only into its own temp file, never the learner's
    return _notebook_name() not in ("lesson.ipynb", "solution.ipynb")


def _record(name: str, passed: bool) -> None:
    if not recording_enabled():
        return
    path = progress_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_progress()
    module = data.setdefault("modules", {}).setdefault(_module_id(), {})
    module[name] = {"passed": bool(passed), "time": _dt.datetime.now().isoformat(timespec="seconds")}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _report(name: str, passed: bool, hint: str = "") -> bool:
    if passed:
        print(f"PASS  {name}")
    else:
        print(f"FAIL  {name}: {hint}")
    _record(name, passed)
    if not passed and os.environ.get("DSLEARN_STRICT") == "1":
        raise AssertionError(f"{name}: {hint}")
    return passed


def _compare(value: Any, expected: Any, tol: float) -> tuple[bool, str]:
    """Return (passed, hint) for a scalar / string / bool comparison."""
    if value is None:
        return False, "your answer is None. Did you forget to assign the variable or to 'return' it?"
    if isinstance(expected, (bool, np.bool_)):
        if bool(value) == bool(expected):
            return True, ""
        return False, f"expected {bool(expected)}, got {bool(value)}."
    if isinstance(expected, str):
        if str(value) == expected:
            return True, ""
        return False, f"expected the text {expected!r}, got {value!r}."
    try:
        v = float(value)
        e = float(expected)
    except (TypeError, ValueError):
        if value == expected:
            return True, ""
        return False, f"expected {expected!r}, got {value!r}."
    if np.isnan(v):
        return False, "your answer is NaN (not a number). Check for 0/0, log of a negative number or empty data."
    if abs(v - e) <= tol * max(1.0, abs(e)):
        return True, ""
    hint = f"expected about {e:.6g}, got {v:.6g}."
    if e != 0 and abs(v + e) <= tol * max(1.0, abs(e)):
        hint += " The sign is flipped."
    elif e != 0 and abs(v / e - 1) < 0.2:
        hint += " Close but not within tolerance: check n vs n-1, or a rounding step."
    return False, hint


def check(name: str, value: Any, expected: Any, tol: float = 1e-6) -> bool:
    """Check one scalar, string or bool answer. tol is relative for |expected| > 1, absolute otherwise."""
    passed, hint = _compare(value, expected, tol)
    return _report(name, passed, hint)


def check_array(name: str, value: Any, expected: Any, tol: float = 1e-6) -> bool:
    """Check an array answer: same shape and all elements within tol (np.allclose)."""
    if value is None:
        return _report(name, False, "your answer is None. Did you forget to assign the variable or to 'return' it?")
    v = np.asarray(value)
    e = np.asarray(expected)
    if v.shape != e.shape:
        hint = f"shape is {v.shape}, expected {e.shape}."
        if v.shape == e.shape[::-1]:
            hint += " It looks transposed: try .T"
        elif v.size == e.size:
            hint += " Same number of elements: try .reshape()"
        return _report(name, False, hint)
    if not np.issubdtype(v.dtype, np.number) and not np.issubdtype(v.dtype, np.bool_):
        same = bool(np.all(v == e))
        return _report(name, same, "" if same else "some elements differ from the expected values.")
    if np.any(np.isnan(v)) and not np.any(np.isnan(e)):
        return _report(name, False, "your array contains NaN values.")
    close = np.isclose(v, e, rtol=tol, atol=tol, equal_nan=True)
    if bool(close.all()):
        return _report(name, True)
    n_bad = int((~close).sum())
    first = tuple(int(i) for i in np.argwhere(~close)[0])
    hint = (f"{n_bad} of {v.size} elements differ. First at index {first}: "
            f"got {v[first]:.6g}, expected {e[first]:.6g}.")
    return _report(name, False, hint)


def check_function(name: str, fn: Callable, cases: Iterable[tuple], tol: float = 1e-6) -> bool:
    """Call fn on each case and compare with the expected output.

    cases: iterable of (args, expected). args is a tuple of positional arguments,
    a dict of keyword arguments, or a single value (passed as one argument).
    """
    cases = list(cases)
    for i, (args, expected) in enumerate(cases, start=1):
        try:
            if isinstance(args, dict):
                got = fn(**args)
            elif isinstance(args, tuple):
                got = fn(*args)
            else:
                got = fn(args)
        except NotImplementedError:
            return _report(name, False, "the function is not written yet (it raises NotImplementedError).")
        except Exception as exc:
            return _report(name, False, f"case {i} with input {args!r} raised {type(exc).__name__}: {exc}")
        if np.ndim(expected) > 0:
            g = np.asarray(got) if got is not None else None
            e = np.asarray(expected)
            ok = g is not None and g.shape == e.shape and bool(np.allclose(g, e, rtol=tol, atol=tol))
            hint = "" if ok else f"case {i} with input {args!r}: got {got!r}, expected {expected!r}."
        else:
            ok, why = _compare(got, expected, tol)
            hint = "" if ok else f"case {i} with input {args!r}: {why}"
        if not ok:
            return _report(name, False, hint)
    return _report(name, True)


def summary(module_id: str | None = None) -> dict:
    """Print and return the pass count for a module (default: current module)."""
    mid = module_id or _module_id()
    results = load_progress().get("modules", {}).get(mid, {})
    n_pass = sum(1 for r in results.values() if r.get("passed"))
    print(f"{mid}: {n_pass}/{len(results)} checks passed")
    return {"module": mid, "passed": n_pass, "total": len(results)}
