"""Move each demo's controls next to the chart they drive, using dslearn.ui.demo_block.

For every page in app/pages, inside each statement list (module body, ``with tab:`` body, ...):
a *segment* = the first statement holding an input widget, up to the next statement drawing a chart
(st.pyplot / st.plotly_chart / st.graphviz_chart). For each segment the script
  1. inserts ``_chartK, _ctlK, _notesK = demo_block("<page>_K")`` before the segment,
  2. aliases control-column variables (``c1, c2 = st.columns(2)`` -> ``c1 = c2 = _ctlK``),
  3. sends bare ``st.<widget>(`` calls in the segment to ``_ctlK.<widget>(``,
  4. draws the first chart into ``_chartK`` and its directly following ``st.caption`` into ``_notesK``.
Computation order, defaults, widget keys and all text are unchanged. Idempotent: pages that already
call demo_block are skipped.   Usage: python scripts/apply_controls_near_chart.py [--dry-run] [pages...]
"""
from __future__ import annotations
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "app" / "pages"
WIDGETS = {"slider", "select_slider", "number_input", "radio", "selectbox", "checkbox", "toggle",
           "multiselect", "button", "text_input", "segmented_control", "pills", "date_input"}
CHARTS = {"pyplot", "plotly_chart", "graphviz_chart", "altair_chart"}
NO_ENTER = {"expander", "popover", "form", "sidebar"}   # never pull widgets out of these


def _is_st_attr(node, names):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in names)


def _walk(node):
    """ast.walk that does not enter function/class bodies."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        for ch in ast.iter_child_nodes(n):
            if not isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                stack.append(ch)


def _enters_forbidden(stmt) -> bool:
    for n in _walk(stmt):
        if isinstance(n, ast.With):
            for it in n.items:
                c = it.context_expr
                f = c.func if isinstance(c, ast.Call) else c
                if isinstance(f, ast.Attribute) and f.attr in NO_ENTER:
                    return True
    return False


def _widget_calls(stmt):
    """Widget calls in stmt (skipping expander/form/popover bodies). Yields ast.Call."""
    def rec(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(n, ast.With):
            for it in n.items:
                c = it.context_expr
                f = c.func if isinstance(c, ast.Call) else c
                if isinstance(f, ast.Attribute) and f.attr in NO_ENTER:
                    return
        if _is_st_attr(n, WIDGETS):
            yield n
        for ch in ast.iter_child_nodes(n):
            yield from rec(ch)
    yield from rec(stmt)


def _receiver_name(call):
    v = call.func.value
    if isinstance(v, ast.Name):
        return v.id
    return None


def _chart_call(stmt):
    for n in _walk(stmt):
        if _is_st_attr(n, CHARTS) and _receiver_name(n) == "st":
            return n
    return None


def _columns_assign(stmt):
    """Names bound by ``a, b = st.columns(...)`` (or ``cols = st.columns(...)``), else None."""
    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.value, ast.Call)):
        return None
    f = stmt.value.func
    if not (isinstance(f, ast.Attribute) and f.attr == "columns" and isinstance(f.value, ast.Name) and f.value.id == "st"):
        return None
    t = stmt.targets[0]
    if isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts):
        return [e.id for e in t.elts]
    return None


def _bodies(node):
    for field in ("body", "orelse", "finalbody"):
        b = getattr(node, field, None)
        if isinstance(b, list) and b and isinstance(b[0], ast.stmt):
            yield b
    for h in getattr(node, "handlers", []) or []:
        yield h.body


class Plan:
    def __init__(self, stem):
        self.stem, self.k = stem, 0
        self.repl = []      # (line0, col, old, new)
        self.lines_sub = [] # (start0, end0, new_line_text)
        self.inserts = []   # (line0, text)
        self.log = []


def _has_widgets(stmt):
    return any(_receiver_name(c) is not None for c in _widget_calls(stmt))


def _process_body(body, plan, src_lines):
    i, n = 0, len(body)
    while i < n:
        st_ = body[i]
        has_w, chart = _has_widgets(st_), _chart_call(st_)
        if has_w and chart is not None and list(_bodies(st_)):
            for b in _bodies(st_):          # compound statement holding a whole demo: go inside
                _process_body(b, plan, src_lines)
            i += 1
            continue
        if not has_w:
            if not isinstance(st_, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for b in _bodies(st_):
                    _process_body(b, plan, src_lines)
            i += 1
            continue
        # segment start at i; find chart statement j
        j = i
        while j < n and _chart_call(body[j]) is None:
            j += 1
        if j >= n:
            plan.log.append(f"  line {st_.lineno}: controls with no chart after them in this block -> left as is")
            return
        seg = body[i:j + 1]
        if any(_enters_forbidden(s) and _has_widgets(s) for s in seg[:-1]) and False:
            pass
        plan.k += 1
        k = plan.k
        ctl, chart_v, notes = f"_ctl{k}", f"_chart{k}", f"_notes{k}"
        # receivers used for widgets in the segment
        recv = {_receiver_name(c) for s in seg for c in _widget_calls(s)}
        # column assignments before the segment (back to previous chart) whose names are widget receivers
        start = i
        back = i - 1
        while back >= 0 and _chart_call(body[back]) is None:
            names = _columns_assign(body[back])
            if names and set(names) & recv:
                start = back
            back -= 1
        for s in body[start:j]:
            names = _columns_assign(s)
            if names and set(names) & recv:
                indent = src_lines[s.lineno - 1][:s.col_offset]
                plan.lines_sub.append((s.lineno - 1, s.end_lineno - 1, f"{indent}{' = '.join(names)} = {ctl}"))
        for s in seg:
            for c in _widget_calls(s):
                if _receiver_name(c) == "st":
                    v = c.func.value
                    plan.repl.append((v.lineno - 1, v.col_offset, "st", ctl))
        cc = _chart_call(body[j])
        plan.repl.append((cc.func.value.lineno - 1, cc.func.value.col_offset, "st", chart_v))
        # caption right after the chart (same body list as the chart call), skipping plt.close(...)
        parent_list = _find_parent_list(body, cc)
        if parent_list is not None:
            lst, idx = parent_list
            m = idx + 1
            while m < len(lst) and isinstance(lst[m], ast.Expr) and isinstance(lst[m].value, ast.Call) \
                    and isinstance(lst[m].value.func, ast.Attribute) and lst[m].value.func.attr == "close":
                m += 1
            if m < len(lst) and isinstance(lst[m], ast.Expr) and _is_st_attr(lst[m].value, {"caption"}) \
                    and _receiver_name(lst[m].value) == "st":
                v = lst[m].value.func.value
                plan.repl.append((v.lineno - 1, v.col_offset, "st", notes))
        first = body[start]
        indent = src_lines[first.lineno - 1][:first.col_offset]
        plan.inserts.append((first.lineno - 1,
                             f'{indent}{chart_v}, {ctl}, {notes} = demo_block("{plan.stem}_{k}")'))
        plan.log.append(f"  block {k}: controls from line {first.lineno} -> chart at line {cc.lineno}")
        i = j + 1


def _find_parent_list(body, call):
    """(statement list, index) of the statement directly containing ``call``, searched from ``body``."""
    def rec(lst):
        for idx, s in enumerate(lst):
            if s.lineno <= call.lineno <= s.end_lineno:
                for b in _bodies(s):
                    r = rec(b)
                    if r:
                        return r
                return lst, idx
        return None
    return rec(body)


def transform(path: Path, dry: bool) -> list[str]:
    src = path.read_text(encoding="utf-8")
    if "demo_block(" in src:
        return [f"{path.name}: already uses demo_block, skipped"]
    tree = ast.parse(src)
    lines = src.splitlines()
    plan = Plan(path.stem)
    _process_body(tree.body, plan, lines)
    if plan.k == 0:
        return [f"{path.name}: no control+chart block found"] + plan.log
    for ln, col, old, new in sorted(plan.repl, reverse=True):
        assert lines[ln][col:col + len(old)] == old, (path.name, ln + 1, lines[ln])
        lines[ln] = lines[ln][:col] + new + lines[ln][col + len(old):]
    for a, b, text in sorted(plan.lines_sub, reverse=True):
        lines[a:b + 1] = [text]
    for ln, text in sorted(plan.inserts, reverse=True):
        lines.insert(ln, text)
    # import after the last top-level "from dslearn" import
    imp = max(idx for idx, l in enumerate(lines) if l.startswith("from dslearn"))
    lines.insert(imp + 1, "from dslearn.ui import demo_block  # noqa: E402")
    out = "\n".join(lines) + ("\n" if src.endswith("\n") else "")
    ast.parse(out)
    if not dry:
        path.write_text(out, encoding="utf-8")
    return [f"{path.name}: {plan.k} block(s){' (dry run)' if dry else ''}"] + plan.log


def main(argv):
    dry = "--dry-run" in argv
    names = [a for a in argv if not a.startswith("--")]
    files = [PAGES / n for n in names] if names else sorted(PAGES.glob("[0-9][0-9]_*.py"))
    for f in files:
        assert f.exists(), f
        print("\n".join(transform(f, dry)))


if __name__ == "__main__":
    main(sys.argv[1:])
