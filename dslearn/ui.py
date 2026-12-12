"""Shared UI layer for the Streamlit course app (theme CSS, page header, cards, navigation).
Design tokens and rules: design-system/ds-learning/MASTER.md. Every page gets the global CSS
automatically, because ``render_trace``, ``live_equation``, ``param_legend`` and ``use_style``
all call :func:`apply_theme`. New pages should still call it through :func:`page_header`::
    from dslearn.ui import page_header, module_nav, key_formula, step_card
    page_header("m07_linear_regression", "m07 Linear regression explorer")
    ...
    module_nav("m07_linear_regression")   # last line of the page
"""
from __future__ import annotations
import html
from contextlib import contextmanager
from pathlib import Path
import streamlit as st
from dslearn.course_map import BLOCKS, MODULES
__all__ = ["TOKENS", "apply_theme", "page_header", "demo_block", "step_card", "key_formula", "callout",
           "module_nav", "built_pages", "page_for_module", "module_info", "module_dir", "module_notebooks",
           "module_status", "assignment_panel"]
REPO_ROOT = Path(__file__).resolve().parents[1]
PAGES_DIR = REPO_ROOT / "app" / "pages"
MODULES_DIR = REPO_ROOT / "modules"
NOTEBOOKS = ("lesson", "assignment", "solution")
# One source of truth for colours (also mirrored in .streamlit/config.toml).
TOKENS: dict[str, str] = {
    "bg": "#FFFFFF",            # page background
    "surface": "#F8FAFC",       # cards, expanders
    "surface_alt": "#F1F5F9",   # sidebar, code, secondary background
    "text": "#1E293B",          # body text (slate 800)
    "text_muted": "#475569",    # captions, metadata (slate 600)
    "border": "#CBD5E1",        # hairline borders (slate 300)
    "primary": "#0067A3",       # links, sliders, focus ring, primary buttons
    "primary_soft": "#E6F0F7",  # chip / formula background
    "on_primary": "#FFFFFF",
    "success": "#166534",       # "built" status text
    "success_soft": "#DCFCE7",
    "planned": "#475569",       # "planned" status text
    "planned_soft": "#EEF2F6",
}
_CSS = """
<style>
:root {
  --dsl-bg: %(bg)s; --dsl-surface: %(surface)s; --dsl-surface-alt: %(surface_alt)s;
  --dsl-text: %(text)s; --dsl-muted: %(text_muted)s; --dsl-border: %(border)s;
  --dsl-primary: %(primary)s; --dsl-primary-soft: %(primary_soft)s; --dsl-on-primary: %(on_primary)s;
  --dsl-success: %(success)s; --dsl-success-soft: %(success_soft)s;
  --dsl-planned: %(planned)s; --dsl-planned-soft: %(planned_soft)s;
  --dsl-radius: 12px; --dsl-space-1: 4px; --dsl-space-2: 8px; --dsl-space-3: 12px;
  --dsl-space-4: 16px; --dsl-space-6: 24px; --dsl-space-8: 32px;
}
[data-testid="stMainBlockContainer"] { max-width: 1240px; padding-top: 2.5rem; padding-bottom: 4rem; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { line-height: 1.6; max-width: 78ch; }
[data-testid="stCaptionContainer"] p { color: var(--dsl-muted); max-width: 90ch; }
h1 { font-size: 2.4rem !important; font-weight: 700 !important; letter-spacing: -0.015em; line-height: 1.2 !important; }
h2 { font-size: 1.6rem !important; font-weight: 650 !important; letter-spacing: -0.01em; margin-top: 1.5rem !important; }
h3 { font-size: 1.25rem !important; font-weight: 600 !important; }
[data-testid="stExpander"] details { border: 1px solid var(--dsl-border); border-radius: var(--dsl-radius);
  background: var(--dsl-surface); }
[data-testid="stExpander"] summary { font-weight: 600; padding-top: var(--dsl-space-3); padding-bottom: var(--dsl-space-3); }
[data-testid="stExpander"] summary:hover { color: var(--dsl-primary); }
[data-testid="stAlert"] { border-radius: var(--dsl-radius); }
[data-testid="stMetric"] { background: var(--dsl-surface); border: 1px solid var(--dsl-border);
  border-radius: var(--dsl-radius); padding: var(--dsl-space-3) var(--dsl-space-4); }
[data-testid="stMetricLabel"] p { color: var(--dsl-muted); }
[data-testid="stSlider"] label p, [data-testid="stWidgetLabel"] p { font-weight: 500; }
a, button, [role="button"], summary, [data-baseweb="slider"] [role="slider"] { cursor: pointer; }
a:focus-visible, button:focus-visible, summary:focus-visible, input:focus-visible, textarea:focus-visible,
[role="slider"]:focus-visible, [role="button"]:focus-visible, [tabindex]:focus-visible {
  outline: 3px solid var(--dsl-primary) !important; outline-offset: 2px !important; border-radius: 6px; }
.dsl-eyebrow { color: var(--dsl-muted); font-size: 0.875rem; font-weight: 600; letter-spacing: 0.04em;
  text-transform: uppercase; margin: 0 0 var(--dsl-space-1) 0; }
.dsl-meta { display: flex; flex-wrap: wrap; gap: var(--dsl-space-2); margin: var(--dsl-space-2) 0 var(--dsl-space-4) 0; }
.dsl-chip { display: inline-block; font-size: 0.85rem; line-height: 1.4; padding: 2px 10px; border-radius: 999px;
  background: var(--dsl-primary-soft); color: var(--dsl-text); border: 1px solid var(--dsl-border); }
.dsl-chip b { font-weight: 600; }
.dsl-status-built { background: var(--dsl-success-soft); color: var(--dsl-success); }
.dsl-status-planned { background: var(--dsl-planned-soft); color: var(--dsl-planned); }
.dsl-step { color: var(--dsl-primary); font-weight: 700; font-size: 0.8rem; letter-spacing: 0.06em;
  text-transform: uppercase; margin-bottom: 0; }
.dsl-hero { background: var(--dsl-surface); border: 1px solid var(--dsl-border); border-radius: 16px;
  padding: var(--dsl-space-8) var(--dsl-space-8) var(--dsl-space-6) var(--dsl-space-8); margin-bottom: var(--dsl-space-6); }
.dsl-hero h1 { margin: 0 0 var(--dsl-space-3) 0; padding: 0 !important; font-size: 2.75rem !important; }
.dsl-hero p { font-size: 1.125rem; color: var(--dsl-text); max-width: 68ch; margin: 0; line-height: 1.6; }
.dsl-progress { height: 8px; border-radius: 999px; background: var(--dsl-planned-soft); overflow: hidden;
  border: 1px solid var(--dsl-border); margin: var(--dsl-space-2) 0; }
.dsl-progress > span { display: block; height: 100%%; background: var(--dsl-primary); }
.dsl-nav-label { color: var(--dsl-muted); font-size: 0.85rem; margin: 0; }
[class*="st-key-dsl_chart_"] img { display: block; margin: 0 auto; }
@media (max-width: 640px) {
  [class*="st-key-dsl_chart_"] img { max-height: 360px; width: auto !important; max-width: 100%%; object-fit: contain; }
  [class*="st-key-dsl_ctl_"] { gap: var(--dsl-space-2); }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important; scroll-behavior: auto !important; }
}
</style>
""" % TOKENS
_LAST_RUN: dict[str, object] = {}
def apply_theme() -> None:
    """Inject the global course CSS once per script run (no-op outside a Streamlit run)."""
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
        ctx = get_script_run_ctx(suppress_warning=True)
    except Exception:  # pragma: no cover - very old/new Streamlit internals
        ctx = None
    if ctx is None:
        return
    marker = getattr(ctx, "parallel_coordinator", None) or getattr(ctx, "cursors", None)
    if marker is not None and _LAST_RUN.get(ctx.session_id) is marker:
        return
    if marker is not None:
        _LAST_RUN[ctx.session_id] = marker
    st.html(_CSS)
def module_info(module_id: str) -> tuple[int, str, int, str, str] | None:
    """(index in MODULES, title, block, week, block title) for a module id, or None."""
    for i, (mid, block, title, week) in enumerate(MODULES):
        if mid == module_id:
            return i, title, block, week, BLOCKS[block]["title"]
    return None
def built_pages() -> dict[str, Path]:
    """module_id -> page file, for every module whose page exists in app/pages (matched by number)."""
    by_num = {p.name[:2]: p for p in sorted(PAGES_DIR.glob("[0-9][0-9]_*.py"))}
    out = {}
    for mid, *_ in MODULES:
        p = by_num.get(mid[1:3])
        if p is not None:
            out[mid] = p
    return out
def page_for_module(module_id: str) -> Path | None:
    return built_pages().get(module_id)
def module_dir(module_id: str) -> Path | None:
    """Folder of a module under modules/ (``modules/<id>`` or ``modules/<block>/<id>``), or None."""
    for cand in [MODULES_DIR / module_id, *sorted(MODULES_DIR.glob(f"*/{module_id}"))]:
        if cand.is_dir():
            return cand
    return None
def module_notebooks(module_id: str) -> dict[str, str]:
    """kind (lesson / assignment / solution) -> repo-relative POSIX path, for the notebooks that exist."""
    folder = module_dir(module_id)
    if folder is None:
        return {}
    out = {}
    for kind in NOTEBOOKS:
        nb = folder / f"{kind}.ipynb"
        if nb.is_file():
            out[kind] = nb.relative_to(REPO_ROOT).as_posix()
    return out
def module_status(module_id: str, progress: dict | None = None) -> tuple[str, int, int, list[str]]:
    """(status, checks passed, checks run, failing check names) from the grader's progress file.
    status is "Not started" (no check run), "In progress" (some check FAIL) or "Done" (all run checks PASS).
    ``progress`` is the ``modules`` dict of :func:`dslearn.grader.load_progress`; read from disk if None.
    """
    if progress is None:
        from dslearn.grader import load_progress
        progress = load_progress().get("modules", {})
    results = progress.get(module_id) or {}
    failing = [name for name, r in results.items() if not r.get("passed")]
    n_total = len(results)
    n_pass = n_total - len(failing)
    if not results:
        return "Not started", 0, 0, []
    return ("Done" if not failing else "In progress"), n_pass, n_total, failing
def assignment_panel(module_id: str) -> None:
    """Bordered "Assignment & status" card: notebook paths, status chip, checks passed bar, failing checks."""
    apply_theme()
    status, n_pass, n_total, failing = module_status(module_id)
    nbs = module_notebooks(module_id)
    cls = {"Done": "dsl-status-built", "Not started": "dsl-status-planned"}.get(status, "")
    with st.container(border=True, key=f"dsl_assign_{module_id}"):
        st.markdown('<p class="dsl-step">Assignment &amp; status</p>', unsafe_allow_html=True)
        chips = [_chip("Status", status, cls)]
        chips.append(_chip("Checks passed", f"{n_pass}/{n_total}" if n_total else "-"))
        st.markdown(f'<div class="dsl-meta">{"".join(chips)}</div>', unsafe_allow_html=True)
        if n_total:
            pct = int(100 * n_pass / n_total)
            st.markdown(f'<div class="dsl-progress" role="img" aria-label="{n_pass} of {n_total} checks passed">'
                        f'<span style="width:{pct}%"></span></div>', unsafe_allow_html=True)
        else:
            st.caption("No checks run yet. Run the check cells in the assignment notebook to record progress.")
        if nbs:
            st.markdown("\n".join(f"- {kind.capitalize()}: `{path}`" for kind, path in nbs.items()))
        else:
            st.caption("No notebooks found for this module under modules/.")
        if failing:
            st.markdown("**Checks still failing:** " + ", ".join(f"`{name}`" for name in failing))
            st.caption("Re-run the failing check cells and read their hints.")
        st.caption("Open the solution only after you have tried.")
def _chip(label: str, value: str, cls: str = "") -> str:
    return (f'<span class="dsl-chip {cls}"><b>{html.escape(label)}</b> {html.escape(value)}</span>'
            if label else f'<span class="dsl-chip {cls}">{html.escape(value)}</span>')
def page_header(module_id: str, title: str | None = None, block: str | None = None,
                est_time: str | None = None, prerequisites: str | list[str] | None = None,
                summary: str | None = None) -> None:
    """Theme + eyebrow (block, module n of N) + page title + metadata chips + Assignment & status card.
    The card is drawn only for real course modules (ids in dslearn.course_map).
    Defaults come from dslearn.course_map; pass values to override. ``title`` is rendered
    with st.title so the page keeps one h1. ``prerequisites`` defaults to the previous module.
    """
    apply_theme()
    info = module_info(module_id)
    if info is not None:
        idx, ctitle, bnum, week, btitle = info
        eyebrow = f"Block {bnum}: {block or btitle}  |  Module {idx} of {len(MODULES) - 1}"
        if prerequisites is None and idx > 0:
            prerequisites = MODULES[idx - 1][0]
        week_txt = f"Week {week}"
    else:
        ctitle, eyebrow, week_txt = module_id, block or "", ""
    st.markdown(f'<p class="dsl-eyebrow">{html.escape(eyebrow)}</p>', unsafe_allow_html=True)
    st.title(title or ctitle)
    chips = []
    if week_txt:
        chips.append(_chip("Schedule", week_txt))
    if est_time:
        chips.append(_chip("Time", est_time))
    if prerequisites:
        pre = prerequisites if isinstance(prerequisites, str) else ", ".join(prerequisites)
        chips.append(_chip("Before this", pre))
    chips.append(_chip("Order", "lesson > this page > assignment > solution"))
    st.markdown(f'<div class="dsl-meta">{"".join(chips)}</div>', unsafe_allow_html=True)
    if info is not None:
        assignment_panel(module_id)
    if summary:
        st.markdown(summary)
def demo_block(key: str, ratio: tuple[float, float] = (2.0, 1.0)):
    """Chart + its controls kept together on one screen. Returns ``(chart, controls, notes)``.
    Desktop: ``chart`` (wide, left) sits beside ``controls`` (narrow, right), both top-aligned.
    Phone (columns stack below 640 px): chart first, its sliders directly underneath, and the
    chart image is capped at 360 px high so chart and the first sliders fit on one screen.
    ``notes`` is a full-width slot under the block for the chart's caption (never between).
    Widgets keep their own keys; ``key`` only names the containers (must be unique per page)::
        chart, ctl, notes = demo_block("m07_fit")
        noise = ctl.slider(...)
        ...compute...
        chart.pyplot(fig); notes.caption("How to read this chart ...")
    """
    apply_theme()
    outer = st.container(key=f"dsl_demo_{key}")
    left, right = outer.columns(list(ratio), gap="medium", vertical_alignment="top")
    chart = left.container(key=f"dsl_chart_{key}")
    controls = right.container(key=f"dsl_ctl_{key}")
    notes = outer.container()
    return chart, controls, notes
@contextmanager
def step_card(title: str, step: int | str | None = None):
    """Bordered card for one experiment / section step. Use as ``with step_card("Move sigma", 1): ...``."""
    apply_theme()
    with st.container(border=True):
        if step is not None:
            st.markdown(f'<p class="dsl-step">Step {html.escape(str(step))}</p>', unsafe_allow_html=True)
        st.markdown(f"**{title}**")
        yield
def key_formula(latex: str, caption: str | None = None, title: str = "Key formula") -> None:
    """Highlighted card with one formula and an optional plain-words reading of it."""
    apply_theme()
    with st.container(border=True):
        st.markdown(f'<p class="dsl-step">{html.escape(title)}</p>', unsafe_allow_html=True)
        st.latex(latex)
        if caption:
            st.caption(caption)
def callout(kind: str, text: str) -> None:
    """Status message with text that carries the meaning (never colour alone). kind: info|success|warning|error."""
    apply_theme()
    fn = {"info": st.info, "success": st.success, "warning": st.warning, "error": st.error}.get(kind, st.info)
    fn(text)
def _link(path: Path, label: str, key_side: str) -> None:
    """st.page_link when the page is registered (full app), else a plain same-tab link."""
    try:
        st.page_link(f"pages/{path.name}", label=label, use_container_width=True)
        return
    except Exception:
        pass
    slug = path.stem.split("_", 1)[1] if "_" in path.stem else path.stem
    st.markdown(f'<a href="./{html.escape(slug)}" target="_self">{html.escape(label)}</a>',
                unsafe_allow_html=True)
    del key_side
def module_link(module_id: str, label: str | None = None) -> bool:
    """Link to a module's app page; returns False (and draws nothing) if the page is not built yet."""
    path = page_for_module(module_id)
    if path is None:
        return False
    info = module_info(module_id)
    _link(path, label or f"{module_id.split('_')[0]} {info[1] if info else module_id}", "link")
    return True
def module_nav(module_id: str) -> None:
    """Previous / next module links and the course position (end of a page)."""
    apply_theme()
    pages = built_pages()
    order = [mid for mid, *_ in MODULES if mid in pages]
    if module_id not in order:
        return
    i = order.index(module_id)
    info = module_info(module_id)
    st.divider()
    pos = f"Module {info[0]} of {len(MODULES) - 1}" if info else ""
    left, mid_col, right = st.columns([2, 1, 2])
    with left:
        if i > 0:
            prev = order[i - 1]
            st.markdown('<p class="dsl-nav-label">Previous module</p>', unsafe_allow_html=True)
            _link(pages[prev], f"{prev.split('_')[0]} {module_info(prev)[1]}", "prev")
    with mid_col:
        st.markdown(f'<p class="dsl-nav-label" style="text-align:center">{html.escape(pos)}</p>',
                    unsafe_allow_html=True)
    with right:
        if i + 1 < len(order):
            nxt = order[i + 1]
            st.markdown('<p class="dsl-nav-label" style="text-align:right">Next module</p>',
                        unsafe_allow_html=True)
            _link(pages[nxt], f"{nxt.split('_')[0]} {module_info(nxt)[1]}", "next")
