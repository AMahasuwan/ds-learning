"""Trace-back renderer: module -> data-science role -> electronics application.
Every electronics use case is reached THROUGH its data-science role, so the
learner sees why the module matters to data science first, and only then how
that role is applied to semiconductor test data (WS/FT, STDF, yield, SPC).
Page usage::
    from dslearn.trace import render_trace
    render_trace("Module 03 - Gradient descent", [
        {
            "concept": "Gradient $\\nabla L$",
            "formula": r"\\theta \\leftarrow \\theta - \\eta\\,\\nabla L(\\theta)",
            "ds_role": "Model fitting (optimisation)",
            "ds_detail": "Sits in the **model fitting** step ...",
            "elec": "Fit an ADC transfer curve",
            "elec_detail": "Data: one row per code ... Pitfall: ...",
        },
    ])
Home page usage::
    from dslearn.trace import render_trace_overview
    render_trace_overview(
        [{"module": "03 Gradients", "ds_roles": ["Optimisation"]},
         {"module": "05 Logistic", "ds_roles": ["Optimisation", "Classification"]}],
        links=[("Optimisation", "Every fitted model")],
    )
The DOT source is passed to ``st.graphviz_chart`` as a string, so the python
``graphviz`` package is not required.
"""
from __future__ import annotations
import re
import textwrap
import streamlit as st
__all__ = ["COLUMN_COLORS", "dot_label", "build_trace_dot", "build_overview_dot",
           "render_trace", "render_trace_overview"]
# (fill, border) per column: module/concept, data science, electronics.
COLUMN_COLORS: dict[str, tuple[str, str]] = {
    "module": ("#DCEBF7", "#0072B2"),
    "concept": ("#EAF3FB", "#0072B2"),
    "ds": ("#FBE3D3", "#D55E00"),
    "elec": ("#D5F0E6", "#009E73"),
}
_LATEX_WORDS = {
    r"\nabla": "grad ", r"\theta": "theta", r"\eta": "eta", r"\sigma": "sigma",
    r"\mu": "mu", r"\beta": "beta", r"\alpha": "alpha", r"\lambda": "lambda",
    r"\hat": "", r"\bar": "", r"\sum": "sum ", r"\cdot": "*", r"\times": "x",
    r"\leftarrow": "<-", r"\rightarrow": "->", r"\le": "<=", r"\ge": ">=",
}
def dot_label(text: str, width: int = 24) -> str:
    """Return ``text`` as a safe DOT double-quoted label body.
    Strips ``$`` signs and simple LaTeX commands, escapes backslashes and
    quotes, and wraps long text onto lines joined by the DOT ``\\n`` escape.
    """
    s = str(text or "").replace("$", "")
    for cmd in sorted(_LATEX_WORDS, key=len, reverse=True):
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", _LATEX_WORDS[cmd], s)
    s = re.sub(r"\\[A-Za-z]+", "", s)  # drop any other LaTeX command
    s = s.replace("\\", "").replace("{", "").replace("}", "")
    s = s.replace("\r", " ").replace("\t", " ")
    lines: list[str] = []
    for part in s.split("\n"):
        part = " ".join(part.split())
        lines.extend(textwrap.wrap(part, width) or [""])
    lines = [ln.replace('"', '\\"') for ln in lines if ln.strip()] or [" "]
    return "\\n".join(lines)
def _node(nid: str, label: str, kind: str, bold: bool = False) -> str:
    fill, border = COLUMN_COLORS[kind]
    pen = "2.2" if bold else "1.3"
    return (f'  {nid} [label="{dot_label(label)}", fillcolor="{fill}", '
            f'color="{border}", penwidth={pen}];')
def _header(rankdir: str = "LR") -> list[str]:
    return [
        "digraph trace {",
        f"  rankdir={rankdir}; nodesep=0.25; ranksep=0.6; bgcolor=transparent;",
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];',
        '  edge [color="#777777", arrowsize=0.7];',
    ]
def _legend(items: list[tuple[str, str]]) -> list[str]:
    out = ["  subgraph cluster_legend {",
           '    label="Legend"; fontname="Helvetica"; fontsize=10; color="#BBBBBB"; style=rounded;']
    prev = None
    for i, (kind, text) in enumerate(items):
        fill, border = COLUMN_COLORS[kind]
        nid = f"legend{i}"
        out.append(f'    {nid} [label="{dot_label(text, 30)}", fillcolor="{fill}", '
                   f'color="{border}", fontsize=9];')
        if prev:
            out.append(f"    {prev} -> {nid} [style=invis];")
        prev = nid
    out.append("  }")
    return out
def build_trace_dot(module_label: str, chains: list[dict]) -> str:
    """DOT source: module -> concepts -> DS roles -> electronics (3 columns)."""
    lines = _header()
    lines.append(_node("mod", module_label, "module", bold=True))
    ds_ids: dict[str, str] = {}
    el_ids: dict[str, str] = {}
    col_c, col_d, col_e = [], [], []
    edges: list[str] = []
    for i, ch in enumerate(chains, start=1):
        cid = f"c{i}"
        lines.append(_node(cid, f"{i}. {ch.get('concept', '')}", "concept"))
        col_c.append(cid)
        ds_key = str(ch.get("ds_role", "")).strip()
        if ds_key not in ds_ids:  # same DS role in two chains -> one merged node
            ds_ids[ds_key] = f"d{len(ds_ids) + 1}"
            lines.append(_node(ds_ids[ds_key], ds_key, "ds"))
            col_d.append(ds_ids[ds_key])
        el_key = str(ch.get("elec", "")).strip()
        if el_key not in el_ids:
            el_ids[el_key] = f"e{len(el_ids) + 1}"
            lines.append(_node(el_ids[el_key], el_key, "elec"))
            col_e.append(el_ids[el_key])
        edges += [f"  mod -> {cid};", f"  {cid} -> {ds_ids[ds_key]};",
                  f'  {ds_ids[ds_key]} -> {el_ids[el_key]} [color="#009E73"];']
    for col in (col_c, col_d, col_e):
        if col:
            lines.append("  { rank=same; " + "; ".join(col) + "; }")
    lines += list(dict.fromkeys(edges))
    lines += _legend([("module", "Module / concept (what you learn)"),
                      ("ds", "Data-science role (why DS needs it)"),
                      ("elec", "Electronics application (test data)")])
    lines.append("}")
    return "\n".join(lines)
def build_overview_dot(rows: list[dict], links: list[tuple[str, str]] | None = None) -> str:
    """DOT source for many modules -> merged DS-role nodes (+ role -> role links)."""
    lines = _header()
    role_ids: dict[str, str] = {}
    edges: list[str] = []
    mods: list[str] = []
    def rid(name: str) -> str:
        key = str(name).strip()
        if key not in role_ids:
            role_ids[key] = f"r{len(role_ids) + 1}"
            lines.append(_node(role_ids[key], key, "ds"))
        return role_ids[key]
    for i, row in enumerate(rows, start=1):
        mid = f"m{i}"
        lines.append(_node(mid, row.get("module", f"Module {i}"), "module", bold=True))
        mods.append(mid)
        for role in row.get("ds_roles", []):
            edges.append(f"  {mid} -> {rid(role)};")
        for el in row.get("elec", []) or []:
            eid = f"x{i}_{abs(hash(el)) % 10**6}"
            lines.append(_node(eid, el, "elec"))
            src = rid(row["ds_roles"][0]) if row.get("ds_roles") else mid
            edges.append(f'  {src} -> {eid} [color="#009E73"];')
    for a, b in links or []:
        edges.append(f'  {rid(a)} -> {rid(b)} [color="#D55E00", penwidth=1.8];')
    if mods:
        lines.append("  { rank=same; " + "; ".join(mods) + "; }")
    lines += list(dict.fromkeys(edges))
    lines += _legend([("module", "Course module"),
                      ("ds", "Data-science role (shared roles are merged)"),
                      ("elec", "Electronics application")])
    lines.append("}")
    return "\n".join(lines)
def render_trace(module_label: str, chains: list[dict], *, show_graph: bool = True) -> None:
    """Render the trace graph and one bordered 3-column card per chain."""
    from dslearn.ui import apply_theme
    apply_theme()
    if not chains:
        return
    st.markdown("**Trace back: module → data science → electronics.** "
                "Each electronics use is reached through its data-science role.")
    if show_graph:
        st.graphviz_chart(build_trace_dot(module_label, chains), width="stretch")
    for i, ch in enumerate(chains, start=1):
        with st.container(border=True):
            st.markdown(f"**Chain {i}: {ch.get('concept', '')} → "
                        f"{ch.get('ds_role', '')} → {ch.get('elec', '')}**")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(":blue-badge[Concept] **this module**")
                st.markdown(ch.get("concept", ""))
                if ch.get("formula"):
                    st.latex(ch["formula"])
                st.caption("→ why data science needs it")
            with c2:
                st.markdown(f":orange-badge[Data-science role] **{ch.get('ds_role', '')}**")
                st.markdown(ch.get("ds_detail", ""))
                st.caption("→ how it is applied to test data")
            with c3:
                st.markdown(f":green-badge[Electronics] **{ch.get('elec', '')}**")
                st.markdown(ch.get("elec_detail", ""))
def render_trace_overview(rows: list[dict], links: list[tuple[str, str]] | None = None,
                          title: str | None = "How the modules feed data science") -> None:
    """Home-page overview. rows = [{"module": str, "ds_roles": [str], "elec": [str] (optional)}].
    links = optional (role_a, role_b) pairs, e.g. ("Optimisation", "Every fitted model").
    """
    from dslearn.ui import apply_theme
    apply_theme()
    if title:
        st.markdown(f"**{title}**")
    st.graphviz_chart(build_overview_dot(rows, links), width="stretch")
