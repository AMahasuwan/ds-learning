"""Live, colour-linked equations for the Streamlit course pages.
The same hex colour is used for a symbol in the KaTeX formula and for its
element (line, marker, band) on the matplotlib chart, so the learner can see
which part of the picture each parameter controls.
Typical page usage::
    from dslearn.live_eq import PARAM_COLORS, sym, val, live_equation, param_legend
    b0, b1 = 2.0, -0.3
    live_equation(
        symbolic=rf"\\hat y = {sym('b0', 'b_0', 0)} + {sym('b1', 'b_1', 1)}\\,x",
        substituted=rf"\\hat y = {val(b0, '.2f', 0)} + {val(b1, '.2f', 1)}\\,x",
        title="Straight-line model",
    )
    ax.plot(x, b0 + b1 * x, color=PARAM_COLORS[1])
"""
from __future__ import annotations
import math
import streamlit as st
__all__ = ["PARAM_COLORS", "color", "sym", "val", "live_equation", "param_legend"]
# Okabe-Ito colour-blind-friendly palette (yellow replaced by a darker gold so
# it stays readable on a white background). Index with color_idx.
PARAM_COLORS: list[str] = [
    "#0072B2",  # 0 blue
    "#D55E00",  # 1 vermillion
    "#009E73",  # 2 bluish green
    "#CC79A7",  # 3 reddish purple
    "#E69F00",  # 4 orange
    "#56B4E9",  # 5 sky blue
    "#B8860B",  # 6 dark gold
    "#555555",  # 7 grey
]
def color(color_idx: int) -> str:
    """Return the hex colour for ``color_idx`` (wraps around the palette).
    Example: ``ax.plot(x, y, color=color(1))``
    """
    return PARAM_COLORS[int(color_idx) % len(PARAM_COLORS)]
def _paint(latex: str, color_idx: int | None) -> str:
    if color_idx is None:
        return latex
    return rf"{{\color{{{color(color_idx)}}}{{{latex}}}}}"
def sym(name: str, latex: str, color_idx: int | None = None) -> str:
    """Coloured LaTeX snippet for a symbol.
    ``name`` is a plain identifier kept for readability of page code (unused in
    the output). Example: ``sym("b1", "b_1", 1)`` -> ``{\\color{#D55E00}{b_1}}``
    """
    del name
    return _paint(latex, color_idx)
def val(x: float, fmt: str = ".3g", color_idx: int | None = None) -> str:
    """Coloured LaTeX snippet for a number; negatives get parentheses.
    Example: ``val(-0.3, ".1f", 1)`` -> ``{\\color{#D55E00}{(-0.3)}}``
    so that ``b_0 + b_1 x`` becomes ``2 + (-0.3) x`` (never ``2 + -0.3 x``).
    Scientific notation like ``1.2e-05`` is rendered as ``1.2\\times10^{-5}``.
    """
    xf = float(x)
    if math.isnan(xf):
        s = r"\mathrm{NaN}"
    elif math.isinf(xf):
        s = r"\infty" if xf > 0 else r"-\infty"
    else:
        s = format(xf, fmt)
        if "e" in s:
            mant, exp = s.split("e")
            s = rf"{mant}\times10^{{{int(exp)}}}"
    if s.startswith("-"):
        s = f"({s})"
    return _paint(s, color_idx)
def live_equation(
    symbolic: str,
    substituted: str,
    result: str | None = None,
    title: str | None = None,
) -> None:
    """Bordered box: general formula, same formula with current numbers, result.
    Build both rows with :func:`sym` / :func:`val` using the same colour index
    per parameter. Example::
        live_equation(
            rf"R(T) = {sym('R0','R_0',0)} + {sym('a','\\alpha',1)}\\,(T-25)",
            rf"R({val(T,'.0f',2)}) = {val(R0,'.0f',0)} + {val(a,'.2f',1)}\\,({val(T,'.0f',2)}-25)",
            result=rf"R = {R:.1f}\\ \\Omega",
            title="Resistance vs temperature",
        )
    """
    from dslearn.ui import apply_theme
    apply_theme()
    with st.container(border=True):
        if title:
            st.caption(title)
        st.latex(symbolic)
        st.latex(substituted)
        if result is not None:
            st.latex(result)
def param_legend(items: list[tuple[str, str, str, int]]) -> None:
    """Compact table: coloured symbol | meaning | current value.
    ``items`` = list of ``(latex_symbol, plain_words, value_str, color_idx)``;
    ``value_str`` may itself contain LaTeX (it is shown inside ``$...$``).
    Example::
        param_legend([("b_0", "intercept (value at x = 0)", "2.00", 0),
                      ("b_1", "slope (change in y per unit x)", "-0.30", 1)])
    """
    from dslearn.ui import apply_theme
    apply_theme()
    if not items:
        return
    lines = ["| symbol | meaning | current value |", "|:---:|:---|:---:|"]
    for latex_symbol, words, value_str, idx in items:
        words = str(words).replace("|", r"\|")
        lines.append(
            f"| ${_paint(latex_symbol, idx)}$ | {words} | ${_paint(str(value_str), idx)}$ |"
        )
    st.markdown("\n".join(lines))
