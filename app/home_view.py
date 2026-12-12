"""Home page content: hero, continue card, learning path, blocks, module finder, trace map.
Run through app/Home.py (the router that groups the sidebar by block); it also runs on its own.
"""
import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dslearn.course_map import BLOCKS, MODULES  # noqa: E402
from dslearn.grader import load_progress  # noqa: E402
from dslearn.trace import render_trace_overview  # noqa: E402
from dslearn.ui import apply_theme, built_pages, module_link, module_status  # noqa: E402

apply_theme()
N_WEEKS = max(int(BLOCKS[b]["weeks"].split("-")[-1]) for b in BLOCKS)
progress = load_progress().get("modules", {})
built = built_pages()


def module_state(mid: str) -> tuple[str, int, int]:
    """(status word, checks passed, checks run) for one module, from the shared dslearn.ui.module_status."""
    status, n_pass, n_run, _ = module_status(mid, progress)
    return ("Planned" if mid not in built else status), n_pass, n_run


done = sum(1 for mid, *_ in MODULES if module_status(mid, progress)[0] == "Done")
checks_pass = sum(module_state(mid)[1] for mid, *_ in MODULES)
checks_run = sum(module_state(mid)[2] for mid, *_ in MODULES)
next_mid = next((mid for mid, *_ in MODULES if mid in built and module_state(mid)[0] != "Done"), None)

st.markdown(
    f'<div class="dsl-hero"><p class="dsl-eyebrow">Self-study course | {N_WEEKS} weeks | {len(BLOCKS)} blocks</p>'
    "<h1>ds_learning: data science, ML and DL from the basics</h1>"
    "<p>Machine learning from the maths up, taught with electronics and test data: resistors, offsets, "
    "leakage, yield. Each module is a lesson notebook, an interactive app page, an assignment with "
    "auto-checks and a solution.</p></div>",
    unsafe_allow_html=True)

lead, side = st.columns([3, 2], gap="large")
with lead:
    with st.container(border=True):
        if next_mid is None:
            st.markdown('<p class="dsl-step">All built modules passed</p>', unsafe_allow_html=True)
            st.markdown("Every built module has all its checks passed. Well done.")
        else:
            label = "Start here" if done == 0 and not checks_run else "Continue here"
            nidx = [m for m, *_ in MODULES].index(next_mid)
            ntitle = MODULES[nidx][2]
            st.markdown(f'<p class="dsl-step">{label}</p>', unsafe_allow_html=True)
            st.subheader(f"{next_mid.split('_')[0]} {ntitle}", anchor=False)
            state, npass, nrun = module_state(next_mid)
            st.markdown(f"Status: **{state}**" + (f", {npass}/{nrun} checks passed." if nrun else "."))
            st.markdown("1. Read and run `lesson.ipynb`.  2. Do the experiments on the app page.  "
                        "3. Solve `assignment.ipynb` until every check is PASS.")
            module_link(next_mid, f"Open the {next_mid.split('_')[0]} app page")
        st.caption("Progress comes from the auto-checks in the assignment notebooks (progress/progress.json).")
with side:
    m1, m2 = st.columns(2)
    m1.metric("Pages built", f"{len(built)} / {len(MODULES)}")
    m2.metric("Modules passed", f"{done} / {len(MODULES)}",
              help="A module counts as done when every check you have run in its assignment notebook is PASS.")
    m3, m4 = st.columns(2)
    m3.metric("Checks passed", f"{checks_pass} / {checks_run}" if checks_run else "-")
    m4.metric("Pace", "2 / week", help="Plan about two modules per week.")

st.header("How each module works", anchor=False)
path_cols = st.columns(4)
for col, (n, name, where, what) in zip(path_cols, [
    (1, "Lesson", "lesson.ipynb", "Read top to bottom and run every cell: idea, formula, one worked example."),
    (2, "App page", "sidebar, same number", "Play with the sliders. Do the experiments of the page tour in order."),
    (3, "Assignment", "assignment.ipynb", "Write code in the `# YOUR CODE HERE` cells, then run the check cell below."),
    (4, "Solution", "solution.ipynb", "Open it only after you have tried. Compare the approach, not just the number."),
]):
    with col, st.container(border=True, height="stretch"):
        st.markdown(f'<p class="dsl-step">Step {n}</p>', unsafe_allow_html=True)
        st.markdown(f"**{name}**")
        st.caption(where)
        st.markdown(what)

with st.expander("Full guide: study order and how the grader works", expanded=False):
    st.markdown(
        """
This course teaches machine learning from the maths up, using electronics and test data
(resistors, offsets, leakage, yield) as the running examples. Each module has **four parts**.
Use them in this order:

1. **Lesson notebook** `modules/<block>/<module>/lesson.ipynb`: read it top to bottom and run
   every cell. It explains the idea, shows the formula and works one example with real numbers.
2. **App page** (sidebar on the left, same number as the module): play with the sliders.
   Each page starts with *What is this?* and a *How to use this page* tour of experiments.
   Do the experiments in order. The coloured boxes explain what the current picture means.
3. **Assignment notebook** `assignment.ipynb`: write your own code in the cells marked
   `# YOUR CODE HERE`, then run the check cell right below it.
4. **Solution notebook** `solution.ipynb`: open it only after you have tried. Compare your
   approach with it, not just the final number.

**Study order.** Start with `m00_demo` (it only checks that everything works). Then go
through the modules in the table below from top to bottom: m01 to m06 are the maths
foundations (vectors, slopes, probability, estimation, optimisation, information) that every
later model is built on. Plan about two modules per week.

**How the grader works.** Each check cell calls `check(...)`, `check_array(...)` or
`check_function(...)` from `dslearn.grader`. It compares your answer with the expected one
(numbers within a small tolerance) and prints one line: `PASS name` or
`FAIL name: hint`. The hint tells you what is probably wrong. Every result is saved to
`progress/progress.json`, and this page reads that file to fill the *Checks passed* column.
You can re-run a check as many times as you like; the latest result counts.
"""
    )

PAGES_DIR = Path(__file__).resolve().parent / "pages"
# Page DS-role titles -> merged course-level DS role (shared roles become one node on the map).
ROLE_FAMILY = {
    "Describe a population (distribution + spread)": "Distributions & sampling uncertainty",
    "Sampling uncertainty (estimation)": "Distributions & sampling uncertainty",
    "Sampling distributions & uncertainty": "Distributions & sampling uncertainty",
    "Simulation (Monte Carlo)": "Distributions & sampling uncertainty",
    "Uncertainty quantification": "Distributions & sampling uncertainty",
    "Likelihood for pass/fail (Bernoulli) data": "Likelihood / MLE",
    "Count models": "Likelihood / MLE",
    "Model fitting (loss = negative log-likelihood)": "Likelihood / MLE",
    "Choosing the noise family (Poisson, NB, Gamma)": "Likelihood / MLE",
    "Model fitting (optimisation)": "Optimisation (gradient-based fitting)",
    "Step-size / convergence tuning": "Optimisation (gradient-based fitting)",
    "Nonlinear model fitting": "Optimisation (gradient-based fitting)",
    "Classification loss and probability scoring": "Loss & probability scoring",
    "Uncertainty of the target (entropy baseline)": "Loss & probability scoring",
    "Regression (model fitting)": "Regression",
    "Regression / curve fitting": "Regression",
    "Uncertainty-aware prediction": "Regression",
    "Rate modelling with exposure (Poisson / NB regression)": "Regression",
    "Positive skewed response regression": "Regression",
    "Prediction & hold-out validation": "Validation & model selection",
    "Model validation (over/underfitting)": "Validation & model selection",
    "Model selection by cross-validation": "Validation & model selection",
    "Model diagnostics": "Validation & model selection",
    "Evaluating rare-event classifiers": "Validation & model selection",
    "Conditioning / collinearity": "Regularisation & shrinkage",
    "Regularisation for stable prediction": "Regularisation & shrinkage",
    "Bias-variance control (shrinkage)": "Regularisation & shrinkage",
    "Low-data modelling (few parameters)": "Regularisation & shrinkage",
    "Dimensionality reduction (PCA)": "Dimensionality reduction",
    "Supervised dimensionality reduction": "Dimensionality reduction",
    "Sensitivity / feature importance": "Feature screening & importance",
    "Hypothesis testing & feature screening": "Feature screening & importance",
    "Feature screening (information gain)": "Feature screening & importance",
    "Feature selection": "Feature screening & importance",
    "Grouped selection of correlated features": "Feature screening & importance",
    "Interpretable risk model (odds ratios)": "Feature screening & importance",
    "Feature engineering": "Data preparation",
    "Missing-value imputation": "Data preparation",
    "Classification & posterior probability": "Classification",
    "Binary classification (probability score)": "Classification",
    "Decision threshold / cost-sensitive decisions": "Classification",
    "Multivariate screening score": "Classification",
    "Generative classification (fast baseline)": "Classification",
    "Text / token classification (multinomial NB)": "Classification",
    "Prior shift / recalibration": "Classification",
    "Linear multivariate classifier": "Classification",
    "Non-parametric (local) classifier": "Classification",
    "Template / pattern matching": "Classification",
    "Outlier / anomaly rule": "Anomaly & drift detection",
    "Distribution drift / anomaly detection": "Anomaly & drift detection",
    "Mahalanobis distance / anomaly detection": "Anomaly & drift detection",
    "Model checking and count-based anomaly flags": "Anomaly & drift detection",
    "Similarity search (nearest-neighbour retrieval)": "Anomaly & drift detection",
}
# How the foundations feed later models (merged role -> merged role).
FOUNDATION_LINKS = [
    ("Optimisation (gradient-based fitting)", "Every fitted model (m07-m13 and later)"),
    ("Likelihood / MLE", "Optimisation (gradient-based fitting)"),
    ("Likelihood / MLE", "Classification"),
    ("Likelihood / MLE", "Regression"),
    ("Distributions & sampling uncertainty", "Likelihood / MLE"),
    ("Distributions & sampling uncertainty", "Anomaly & drift detection"),
    ("Loss & probability scoring", "Classification"),
    ("Regularisation & shrinkage", "Regression"),
    ("Regularisation & shrinkage", "Classification"),
    ("Dimensionality reduction", "Classification"),
    ("Validation & model selection", "Every fitted model (m07-m13 and later)"),
]
@st.cache_data
def page_traces() -> list[tuple[str, list[dict]]]:
    """(module_label, chains) from the render_trace call of every page, in page order."""
    import ast
    out = []
    for path in sorted(PAGES_DIR.glob("[0-9][0-9]_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "render_trace":
                out.append((ast.literal_eval(node.args[0]), ast.literal_eval(node.args[1])))
                break
    return out
st.header("The learning path: 8 blocks", anchor=False)
st.caption("Work through the blocks in order. Each card shows how many of its module pages are built and passed.")
block_ids = list(BLOCKS)
for start in range(0, len(block_ids), 4):
    cols = st.columns(4)
    for col, b in zip(cols, block_ids[start:start + 4]):
        mids = [m for m, blk, *_ in MODULES if blk == b]
        n_b = sum(1 for m in mids if m in built)
        n_p = sum(1 for m in mids if module_state(m)[0] == "Done")
        word, cls = (("Built", "dsl-status-built") if n_b == len(mids)
                     else ("Partly built", "dsl-status-built") if n_b else ("Planned", "dsl-status-planned"))
        pct = int(100 * n_b / len(mids))
        with col, st.container(border=True, height="stretch"):
            st.markdown(
                f'<p class="dsl-eyebrow">Block {b} | weeks {BLOCKS[b]["weeks"]}</p>'
                f'<p style="font-weight:650;font-size:1.05rem;margin:0">{html.escape(BLOCKS[b]["title"])}</p>'
                f'<div class="dsl-progress" role="img" aria-label="{n_b} of {len(mids)} pages built">'
                f'<span style="width:{pct}%"></span></div>'
                f'<span class="dsl-chip {cls}">{word}</span> '
                f'<span class="dsl-chip">{n_b}/{len(mids)} pages</span> '
                f'<span class="dsl-chip">{n_p} passed</span>',
                unsafe_allow_html=True)
            st.caption(f"{mids[0].split('_')[0]} to {mids[-1].split('_')[0]}")

st.header("Course trace map: module → data science → electronics", anchor=False)
trace_box = st.expander("Open the course trace map (graph and table)", expanded=False)
trace_box.markdown("Every electronics use is reached **through** its data-science role: module concept → "
            "data-science role → electronics application. Shared roles are merged into one node; orange "
            "links show how the foundations (m00-m06) feed the later models. The full chain for each module, "
            "with pitfalls, is in the *Trace: this module → data science → electronics* section of its page.")
traces = page_traces()
with trace_box:
    render_trace_overview(
        [{"module": label, "ds_roles": list(dict.fromkeys(ROLE_FAMILY.get(c["ds_role"], c["ds_role"]) for c in chains))}
         for label, chains in traces],
        links=FOUNDATION_LINKS, title=None)
trace_box.dataframe(pd.DataFrame([
    {"Module": label,
     "Key DS roles": "; ".join(dict.fromkeys(c["ds_role"] for c in chains)),
     "Electronics applications": "; ".join(f"{c['ds_role']} → {c['elec']}" for c in chains)}
    for label, chains in traces]), hide_index=True, width="stretch")
trace_box.caption("How to read this table: one row per module. 'Key DS roles' are the data-science roles of that page's "
           "chains; each electronics application is listed after the DS role that leads to it.")
planned = [(mid, block, title) for mid, block, title, _ in MODULES if mid not in built]
if planned:
    def _span(ids: list[str]) -> str:
        first, last = ids[0].split("_")[0], ids[-1].split("_")[0]
        return first if first == last else f"{first}-{last}"
    with st.expander(f"Planned modules ({len(planned)} not built yet: {_span([m for m, *_ in planned])})",
                     expanded=False):
        lines = []
        for b in sorted({blk for _, blk, _ in planned}):
            items = [(m, t) for m, blk, t in planned if blk == b]
            lines.append(f"- **Block {b}: {BLOCKS[b]['title']} ({_span([m for m, _ in items])}):** "
                         + "; ".join(f"{m.split('_')[0]} {t}" for m, t in items))
        st.markdown("Computed from the pages in `app/pages` (full plan in `course/syllabus.md`):\n\n"
                    + "\n".join(lines))

st.header("Find a module", anchor=False)
rows = []
for mid, block, title, week in MODULES:
    state, n_pass, n_run = module_state(mid)
    rows.append({
        "Module": mid,
        "Block": f"{block} {BLOCKS[block]['title']}",
        "Topic": title,
        "Week": week,
        "Page": "Built" if mid in built else "Planned",
        "Status": state,
        "Checks passed": f"{n_pass}/{n_run}" if n_run else "-",
    })
table = pd.DataFrame(rows)
f1, f2, f3 = st.columns([3, 3, 2])
query = f1.text_input("Search by id or topic", placeholder="e.g. regression, PCA, m17")
blocks_sel = f2.multiselect("Blocks", [f"{b} {v['title']}" for b, v in BLOCKS.items()], placeholder="All blocks")
page_sel = f3.radio("Pages", ["All", "Built", "Planned"], horizontal=True)
view = table
if query.strip():
    q = query.strip().lower()
    view = view[view["Module"].str.lower().str.contains(q, regex=False)
                | view["Topic"].str.lower().str.contains(q, regex=False)]
if blocks_sel:
    view = view[view["Block"].isin(blocks_sel)]
if page_sel != "All":
    view = view[view["Page"] == page_sel]
st.caption(f"{len(view)} of {len(table)} modules shown.")
st.dataframe(view, hide_index=True, width="stretch")
st.caption("How to read this table: one row per module, in study order. 'Checks passed' shows passed / run "
           "for that module's assignment. '-' means you have not run any check there yet. "
           "A row like 3/5 means two checks still FAIL: open the assignment and read the hints.")
if done == 0:
    st.info("You have not finished a module yet. Start with m00_demo: lesson, then app page, then assignment.")
elif done < len(MODULES):
    st.success(f"{done} module(s) fully passed. Continue with the first row that is '-' or not complete.")
else:
    st.success("Every module in the map has all its checks passed. Well done.")
