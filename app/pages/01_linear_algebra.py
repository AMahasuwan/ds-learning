"""m01 linear algebra page: a 2x2 matrix transforming the unit circle, eigenvectors, SVD axes, least squares."""
import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block, step_card  # noqa: E402

# Cheat-sheet diagrams for "The big picture", rendered by scripts/make_m01_bigpicture.py.
BP_ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b0_foundations" / "m01_linear_algebra" / "assets"


def _bp_figure(key: str, name: str, width: int, caption: str) -> None:
    """One cheat-sheet diagram directly under the text it explains (left edge aligned with it), caption below.
    ``width`` is the PNG width / 1.5 so every diagram shows its text at the same size; it shrinks to fit narrow screens."""
    with st.container(key=f"dsl_chart_{key}"):
        st.image(str(BP_ASSETS / name), width=width)
    st.caption(caption)
page_header("m01_linear_algebra", "m01 linear algebra: a matrix is your data table (and a machine that reshapes it)")
st.markdown("Good news: you already use matrices every day. You just call them spreadsheets. "
            "This page shows the two jobs a matrix does in ML, then lets you play with one.")

with st.expander("The big picture", expanded=True):
    st.markdown(
        r"""
**At a glance**, the whole story in four steps:
1. **A matrix is your data table**: rows are dies, columns are tests.
2. **Table times weights = predictions**: one weighted sum per die.
3. **Training = finding the weights** that make predictions match reality.
4. **A matrix is also a machine** that reshapes inputs (the 2x2 demo below).
"""
    )
    with step_card("Face 1: a matrix is just your data table.", 1):
        st.markdown(
            r"""
Open the parquet. One row per die, one column per test.
That's a matrix. 5,000 dies and 300 tests? That's a 5000 by 300 matrix. Nothing scarier than that.
One row on its own (one die's test values) is what people call a **vector**. It's just a list of numbers.
"""
        )
        _bp_figure("bp1", "m01_bp1_table.png", 720, "Your spreadsheet, renamed: rows are dies, columns are tests. Done.")
    with step_card("Multiplying the table by a list of weights = making predictions.", 2):
        st.markdown(
            r"""
Say you want to predict a die's
FT current from its sort tests. The simplest model gives each test a **weight** (how much it counts),
then, for each die, adds up "test value times weight". That's it. That's a linear model.
"Table times weights" is just shorthand for doing that sum for every die at once.

Here's a tiny one you can check on a napkin. Three dies, two tests, weights 3 and 0.5:

| die | test 1 | test 2 | prediction = 3 x test 1 + 0.5 x test 2 |
|-----|--------|--------|-----------------------------------------|
| A   | 1.0    | 2.0    | 3 + 1.0 = **4.0**                       |
| B   | 0.5    | -1.0   | 1.5 - 0.5 = **1.0**                     |
| C   | -1.0   | 0.0    | -3 + 0 = **-3.0**                       |

One number per die. Test 1 has the big weight, so this model mostly "listens" to test 1.
"""
        )
        _bp_figure("bp2", "m01_bp2_predict.png", 860,
                   "Each die's row times the weights, added up, gives one number. Same napkin maths as the table.")
    with step_card("Training = finding the weights.", 3):
        st.markdown(
            r"""
You've got the measured answers for some dies. Training just means
nudging the weights until the predictions line up with reality. The second half of this page does exactly
that, with an ADC calibration (people call that method "least squares").
"""
        )
        _bp_figure("bp3", "m01_bp3_training.png", 780,
                   "Pretend the measured answers are 4, 1 and -3. Bad weights leave gaps; training closes them.")
    with step_card("Face 2: a matrix is a machine that reshapes inputs.", 4):
        st.markdown(
            r"""
Feed it one die's tests, it hands back a new,
mixed-up set of numbers. A layer in a neural net does this. So does crosstalk between two tester channels.
That's the 2x2 demo below. Here's how to read it in ML terms:

- **Green dashed arrow** = one die's two test values (already standardised, so "size 1" is a typical die
  about one sigma from the mean; the grey circle is "every such die").
- **The four sliders (the matrix A)** = the machine: its weights. Output 1 is `a x test1 + b x test2`,
  output 2 is `c x test1 + d x test2`. Same weighted sums as the table above.
- **Green solid arrow** = what comes out for that die.
- **Black ellipse** = what the machine does to *every* possible die at once.
- **Orange and purple arrows** = the main directions the machine stretches most and least. Hold that
  thought: later this is **PCA**, finding the main directions in your data.
- **Flat ellipse (a line)** = two tests that are really saying the same thing. People call this
  **collinearity**, and it makes fits shaky (more on that below).
"""
        )
        _bp_figure("bp4", "m01_bp4_machine.png", 950,
                   "Circle of dies in, ellipse out. Flat ellipse in the corner? Two tests telling you the same story.")
    st.markdown(
        r"""
A few names you'll see on the page, no stress:
- **Determinant** ($\det A$): how much the machine grows or shrinks area. Zero means it squashed everything flat.
- **Eigenvector**: a direction the machine only stretches, never turns. The stretch factor is the **eigenvalue** $\lambda$.
- **SVD**: the long and short axes of the ellipse ($\sigma_1$, $\sigma_2$ = biggest and smallest stretch).
"""
    )
with st.expander("What is this?", expanded=False):
    st.markdown(
        r"""
Short version: you'll set the four numbers of a 2x2 matrix and watch what it does to every arrow of
length 1. The first column of $A$ is where the arrow $(1, 0)$ lands, the second column is where $(0, 1)$
lands. Everything else just follows from those two, which is why a circle turns into an ellipse.

**From ML to the bench (same words).** Picture two coupled tester channels. The *data* is the pair of true
input voltages, the matrix's *weights* are the coupling (diagonal = each channel's gain, off-diagonal =
crosstalk), and the *prediction* is what the tester actually reads. Undoing crosstalk means running the
machine backwards (the inverse). That only works nicely if the ellipse is fat, not a needle. A needle here
is exactly the same headache as two collinear tests in a regression.

Then the second half puts it to work: **training** a two-weight model (gain and offset) to calibrate
an ADC from noisy readings.
"""
    )
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace('m01 Linear algebra', [{'concept': 'Normal equations (least squares)', 'formula': 'X^\\top X\\,\\theta = X^\\top y', 'ds_role': 'Regression (model fitting)', 'ds_detail': 'Closed-form fit behind linear regression (m07), ridge/lasso (m08) and the linear part of GLMs (m10).', 'elec': 'ADC/DAC gain & offset calibration', 'elec_detail': 'Data: applied voltages $v_i$ and readings $y_i$ per device. Fit $\\theta=(\\hat g,\\hat o)$, correct $v_{corr}=(y-\\hat o)/\\hat g$; output trims and residual INL. *Pitfall:* endpoint vs best-fit INL differ; unsettled readings bias the fit.'}, {'concept': 'Matrix-vector product $\\hat y = X\\theta$ (projection onto the columns of $X$)', 'formula': '\\hat y = X\\theta,\\quad X^\\top (y-\\hat y) = 0', 'ds_role': 'Prediction & hold-out validation', 'ds_detail': 'Once $\\theta$ is fitted, a new row of inputs times $\\theta$ is the prediction; the residual is orthogonal to the columns of $X$. Judge the predictor on held-out groups (m41 Validation & leakage).', 'elec': 'Tester correlation & test-time reduction', 'elec_detail': 'Fit $y_B=\\hat g\\,y_A+\\hat o$ between testers, or predict a slow test from fast ones. *Pitfall:* noisy $x$ biases $\\hat g$ towards 0 (use Deming); validate on lots the fit never saw.'}, {'concept': 'Matrix inverse and determinant $\\det A$', 'formula': '\\mathbf{x}=A^{-1}\\mathbf{y},\\quad \\det A = ad-bc', 'ds_role': 'Conditioning / collinearity', 'ds_detail': 'Near-singular $X^\\top X$ makes fits unstable; motivates ridge (m08) and feature scaling.', 'elec': 'Crosstalk de-mixing', 'elec_detail': '2-channel coupling matrix $A$ maps true inputs to readings; $A^{-1}$ undoes it. *Pitfall:* $\\det A\\approx 0$ (large $\\sigma_1/\\sigma_2$) amplifies noise; same failure as a floating node in nodal analysis $G\\mathbf v=\\mathbf i$.'}, {'concept': 'Eigenvectors / SVD', 'formula': '\\Sigma\\,\\mathbf{u}=\\lambda\\,\\mathbf{u}', 'ds_role': 'Dimensionality reduction (PCA)', 'ds_detail': 'Eigenvectors of the covariance are the principal components (m22); also used in LDA (m12) and ICA (m23).', 'elec': 'Correlated parametric tests', 'elec_detail': 'Data: one row per die, one column per test. Leading eigenvectors show tests that move together (e.g. $I_{DD}$ and leakage tracking $V_{th}$): a few process directions instead of e.g. 300 columns. *Pitfall:* standardise columns first.'}])
    st.markdown(
        r"""
#### Try it on your own data
1. Grab the parquet (it's already your matrix: one row per die) and pick a few related tests, say supply currents and leakages.
2. Drop dies with NaN in those columns, then standardise each column (subtract the mean, divide by the std) so V and mV play fair.
3. Compute the covariance matrix and run `np.linalg.eigh`. See which tests get big weights in the first eigenvector: they move together.
4. Want a predictor? Train the weights $\theta$ on some lots and check the error on lots it never saw (split by lot, not by die).

#### When NOT to use it
- The relationship bends or has thresholds: a straight weighted sum won't cut it, try decision trees or boosting (m15-m17).
- Lots of tests saying the same thing and the weights go wild: use ridge or lasso (m08).
- You're predicting pass/fail, not a number: use logistic regression (m09).
"""
    )
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        r"""
- Computer graphics: rotation, scaling and projection matrices move every 3-D point.
- Recommender systems: the SVD of a user-by-item matrix finds hidden "taste" directions.
- GPS and surveying: the position is the least-squares solution of many range equations.
"""
    )
with st.expander("How to use this page"):
    st.markdown(
        r"""
1. Set $a = 1,\ b = 0,\ c = 0,\ d = 1$. The black ellipse sits right on the grey circle and $\det A = 1$,
   because this matrix does nothing at all. **→ in ML this means** a layer that passes each test straight
   through: weight 1 on itself, 0 on the other.
2. Set $a = 2,\ d = 0.5,\ b = c = 0$. You get a wide, flat ellipse, and the orange arrows sit on the axes
   with $\lambda = 2$ and $0.5$. It just stretches test 1 and squashes test 2. **→ in ML this means** test 1
   gets weight 2, test 2 gets 0.5, so the output listens 4x more to test 1. Same thing happens by accident
   when one test is in V and the other in mV, which is why we standardise.
3. Set $a = 1,\ b = 2,\ c = 0.5,\ d = 1$. Boom: $\det A = 0$, rank 1, condition number infinite, and the
   ellipse collapses to a line, because both columns point the same way. **→ in ML this means** two tests
   that say the same thing (collinear). The model can't tell whose effect is whose, so the fit has no single
   answer. Fixes: drop one, or use ridge (m08).
4. Set $a = 0,\ b = -1,\ c = 1,\ d = 0$. A blue info box says there's no real eigenvector, because this is
   a pure $90^\circ$ rotation that turns every direction. **→ in ML this means** a reshaping that mixes the
   tests without favouring any direction.
5. Tick **Show SVD axes**. Purple arrows mark the ellipse's longest and shortest radius. **→ in ML this means**
   the directions the machine boosts most and least. Do this on your data's covariance and those are the
   **PCA** directions.
6. Move the **probe angle**. The green arrows (one die in, one die out) swing round, and the live equation
   shows the output as "test 1 times column 1 plus test 2 times column 2". **→ in ML this means** you're
   feeding one die through the layer and watching its weighted sum come out.
7. Down in the calibration part, crank **Noise** to 20 mV and drop to 3 points. The gain and offset errors
   jump. **→ in ML this means** a model trained on a few noisy rows learns bad weights. More data averages
   the noise out.
"""
    )

_chart1, _ctl1, _notes1 = demo_block("01_linear_algebra_1")
c1 = c2 = _ctl1
a = c1.slider(r"$a = A_{11}$", -3.0, 3.0, 2.0, step=0.1,
              help=r"Top-left: how much test 1 counts towards output 1 (its weight). Bigger $|a|$ stretches the picture sideways.")
c = c1.slider(r"$c = A_{21}$", -3.0, 3.0, 0.5, step=0.1,
              help=r"Bottom-left: how much test 1 sneaks into output 2. Think crosstalk, or a weight that mixes tests.")
b = c2.slider(r"$b = A_{12}$", -3.0, 3.0, 1.0, step=0.1,
              help=r"Top-right: how much test 2 sneaks into output 1. Crosstalk the other way round.")
d = c2.slider(r"$d = A_{22}$", -3.0, 3.0, 1.0, step=0.1,
              help=r"Bottom-right: how much test 2 counts towards output 2 (its weight). Bigger $|d|$ stretches it up and down.")
A = np.array([[a, b], [c, d]])
show_eig = _ctl1.checkbox("Show real eigenvectors (directions A only stretches)", value=True,
                       help="Draws the orange directions the machine only stretches (never turns), with their stretch factor $\\lambda$.")
show_svd = _ctl1.checkbox(r"Show SVD axes of the ellipse ($\sigma_i \mathbf{u}_i$)", value=False,
                       help="Purple arrows along the ellipse's longest and shortest radius. These become the PCA directions later.")

det = float(np.linalg.det(A))
rank = int(np.linalg.matrix_rank(A))
U, s, Vt = np.linalg.svd(A)
m1, m2, m3 = st.columns(3)
m1.metric(r"$\det A$ (area scale)", f"{det:.3f}",
          help="How much area grows or shrinks (ellipse area over circle area). Negative = mirrored. Zero = squashed flat.")
m2.metric(r"rank $A$", f"{rank}", help="How many truly different directions survive. 2 = all good, 1 = squashed to a line (two tests saying the same thing), 0 = everything gone.")
m3.metric("condition number", "inf" if s[-1] < 1e-12 else f"{s[0] / s[-1]:.2f}",
          help=r"Biggest stretch over smallest stretch ($\kappa = \sigma_{max} / \sigma_{min}$). Near 1 = relaxed. Above ~100 = be careful (the page warns you). Above ~1000 = tiny noise turns into big errors.")
st.caption(r"Cheat sheet: $\det A$ is how much area grows or shrinks ($|\det A| = 1$ keeps it the same). Rank 2 means you can undo the machine. "
           "Condition number near 1 is what you want; above ~100 the machine is close to squashing things flat.")

cond = np.inf if s[-1] < 1e-12 else s[0] / s[-1]
if rank < 2:
    st.warning(r"$\det A = 0$: the machine squashed everything onto a line (or a dot). You can't run it backwards, "
               r"and there's no single answer to solve for. In ML terms: two tests that are perfectly collinear.")
elif cond > 100:
    st.warning(f"Condition number {cond:.0f} is above 100: the ellipse is nearly a needle. Undo this machine and your noise gets blown up. "
               "In ML terms: two tests that almost say the same thing, so the fitted weights get shaky.")
else:
    st.success(f"Nice, healthy matrix (condition number {cond:.2f}, under 100): you can undo it and nothing gets lost.")
if det < 0:
    st.info(r"$\det A < 0$: the machine also flips the picture like a mirror (the blue and vermillion arrows swap sides).")

C_COL1, C_COL2, C_PROBE, C_SVD, C_EIG = 0, 1, 2, 3, 4
theta_deg = _ctl1.slider(r"Probe angle $\theta$ (degrees) of the unit vector $\mathbf{x} = (\cos\theta, \sin\theta)$",
                      0, 360, 30, step=5,
                      help=r"Picks one die of size 1, $\mathbf{x}$, on the circle. The page runs it through the machine to get "
                           r"$A\mathbf{x}$ and draws both (green) on the chart.")
th = np.deg2rad(theta_deg)
xp = np.array([np.cos(th), np.sin(th)])
Axp = A @ xp
evals, evecs = np.linalg.eig(A)
S_A, S_B = sym("a", "a", C_COL1), sym("b", "b", C_COL2)
S_C, S_D = sym("c", "c", C_COL1), sym("d", "d", C_COL2)
S_X1, S_X2 = sym("x1", r"\cos\theta", C_PROBE), sym("x2", r"\sin\theta", C_PROBE)
st.subheader("Live equation")
live_equation(
    rf"A\mathbf{{x}} = \begin{{pmatrix}} {S_A} & {S_B} \\ {S_C} & {S_D} \end{{pmatrix}}"
    rf"\begin{{pmatrix}} {S_X1} \\ {S_X2} \end{{pmatrix}} = {S_X1}\begin{{pmatrix}} {S_A} \\ {S_C} \end{{pmatrix}}"
    rf" + {S_X2}\begin{{pmatrix}} {S_B} \\ {S_D} \end{{pmatrix}},\qquad \det A = {S_A}{S_D} - {S_B}{S_C}",
    rf"A\mathbf{{x}} = {val(xp[0], '.3f', C_PROBE)}\begin{{pmatrix}} {val(a, '.2f', C_COL1)} \\ {val(c, '.2f', C_COL1)} \end{{pmatrix}}"
    rf" + {val(xp[1], '.3f', C_PROBE)}\begin{{pmatrix}} {val(b, '.2f', C_COL2)} \\ {val(d, '.2f', C_COL2)} \end{{pmatrix}}"
    rf" = \begin{{pmatrix}} {Axp[0]:.3f} \\ {Axp[1]:.3f} \end{{pmatrix}},\qquad"
    rf" \det A = {val(a, '.2f', C_COL1)}\cdot{val(d, '.2f', C_COL2)} - {val(b, '.2f', C_COL2)}\cdot{val(c, '.2f', C_COL1)} = {det:.3f}",
    result=rf"\theta = {theta_deg}^\circ:\ \ \|A\mathbf{{x}}\| = {np.linalg.norm(Axp):.3f}\ \ (\text{{stretch of this arrow}}),"
           rf"\qquad \sigma_{{min}} = {s[-1]:.3f} \le \|A\mathbf{{x}}\| \le \sigma_{{max}} = {s[0]:.3f}",
    title="Matrix times vector, drawn in the chart below",
)
param_legend([
    (r"(a,\ c)", r"first column of $A$ = image of $\mathbf{e}_1$ (blue arrow)", f"({a:.2f},\\ {c:.2f})", C_COL1),
    (r"(b,\ d)", r"second column of $A$ = image of $\mathbf{e}_2$ (vermillion arrow)", f"({b:.2f},\\ {d:.2f})", C_COL2),
    (r"\mathbf{x}", r"one die's two test values, and what comes out, $A\mathbf{x}$ (green arrows)",
     f"({xp[0]:.3f},\\ {xp[1]:.3f})", C_PROBE),
])
st.caption(r"Wiggle $a$ or $c$: the blue column changes in the equation and the blue arrow moves on the chart. "
           r"Move the probe angle: the green die values change and the green output arrow follows.")
t = np.linspace(0, 2 * np.pi, 300)
circle = np.vstack([np.cos(t), np.sin(t)])
ellipse = A @ circle
st.markdown(r"**In test terms:** same words as ML. The *data* $\mathbf{x}$ is the true input on two coupled channels, "
            r"the *weights* in $A$ are gain and crosstalk, and the *prediction* $A\mathbf{x}$ is what the tester reads. "
            r"The ellipse shows how that coupling bends every possible input of size 1.")
fig, ax = new_figure(r"Unit circle and its image $A\mathbf{x}$", r"$x_1$", r"$x_2$")
ax.plot(*circle, color="0.6", label="unit circle")
ax.plot(*ellipse, color="k", lw=2, label=r"$A\mathbf{x}$ for all unit $\mathbf{x}$")
for j, cidx in enumerate([C_COL1, C_COL2]):
    col = PARAM_COLORS[cidx]
    ax.annotate("", xy=A[:, j], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.text(*(A[:, j] * 1.08), rf"$A\mathbf{{e}}_{j + 1}$", color=col, fontsize=12)
pc = PARAM_COLORS[C_PROBE]
ax.annotate("", xy=xp, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=pc, lw=1.5, ls="--"))
ax.annotate("", xy=Axp, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=pc, lw=2.5))
ax.text(*(xp * 1.12), r"$\mathbf{x}$", color=pc, fontsize=12)
ax.text(*(Axp * 1.08 + 0.05), r"$A\mathbf{x}$", color=pc, fontsize=12)
if show_eig:
    if np.all(np.abs(evals.imag) < 1e-12):
        ec = PARAM_COLORS[C_EIG]
        for i_l, (lam, v) in enumerate(zip(evals.real, evecs.real.T)):
            ax.plot([-3 * v[0], 3 * v[0]], [-3 * v[1], 3 * v[1]], "--", color=ec, lw=1)
            ax.annotate("", xy=lam * v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ec, lw=2.5))
            ax.text(*(lam * v * 1.1), rf"$\lambda_{i_l + 1}={lam:.2f}$", color=ec)
    else:
        st.info(r"Complex eigenvalues: $A$ rotates every direction, so there is no real eigenvector.")
if show_svd:
    sc = PARAM_COLORS[C_SVD]
    for k in range(2):
        ax.annotate("", xy=s[k] * U[:, k], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=sc, lw=2.5))
        ax.text(*(s[k] * U[:, k] * 1.1), rf"$\sigma_{k + 1}\mathbf{{u}}_{k + 1}$", color=sc)
lim = max(1.5, float(np.abs(ellipse).max()) * 1.15)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect("equal")
ax.legend(loc="lower right")
_chart1.pyplot(fig)
_notes1.caption(r"Reading the chart: grey circle = every die of size 1 going in. Black ellipse = all of them coming out. "
           r"Blue and vermillion arrows = the two columns of $A$ (where $(1,0)$ and $(0,1)$ land). Green dashed = your die in, "
           r"green solid = your die out. Orange = directions that only get stretched (arrow length is $\lambda$). "
           r"Purple (if ticked) = the ellipse's long and short axes. "
           "Fat, round ellipse = happy matrix. Thin needle = nearly squashed flat, so trouble.")
ev_txt = ",\\ ".join(f"{complex(e).real:.3f}" + (f"{complex(e).imag:+.3f}i" if abs(complex(e).imag) > 1e-12 else "")
                     for e in evals)
st.markdown(rf"Eigenvalues: $\lambda = {ev_txt}$. Singular values: $\sigma = {s[0]:.3f},\ {s[1]:.3f}$. "
            r"Fun check: multiply the two $\lambda$s (or the two $\sigma$s) and you get the area change, $\det A$ (up to sign).")

st.subheader("Least squares: calibrate gain and offset")
st.markdown(r"""
**Quick bridge: this is training a model.** Remember the big picture up top? Here it is for real. The model has
just two weights: a **gain** and an **offset**. Each calibration point is one row of the data table $X$, and that row
holds two things: the voltage you applied, and a plain 1 (the 1 is a little trick so the offset gets its own weight).

| row | applied voltage $v$ | constant | prediction |
|-----|---------------------|----------|------------|
| 1   | 0.00 V              | 1        | gain x 0.00 + offset |
| 2   | 0.25 V              | 1        | gain x 0.25 + offset |
| ... | ...                 | ...      | ...        |

So "table times weights" gives the expected reading for every point, exactly like the dies example.
**Training** = pick the gain and offset that make those predictions match what the instrument actually read.
""")
st.markdown(r"The setup: you apply known voltages from 0 to 2.5 V and read a noisy instrument, $y = g\,v + o + \varepsilon$ "
            r"(true gain $g$, true offset $o$, noise $\varepsilon$). Least squares picks the gain and offset that make the "
            r"squared misses $\sum_i (y_i - \hat g v_i - \hat o)^2$ as small as possible. There's a one-line shortcut for it "
            r"($X^\top X\,\theta = X^\top y$, people call it the normal equations; $X^\top$ is just the table flipped on its side). "
            r"Then you fix each reading with $v_{corr} = (y - \hat o)/\hat g$. Linear regression (m07) is this same thing with more columns.")
_chart2, _ctl2, _notes2 = demo_block("01_linear_algebra_2")
k1 = k2 = k3 = _ctl2
gain = k1.slider("True gain", 0.95, 1.05, 1.0125, step=0.0005, format="%.4f",
                 help="The instrument's real slope, the answer training should find. 1.0 = perfect. Above 1 it reads high, worse at high voltage.")
offset_mv = k2.slider("True offset (mV)", -50.0, 50.0, -18.3, step=0.1,
                      help="What it reads with 0 V in. Shifts every reading by the same amount. The second weight training should find.")
noise_mv = k3.slider(r"Noise $\sigma$ (mV)", 0.0, 20.0, 2.0, step=0.5,
                     help="Random wobble on each reading. More noise = training learns gain and offset less accurately.")
n_pts = _ctl2.slider("Number of calibration points", 2, 50, 11,
                  help="How many rows of training data (voltages between 0 and 2.5 V). More rows average the noise out.")
rng = np.random.default_rng(1)
v = np.linspace(0.0, 2.5, n_pts)
y = gain * v + offset_mv / 1e3 + rng.normal(0, noise_mv / 1e3, n_pts)
X = np.column_stack([v, np.ones_like(v)])
theta = np.linalg.solve(X.T @ X, X.T @ y)
r1, r2 = st.columns(2)
r1.metric("Fitted gain", f"{theta[0]:.5f}", f"{theta[0] - gain:+.5f}",
          help="The gain weight training came up with. The small number is learned minus true: closer to 0 is better.")
r2.metric("Fitted offset (mV)", f"{1e3 * theta[1]:.2f}", f"{1e3 * theta[1] - offset_mv:+.2f}",
          help="The offset weight training came up with, in mV. The small number is learned minus true.")
after = 1e3 * ((y - theta[1]) / theta[0] - v)
raw = 1e3 * (y - v)
raw_rms, after_rms = float(np.sqrt(np.mean(raw ** 2))), float(np.sqrt(np.mean(after ** 2)))
if n_pts == 2:
    st.warning("Only 2 points? The line goes exactly through both, so it happily learns the noise as if it were real. Classic overfitting.")
st.info(f"RMS error before calibration: {raw_rms:.2f} mV; after: {after_rms:.2f} mV. "
        + ("Nice: calibration killed most of the systematic error. What's left is mostly noise."
           if after_rms < 0.5 * raw_rms else "Not much better: the noise is bigger than the gain/offset error, so there's little to fix."))
if noise_mv > 0 and abs(1e3 * theta[1] - offset_mv) > 2 * noise_mv / np.sqrt(n_pts):
    st.warning(r"The learned offset is further off than the noise level ($\sigma/\sqrt{n}$) says it should be. Add more calibration points.")
C_G, C_O, C_V = 0, 1, 2
v_probe = _ctl2.slider(r"Probe voltage $v_p$ (V)", 0.0, 2.5, 1.5, step=0.05,
                    help=r"Pick one voltage. The page makes a prediction with the learned weights, $\hat y = \hat g v + \hat o$, then "
                         r"corrects it, $v_{corr} = (\hat y - \hat o)/\hat g$, and marks it in green on the chart.")
g_hat, o_hat = float(theta[0]), float(theta[1])
y_probe = g_hat * v_probe + o_hat
XtX, Xty = X.T @ X, X.T @ y
S_G, S_O, S_V = sym("g", r"\hat g", C_G), sym("o", r"\hat o", C_O), sym("v", r"v_p", C_V)
st.subheader("Live equation")
live_equation(
    rf"\hat y = {S_G}\,{S_V} + {S_O},\qquad X^\top X \begin{{pmatrix}} {S_G} \\ {S_O} \end{{pmatrix}} = X^\top y,"
    rf"\qquad \text{{raw error}}(v) = 1000\,\big(({S_G}-1)\,v + {S_O}\big)\ \mathrm{{mV}}",
    rf"\begin{{pmatrix}} {XtX[0, 0]:.3f} & {XtX[0, 1]:.3f} \\ {XtX[1, 0]:.3f} & {XtX[1, 1]:.0f} \end{{pmatrix}}"
    rf"\begin{{pmatrix}} {val(g_hat, '.5f', C_G)} \\ {val(o_hat, '.5f', C_O)} \end{{pmatrix}} = "
    rf"\begin{{pmatrix}} {Xty[0]:.4f} \\ {Xty[1]:.4f} \end{{pmatrix}},\qquad "
    rf"\hat y = {val(g_hat, '.5f', C_G)}\cdot{val(v_probe, '.2f', C_V)} + {val(o_hat, '.5f', C_O)} = {y_probe:.5f}\ \mathrm{{V}}",
    result=rf"\text{{raw error at }} {val(v_probe, '.2f', C_V)}\ \mathrm{{V}} = {1e3 * (y_probe - v_probe):.2f}\ \mathrm{{mV}},"
           rf"\qquad v_{{corr}} = \frac{{{y_probe:.5f} - {val(o_hat, '.5f', C_O)}}}{{{val(g_hat, '.5f', C_G)}}} = {(y_probe - o_hat) / g_hat:.4f}\ \mathrm{{V}}",
    title="Least-squares fit and correction, drawn in the chart below",
)
param_legend([
    (r"\hat g", "learned gain weight (slope of the dashed line = gain error)", f"{g_hat:.5f}", C_G),
    (r"\hat o", "learned offset weight (dashed line at 0 V, diamond)", f"{1e3 * o_hat:.2f}\\ \\mathrm{{mV}}", C_O),
    (r"v_p", "the voltage you picked (vertical line)", f"{v_probe:.2f}\\ \\mathrm{{V}}", C_V),
])
st.caption(r"Slide **True offset** and the vermillion $\hat o$ follows in the equation, and the diamond at 0 V moves. "
           r"Slide **True gain** and the blue $\hat g$ tilts the dashed line.")
st.markdown(r"**In test terms:** each dot is one row of *training data* for one ADC (applied voltage across, error in mV up). "
            r"The squares are what the device reads once you trim it with the learned *weights* $\hat g$ and $\hat o$.")
fig2, ax2 = new_figure("Residuals after calibration", r"applied $v$ (V)", "error (mV)")
ax2.plot(v, raw, "o", color="0.45", label="raw error")
ax2.plot(v, after, "s-", color=PARAM_COLORS[5], label="after correction")
vv = np.array([0.0, 2.5])
ax2.plot(vv, 1e3 * ((g_hat - 1) * vv + o_hat), "--", color=PARAM_COLORS[C_G], lw=2,
         label=r"fitted raw error $1000((\hat g-1)v+\hat o)$")
ax2.plot([0], [1e3 * o_hat], "D", color=PARAM_COLORS[C_O], ms=9, label=r"$\hat o$ at $v=0$")
ax2.annotate(rf"$\hat o={1e3 * o_hat:.1f}$ mV", xy=(0, 1e3 * o_hat), xytext=(0.15, 1e3 * o_hat),
             color=PARAM_COLORS[C_O], va="center")
ax2.axvline(v_probe, color=PARAM_COLORS[C_V], lw=1.2)
ax2.plot([v_probe], [1e3 * (y_probe - v_probe)], "o", color=PARAM_COLORS[C_V], ms=9)
ax2.annotate(r"$v_p$", xy=(v_probe, 1e3 * (y_probe - v_probe)), xytext=(6, 6), textcoords="offset points",
             color=PARAM_COLORS[C_V])
ax2.axhline(0, color="k", lw=0.8)
ax2.legend(fontsize=8)
_chart2.pyplot(fig2)
_notes2.caption(r"Reading the chart: across = applied voltage, up = reading error in mV. Grey circles = raw error. "
           r"Blue dashed line = the error the model thinks is there (height at 0 V is the offset $\hat o$, slope is "
           r"$1000(\hat g - 1)$ mV/V). Sky-blue squares = error after correction. Green = your picked voltage. "
           "What good looks like: squares hugging the black zero line, no tilt.")

with st.expander("Key takeaways"):
    st.markdown(
        r"""
- A matrix is your data table: one row per die, one column per test.
- Table times weights = one weighted sum per die = the predictions. Training = finding weights that make them match reality.
- A matrix is also a machine that reshapes inputs (a neural-net layer, channel crosstalk). Its columns show where $(1,0)$ and $(0,1)$ land.
- $\det A$ is how much area grows or shrinks. Zero means it squashed things flat and you can't undo it.
- Eigenvectors and SVD axes are the directions it stretches most and least. Later, that's PCA.
- Big condition number (above ~100) = nearly flat = two tests saying almost the same thing, so shaky weights.
- Least squares is training a linear model. The calibration here is a 2-weight version of linear regression (m07).
"""
    )
    st.markdown("**Key formula**")
    st.latex(r"A\mathbf{v}=\lambda\mathbf{v},\qquad X^\top X\,\theta = X^\top y")
    st.markdown("In plain words: $A$ is the machine, $\\mathbf{v}$ a direction it only stretches, $\\lambda$ how much. "
                "$X$ is the data table (people call it the design matrix: one row per calibration point, holding the voltage and a 1), "
                "$y$ the readings, $\\theta = (\\hat g, \\hat o)$ the two weights (gain, offset), and $^\\top$ means flip the table on its side.")
    st.markdown("**Go deeper:** `modules/b0_foundations/m01_linear_algebra/lesson.ipynb` "
                "(sections 2, 4, 6, 7, 8 match this page).")
module_nav("m01_linear_algebra")
