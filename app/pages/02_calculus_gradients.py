"""m02 calculus page: derivative as the slope of a tangent, finite differences, gradient field and descent."""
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

# Cheat-sheet diagrams for "The big picture", rendered by scripts/make_m02_bigpicture.py.
BP_ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b0_foundations" / "m02_calculus_gradients" / "assets"


def _bp_figure(key: str, name: str, width: int, caption: str) -> None:
    """One cheat-sheet diagram directly under the text it explains (left edge aligned with it), caption below.
    ``width`` is the PNG width / 1.5 so every diagram shows its text at the same size; it shrinks to fit narrow screens."""
    with st.container(key=f"dsl_chart_{key}"):
        st.image(str(BP_ASSETS / name), width=width)
    st.caption(caption)
page_header("m02_calculus_gradients", "m02 calculus & gradients: which way do I turn the knobs?")
st.markdown("Calculus sounds scary, but in ML you only need one idea from it: the slope. "
            "This page shows what a slope is, why training cares about it, then lets you watch a model roll downhill.")

with st.expander("The big picture", expanded=True):
    st.markdown(
        r"""
**At a glance**, the whole story in four steps:
1. **A derivative is just a slope**: nudge a knob a bit, see how much the output moves.
2. **In ML the knobs are the weights** and the output is the **loss** (how wrong the model is).
3. **The gradient** = which way is downhill, for every weight at once.
4. **Training = keep stepping downhill** (that's gradient descent; page 05 goes deeper).
"""
    )
    with step_card("A derivative is just a slope.", 1):
        st.markdown(
            r"""
Turn a knob a tiny bit and watch the output. If it moved a lot, the slope is steep. If it barely
moved, the slope is flat. That's all a derivative is: "how much does the output move per bit of nudge?"
A computer gets it the lazy way: nudge by a small step $h$, measure the change, divide by $h$.
That's part 1 of this page.
"""
        )
        _bp_figure("bp1", "m02_bp1_slope.png", 720,
                   "Nudge sideways (vermillion), see how far the output moves (blue). The green line's slope is the derivative.")
    with step_card("In ML, the knobs are the weights and the output is the loss.", 2):
        st.markdown(
            r"""
Here's the bit most courses skip. In part 1 the knob is any old input. In ML training, the knob is
**always a weight**, and the output is the **loss**: one number for how wrong the model is.
The data doesn't move. The dies are what they are. You only get to turn the weights.

Remember page 01's three dies? Same tests, same measured answers (4, 1 and -3). Try weights 1 and 0.5:
the predictions miss by 2, 1 and -2. Square the gaps, average them, and you get a loss of 3.
Try weight 3 instead and the gaps vanish: loss 0. Do that for every possible weight and you get a curve
(with two weights, a bowl). **Every point on the bowl = how wrong the model is with those weights.**
"""
        )
        _bp_figure("bp2", "m02_bp2_loss.png", 900,
                   "Left: weights 1 and 0.5 miss every die, loss 3. Right: the same sum for every test-1 weight. Bottom at 3.")
    with step_card("The gradient = which way is downhill, for every weight at once.", 3):
        st.markdown(
            r"""
With two weights, ask the slope question twice: "nudge weight 1, does the loss go up or down?" and
the same for weight 2. Put both answers together and you get the **gradient**, written $\nabla L$.
It points uphill, so you go the opposite way. A real model has hundreds of weights. Same trick, longer list.
"""
        )
        _bp_figure("bp3", "m02_bp3_gradient.png", 760,
                   "Same 3 dies, both weights free. Rings = equal loss. From (1, 2): raise weight 1, drop weight 2.")
    with step_card("Training = keep stepping downhill.", 4):
        st.markdown(
            r"""
Take a small step downhill, work out the new gradient, step again. Repeat until the loss stops dropping.
That's **gradient descent**, and it's how nearly every model gets trained. How big each step is
(the **learning rate**) matters a lot: too small and you wait forever, too big and you fly off the bowl.
Part 2 of this page lets you break it on purpose.
"""
        )
        _bp_figure("bp4", "m02_bp4_descent.png", 960,
                   "Left: the path from (1, 2) to the bottom. Right: the loss after each step. Big drops early, then it settles.")
    st.markdown(
        r"""
A few names you'll see on the page, no stress:
- **Tangent**: the straight line that just touches the curve. Its slope is the derivative.
- **Finite difference**: the "nudge by $h$ and divide" trick. The **central** version nudges both ways and is far more accurate.
- **Learning rate** $\eta$ (eta): how big each downhill step is.
- **Hessian** $H$: how curved the bowl is. You only need it to know the biggest safe learning rate.
"""
    )
with st.expander("What is this?", expanded=False):
    st.markdown(
        r"""
Short version: part 1 lets you measure a slope on a curve, and see how the computer's "nudge and divide"
estimate $f'(x) \approx \frac{f(x+h) - f(x)}{h}$ gets better (and then worse!) as the nudge $h$ shrinks.
Part 2 gives you a two-weight loss bowl and lets you run gradient descent on it, one step
$\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla f$ at a time.

**From ML to the bench (same words).** Picture trimming a circuit with two pots. The *weights* are the two
pot positions, the *loss* is the measured output error, and the *gradient* is "how much the error moves per
click of each pot". Turn both pots a little in the direction that lowers the error most, measure, repeat:
you're doing gradient descent by hand. Turn too far each time (learning rate too big) and the output
overshoots and rings. And $\partial V_{out}/\partial R$, the circuit sensitivity you already know, is just a
slope from part 1.
"""
    )
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace('m02 Calculus & gradients', [{'concept': 'Finite-difference derivative', 'formula': "f'(x)\\approx \\frac{f(x+h)-f(x)}{h}", 'ds_role': 'Sensitivity / feature importance', 'ds_detail': 'Local effect of an input on an output; ideas reused in gradient checking (m05) and explainability (Block 6).', 'elec': 'Circuit sensitivity & TC', 'elec_detail': 'Nudge one component by $h$ to rank yield-critical parts; or $\\Delta V/\\Delta T$ from `VREF_COLD/ROOM/HOT` columns gives TC in ppm/°C. *Pitfall:* $h$ too large measures curvature, too small hits round-off (the $k$ slider); a bowed bandgap gives chord $\\neq$ tangent.'}, {'concept': 'Discrete derivative and running sum', 'formula': '\\mathrm{DNL}_k = \\frac{T_{k+1}-T_k}{\\mathrm{LSB}}-1,\\quad \\mathrm{INL}_k=\\sum_{j\\le k}\\mathrm{DNL}_j', 'ds_role': 'Feature engineering', 'ds_detail': 'Differences and cumulative sums turn raw sequences into model features (time series, Block 4).', 'elec': 'DNL / INL of a converter', 'elec_detail': 'Data: code-transition levels per die. Output: worst DNL and missing codes. *Pitfall:* noisy transitions give noisy differences; use the histogram method with enough hits per code.'}, {'concept': 'Gradient descent update', 'formula': '\\mathbf{w}_{t+1}=\\mathbf{w}_t-\\eta\\,\\nabla f(\\mathbf{w}_t)', 'ds_role': 'Model fitting (optimisation)', 'ds_detail': 'Core optimiser (m05) for logistic regression (m09), GLMs (m10), boosting (m17) and neural nets (Block 5).', 'elec': 'WS-to-FT pass/fail model', 'elec_detail': 'Fit logistic regression for FT fail from WS parametrics. *Pitfall:* unscaled features (nA next to V) give a narrow bowl (ill-conditioned $H$), so descent zig-zags; standardise first.'}, {'concept': 'Step-size stability $\\eta < 2/\\lambda_{max}(H)$', 'formula': '\\eta < 2/\\lambda_{max}(H)', 'ds_role': 'Step-size / convergence tuning', 'ds_detail': 'Learning-rate choice; same tuning issue in m05 and every neural net.', 'elec': 'Iterative trim & model extraction', 'elec_detail': 'Trim on ATE: measure at two codes, estimate slope, step downhill; extract diode/MOSFET parameters from I-V. *Pitfall:* too large $\\eta$ oscillates and costs test time; I-V error surfaces can have several minima.'}])
    st.markdown(
        r"""
#### Try it on your own data
1. From the parquet, take a die-level test measured at two or three temperatures (one row per die, one column per temperature).
2. Drop dies with any NaN in those columns, and keep the final retest result for each die.
3. Compute the slope $\Delta V/\Delta T$ for each die (in ppm/°C) and plot its histogram for each lot.
4. Check the bow: compare the cold-to-room slope with the room-to-hot slope. If they differ, a single TC number hides curvature.

#### When NOT to use it
- A closed-form answer exists, e.g. linear least squares: use the normal equations (m01, m07) instead of iterating.
- The model is not differentiable, e.g. trees or thresholds: use the tree methods (m15-m17) or a grid search.
- Measurements are very noisy: a finite difference of raw readings amplifies the noise, so fit a smooth curve first (m07).
"""
    )
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        r"""
- Deep learning: every neural network is trained by gradient descent on a loss (m31).
- Economics: marginal cost and revenue are derivatives of cost and revenue curves.
- Control engineering: PID tuning and adaptive filters (LMS) follow error gradients.
"""
    )
with st.expander("How to use this page"):
    st.markdown(
        r"""
1. Pick $f(x) = x^2$, $x_0 = 1$, $k = 0$ ($h = 1$). The vermillion chord is way steeper than the green
   tangent, because a big nudge averages the slope over a wide stretch of curve. **→ in ML this means** a
   crude slope estimate hands the optimiser the wrong direction or the wrong step size.
2. Lower $k$ to $-4$. The chord is now so close to the tangent that the page stops drawing it (it's hidden
   once $h$ drops to $10^{-3}$ or below). The forward error falls to about $10^{-4}$ and the central one to
   almost 0 (for $x^2$ it's exact; try $\sin x$ to see it around $10^{-9}$). **→ in ML this means** this is a
   **gradient check**: you test a model's slope code against a central difference.
3. Lower $k$ to $-12$. Both errors get *worse*. The change $f(x_0 + h) - f(x_0)$ is now so tiny that the
   computer's rounding takes over. **→ in ML this means** gradient checks use a middling $h$ (about $10^{-5}$),
   never the smallest one you can type.
4. In part 2, set $a = 1$, $c = 5$. The rings become a narrow valley and the path zig-zags, because the slope
   is steep across the valley but gentle along it. **→ in ML this means** one weight's test is on a much bigger
   scale than the other (V next to nA). **Standardise your tests** and the bowl goes round again.
5. Raise **Learning rate** $\eta$ just above the *Stable if* value. The path flies off, because each step
   overshoots the bottom by more than it gains. **→ in ML this means** the training loss explodes (hello, NaN):
   your learning rate is too high.
6. Set $b = 3$ with $a = c = 1$. A saddle warning pops up: the surface keeps going down in one direction, so
   there's no bottom to find. **→ in ML this means** the loss has no best answer in some direction. Real models
   dodge this with a sensible loss or regularisation (m08).
"""
    )

st.subheader("1. Derivative = slope of the tangent")
FUNCS = {
    "x^2": (lambda x: x ** 2, lambda x: 2 * x),
    "sin(x)": (np.sin, np.cos),
    "sigmoid(x)": (lambda x: 1 / (1 + np.exp(-x)), lambda x: np.exp(-x) / (1 + np.exp(-x)) ** 2),
    "x^3 - 2x": (lambda x: x ** 3 - 2 * x, lambda x: 3 * x ** 2 - 2),
}
FUNC_TEX = {"x^2": r"x^2", "sin(x)": r"\sin x", "sigmoid(x)": r"\frac{1}{1+e^{-x}}", "x^3 - 2x": r"x^3 - 2x"}
FUNC_LABEL = {"x^2": "x²", "sin(x)": "sin(x)", "sigmoid(x)": "sigmoid(x) = 1/(1+e⁻ˣ)", "x^3 - 2x": "x³ − 2x"}
DFUNC_TEX = {"x^2": r"2x", "sin(x)": r"\cos x", "sigmoid(x)": r"\frac{e^{-x}}{(1+e^{-x})^2}", "x^3 - 2x": r"3x^2 - 2"}
_chart1, _ctl1, _notes1 = demo_block("02_calculus_gradients_1")
name = _ctl1.selectbox(r"Function $f(x)$", list(FUNCS), format_func=lambda k: FUNC_LABEL[k],
                    help=r"The curve to differentiate. The sigmoid $\frac{1}{1+e^{-x}}$ is the S-curve used in "
                         "logistic regression (m09).")
f, df = FUNCS[name]
c1 = c2 = _ctl1
x0 = c1.slider(r"Point $x_0$", -3.0, 3.0, 1.0, step=0.05,
               help="Where on the curve we measure the slope. The dot and tangent move with it.")
log_h = c2.slider(r"Chord step $h = 10^k$, $k$ =", -12.0, 0.0, -1.0, step=0.5,
                  help=r"Size of the nudge $h$ used by the finite difference. $k = -1$ means $h = 0.1$. "
                       r"Smaller $h$ is more accurate, down to about $k = -8$. Below $k = -9$ the computer's rounding takes over and it gets worse.")
h = 10 ** log_h
fwd = (f(x0 + h) - f(x0)) / h
ctr = (f(x0 + h) - f(x0 - h)) / (2 * h)
exact = float(df(x0))
m1, m2, m3 = st.columns(3)
m1.metric(r"exact $f'(x_0)$", f"{exact:.8f}", help="The true slope from the derivative formula.")
m2.metric("forward difference", f"{fwd:.8f}", f"error {abs(fwd - exact):.1e}", delta_color="off",
          help=r"$\frac{f(x_0+h) - f(x_0)}{h}$. Its error shrinks in proportion to $h$.")
m3.metric("central difference", f"{ctr:.8f}", f"error {abs(ctr - exact):.1e}", delta_color="off",
          help=r"$\frac{f(x_0+h) - f(x_0-h)}{2h}$. Its error shrinks in proportion to $h^2$: much more accurate.")
st.caption(r"What the numbers mean: the error is $|\text{estimate} - \text{exact}|$. $10^{-6}$ or smaller is a good numerical "
           r"derivative; $10^{-2}$ is poor. A gradient check in ML usually wants about $10^{-6}$ relative error.")
err_f, err_c = abs(fwd - exact), abs(ctr - exact)
if log_h > -3:
    st.info(f"$h = {h:.0e}$ is large: the forward difference is off by {err_f:.1e}. Shrink $h$ to see the chord become the tangent.")
elif log_h < -9:
    st.warning(f"$h = {h:.0e}$ is so small that floating-point round-off dominates: the forward error is {err_f:.1e}. "
               r"The best $h$ for a forward difference is about $10^{-8}$, for a central one about $10^{-5}$.")
else:
    st.success(f"Good step size: forward error {err_f:.1e}, central error {err_c:.1e}.")
if err_c > 0 and err_f > 10 * err_c:
    st.info(f"The central difference is {err_f / err_c:.0f}x more accurate than the forward one here.")
C_X0, C_H, C_SL = 0, 1, 2
f0, fh, fmh = float(f(x0)), float(f(x0 + h)), float(f(x0 - h))
S_X0, S_H = sym("x0", "x_0", C_X0), sym("h", "h", C_H)
st.subheader("Live equation")
live_equation(
    rf"f(x) = {FUNC_TEX[name]},\qquad f'({S_X0}) \approx \frac{{f({S_X0}+{S_H}) - f({S_X0})}}{{{S_H}}},\qquad "
    rf"\text{{tangent: }} y = f({S_X0}) + {sym('slope', r"f'(x_0)", C_SL)}\,(x - {S_X0})",
    rf"\frac{{f({val(x0, '.2f', C_X0)}+{val(h, '.1e', C_H)}) - f({val(x0, '.2f', C_X0)})}}{{{val(h, '.1e', C_H)}}}"
    rf" = \frac{{{fh:.8f} - {f0:.8f}}}{{{val(h, '.1e', C_H)}}} = {fwd:.8f},\qquad "
    rf"\frac{{{fh:.8f} - {fmh:.8f}}}{{2\cdot{val(h, '.1e', C_H)}}} = {ctr:.8f}",
    result=rf"f'(x) = {DFUNC_TEX[name]}\ \Rightarrow\ {sym('slope', r"f'(x_0)", C_SL)} = {val(exact, '.8f', C_SL)},"
           rf"\qquad \text{{tangent: }} y = {f0:.4f} + {val(exact, '.4f', C_SL)}\,(x - {val(x0, '.2f', C_X0)})",
    title="Forward / central difference and the tangent drawn below",
)
param_legend([
    (r"x_0", "point where the slope is measured (dot)", f"{x0:.2f}", C_X0),
    (r"h", "finite-difference step (chord, dashed)", rf"10^{{{log_h:g}}} = {h:.1e}", C_H),
    (r"f'(x_0)", "true slope (tangent line and slope triangle)", f"{exact:.4f}", C_SL),
])
st.caption(r"Move **Point** $x_0$ and watch the blue $x_0$ change in the equation and the dot and green tangent move "
           r"in the chart; move $k$ and watch the vermillion $h$ and the chord change.")
xs = np.linspace(-3, 3, 400)
st.markdown(r"**In test terms:** read $x$ as a trim code or a temperature and $f(x)$ as the measured output of one die; "
            r"the tangent slope $f'(x_0)$ is the sensitivity the engineer would quote (e.g. mV per code or ppm/°C).")
fig, ax = new_figure(rf"$f(x) = {FUNC_TEX[name]}$, tangent at $x_0 = {x0:.2f}$", r"$x$", r"$f(x)$")
ax.plot(xs, f(xs), "k", lw=2, label=r"$f(x)$")
ax.plot(xs, f0 + exact * (xs - x0), color=PARAM_COLORS[C_SL], lw=2,
        label=r"tangent: $f(x_0) + f'(x_0)(x - x_0)$")
run = 0.6 if x0 <= 2.3 else -0.6
ax.plot([x0, x0 + run, x0 + run], [f0, f0, f0 + exact * run], ":", color=PARAM_COLORS[C_SL], lw=1.5)
ax.annotate(rf"rise $= f'(x_0)\cdot{abs(run):.1f} = {exact * run:.2f}$", xy=(x0 + run, f0 + exact * run / 2),
            xytext=(6, 0), textcoords="offset points", color=PARAM_COLORS[C_SL], fontsize=9, va="center")
if h > 1e-3:
    ax.plot(xs, f0 + fwd * (xs - x0), "--", color=PARAM_COLORS[C_H], label=rf"chord to $x_0 + h$ (slope ${fwd:.3f}$)")
    ax.plot([x0, x0 + h], [f0, fh], "o", color=PARAM_COLORS[C_H])
    ax.annotate(r"$x_0 + h$", xy=(x0 + h, fh), xytext=(6, -12), textcoords="offset points", color=PARAM_COLORS[C_H])
ax.plot([x0], [f0], "o", color=PARAM_COLORS[C_X0], ms=9)
ax.axvline(x0, color=PARAM_COLORS[C_X0], lw=0.8, ls=":")
ax.annotate(r"$x_0$", xy=(x0, f0), xytext=(-16, 8), textcoords="offset points", color=PARAM_COLORS[C_X0], fontsize=12)
yr = f(xs)
ax.set_ylim(float(yr.min()) - 1, float(yr.max()) + 1)
ax.legend(loc="upper left", fontsize=8)
_chart1.pyplot(fig)
_notes1.caption(r"Reading the chart: black = the function. Green line = the true tangent at the blue dot $x_0$ (its slope "
           r"is $f'(x_0)$, shown by the dotted slope triangle). Vermillion dashed = the chord through $x_0$ and $x_0 + h$. "
           r"Shrink $h$ and the chord swings onto the tangent; once $h \le 10^{-3}$ it's too close to see, so the page stops drawing it. "
           r"Push $h$ below $10^{-9}$ and rounding makes the forward difference worse again.")

st.subheader("2. Gradient field and gradient descent on a 2-D loss")
st.markdown(r"""
**Quick bridge: where this bowl comes from.** Same story as the big picture up top. Your model has two weights,
$w_1$ and $w_2$ (say the weights on two WS tests). Pick any pair, run the model on every training die, square the
gaps between prediction and measured value, average them: that's the loss for that pair. Do it for every pair and
you get this map. **Each spot on the map = how wrong the model is with those two weights.** The slope you take here
is with respect to the *weights*, not the dies.

For a linear model with squared gaps, that map is always a bowl, $f(w_1, w_2) = a\,w_1^2 + b\,w_1 w_2 + c\,w_2^2$.
We've slid the bottom to $(0, 0)$ to keep the sums tidy. The data sets the shape: $a$ is the average of test 1
squared, $c$ the same for test 2, and $b$ grows when the two tests move together. Page 01's three dies give
$a = 0.75$, $b = 1$, $c \approx 1.67$, pretty close to the defaults below. The grey arrows show $-\nabla f$ (downhill),
always square-on to the rings.
""")
_chart2, _ctl2, _notes2 = demo_block("02_calculus_gradients_2")
k1 = k2 = k3 = _ctl2
qa = k1.slider(r"$a$", 0.2, 5.0, 1.0, step=0.1, help=r"Curvature along $w_1$. Bigger $a$: the bowl is steeper in the $w_1$ direction.")
qb = k2.slider(r"$b$ (coupling)", -3.0, 3.0, 1.5, step=0.1,
               help=r"Couples $w_1$ and $w_2$: tilts the bowl diagonally. If $b^2 \ge 4ac$ the bowl turns into a saddle.")
qc = k3.slider(r"$c$", 0.2, 5.0, 2.0, step=0.1, help=r"Curvature along $w_2$. Bigger $c$: the bowl is steeper in the $w_2$ direction.")
l1 = l2 = l3 = _ctl2
lr = l1.slider(r"Learning rate $\eta$", 0.01, 1.0, 0.15, step=0.01,
               help=r"Step size multiplier. Small: slow but safe. Too big ($\eta > 2/\lambda_{max}$): the path diverges.")
steps = l2.slider("Steps", 1, 100, 25, help="How many descent updates to take. More steps: closer to the bottom (if stable).")
start = l3.slider(r"Start $w_1 = -w_2 =$", 0.5, 3.0, 2.5, step=0.1,
                  help=r"Starting point of the path: $w_1 = -\text{start}$, $w_2 = +\text{start}$. Further away = more distance to cover.")
t_probe = _ctl2.slider(r"Show the numbers of step $t$", 0, 99, 0,
                    help=r"Which descent step to write out in full in the live equation (clipped to the last step taken). "
                         "That step is drawn as a thick purple arrow on the chart.")
H = np.array([[2 * qa, qb], [qb, 2 * qc]])
evals = np.linalg.eigvalsh(H)


def loss(w1, w2):
    return qa * w1 ** 2 + qb * w1 * w2 + qc * w2 ** 2


def grad(w):
    return H @ w


w = np.array([-start, start])
path = [w]
for _ in range(steps):
    w = w - lr * grad(w)
    path.append(w)
    if np.abs(w).max() > 1e6:
        break
path = np.array(path)
n1, n2, n3 = st.columns(3)
n1.metric(r"Hessian eigenvalues $\lambda_1, \lambda_2$", f"{evals[0]:.2f}, {evals[1]:.2f}",
          help=r"Curvature along the flattest and steepest directions. Both $> 0$ = a proper bowl.")
n2.metric("Final loss", f"{loss(*path[-1]):.3g}", help=r"Loss at the end of the path. The minimum is $f = 0$ at $(0, 0)$; smaller is better.")
n3.metric(r"Stable if $\eta <$", f"{2 / evals.max():.3f}" if evals.max() > 0 else "n/a",
          help=r"Largest learning rate that still converges: $2/\lambda_{max}$.")
st.caption("What the numbers mean: two positive eigenvalues = a bowl. Their ratio (largest / smallest) is the "
           r"condition number $\lambda_{max}/\lambda_{min}$: near 1 = round bowl, fast descent; large = narrow valley, zig-zag. "
           "Final loss near 0 means descent found the bottom.")
if evals.min() <= 0:
    st.warning("The Hessian has a non-positive eigenvalue: this surface is a saddle or a trough, not a bowl, "
               "so descent can run away.")
else:
    lr_max = 2 / evals.max()
    ratio = evals.max() / evals.min()
    start_loss = loss(-start, start)
    end_loss = loss(*path[-1])
    if lr >= lr_max:
        st.error(f"Learning rate $\\eta = {lr:.2f}$ is above the stability limit $2/\\lambda_{{max}} = {lr_max:.3f}$: every step overshoots and the path diverges.")
    elif lr > 0.8 * lr_max:
        st.warning(f"Learning rate $\\eta = {lr:.2f}$ is close to the limit $2/\\lambda_{{max}} = {lr_max:.3f}$: the path oscillates across the valley.")
    elif start_loss > 0 and end_loss < 1e-3 * start_loss:
        st.success(f"Converged: the loss fell from {start_loss:.3g} to {end_loss:.3g} in {steps} steps.")
    else:
        st.info(f"Still descending: the loss fell from {start_loss:.3g} to {end_loss:.3g}. Add steps or raise the learning rate.")
    if ratio > 10:
        st.info(f"Condition number {ratio:.1f}: the bowl is a narrow valley, so descent zig-zags. "
                "Scaling features to similar ranges fixes this in real models.")
C_A, C_B, C_C, C_STEP, C_ETA = 0, 1, 2, 3, 4
t_eff = int(min(t_probe, len(path) - 2))
w_t, w_n = path[t_eff], path[t_eff + 1]
g_t = grad(w_t)
S_QA, S_QB, S_QC, S_ETA = sym("a", "a", C_A), sym("b", "b", C_B), sym("c", "c", C_C), sym("eta", r"\eta", C_ETA)
st.subheader("Live equation")
live_equation(
    rf"f(\mathbf{{w}}) = {S_QA}\,w_1^2 + {S_QB}\,w_1 w_2 + {S_QC}\,w_2^2,\qquad "
    rf"\nabla f = \begin{{pmatrix}} 2{S_QA} & {S_QB} \\ {S_QB} & 2{S_QC} \end{{pmatrix}}\mathbf{{w}},\qquad "
    rf"\mathbf{{w}}_{{t+1}} = \mathbf{{w}}_t - {S_ETA}\,\nabla f(\mathbf{{w}}_t)",
    rf"f(\mathbf{{w}}) = {val(qa, '.1f', C_A)}\,w_1^2 + {val(qb, '.1f', C_B)}\,w_1 w_2 + {val(qc, '.1f', C_C)}\,w_2^2,\qquad "
    rf"t = {t_eff}:\ \begin{{pmatrix}} {w_n[0]:.4g} \\ {w_n[1]:.4g} \end{{pmatrix}} = "
    rf"\begin{{pmatrix}} {w_t[0]:.4g} \\ {w_t[1]:.4g} \end{{pmatrix}} - {val(lr, '.2f', C_ETA)}"
    rf"\begin{{pmatrix}} {g_t[0]:.4g} \\ {g_t[1]:.4g} \end{{pmatrix}}",
    result=rf"f(\mathbf{{w}}_{{{t_eff}}}) = {loss(*w_t):.4g}\ \rightarrow\ f(\mathbf{{w}}_{{{t_eff + 1}}}) = {loss(*w_n):.4g},"
           rf"\qquad \text{{stable if }} {S_ETA} < \frac{{2}}{{\lambda_{{max}}}} = "
           + (f"{2 / evals.max():.3f}" if evals.max() > 0 else r"\text{n/a}"),
    title="Loss, gradient and one descent step (purple arrow in the chart)",
)
param_legend([
    (r"a", r"curvature along $w_1$ (blue $w_1$ axis tick)", f"{qa:.1f}", C_A),
    (r"b", "coupling that tilts the bowl (vermillion diagonal)", f"{qb:.1f}", C_B),
    (r"c", r"curvature along $w_2$ (green $w_2$ axis tick)", f"{qc:.1f}", C_C),
    (r"\eta", "learning rate: length of each step (orange path)", f"{lr:.2f}", C_ETA),
    (r"\mathbf{w}_t \to \mathbf{w}_{t+1}", "the step written out above (purple arrow)", f"t = {t_eff}", C_STEP),
])
st.caption(r"Move $\eta$ and watch the orange $\eta$ change in the update and the orange path's steps grow or shrink; "
           r"move $a$ or $c$ and the blue/green ticks (where $f = 1$ on each axis) move as the bowl narrows.")
gx, gy = np.meshgrid(np.linspace(-3, 3, 121), np.linspace(-3, 3, 121))
st.markdown(r"**In test terms:** $w_1, w_2$ are two model weights (e.g. the coefficients on two WS parameters), the "
            r"contours are the training error over all dies, and the path is what the fitting software does step by step.")
fig2, ax2 = new_figure(r"Contours of $f(\mathbf{w})$, $-\nabla f$ field, descent path", r"$w_1$", r"$w_2$")
ax2.contour(gx, gy, loss(gx, gy), levels=20, cmap="viridis")
qx, qy = np.meshgrid(np.linspace(-3, 3, 13), np.linspace(-3, 3, 13))
ax2.quiver(qx, qy, -(2 * qa * qx + qb * qy), -(qb * qx + 2 * qc * qy), color="0.45")
ax2.plot(path[:, 0], path[:, 1], "o-", color=PARAM_COLORS[C_ETA], ms=3, label=r"gradient descent (step $\eta\nabla f$)")
pw = np.clip(path, -3, 3)
ax2.annotate("", xy=pw[t_eff + 1], xytext=pw[t_eff], arrowprops=dict(arrowstyle="->", color=PARAM_COLORS[C_STEP], lw=3))
ax2.annotate(rf"$\mathbf{{w}}_{{{t_eff}}}\to\mathbf{{w}}_{{{t_eff + 1}}}$", xy=pw[t_eff], xytext=(8, 8),
             textcoords="offset points", color=PARAM_COLORS[C_STEP])
w1_unit, w2_unit = 1 / np.sqrt(qa), 1 / np.sqrt(qc)
for sgn in (-1, 1):
    if w1_unit <= 3:
        ax2.plot([sgn * w1_unit], [0], "|", color=PARAM_COLORS[C_A], ms=18, mew=3)
    if w2_unit <= 3:
        ax2.plot([0], [sgn * w2_unit], "_", color=PARAM_COLORS[C_C], ms=18, mew=3)
ax2.text(min(w1_unit, 2.9), -0.35, r"$w_1=1/\sqrt{a}$", color=PARAM_COLORS[C_A], fontsize=9, ha="center")
ax2.text(0.1, min(w2_unit, 2.9) + 0.1, r"$w_2=1/\sqrt{c}$", color=PARAM_COLORS[C_C], fontsize=9)
ax2.plot([-3, 3], [3 * np.sign(qb), -3 * np.sign(qb)] if qb != 0 else [0, 0], ":", color=PARAM_COLORS[C_B], lw=1.2,
         label=r"tilt set by $b$")
ax2.set_xlim(-3, 3)
ax2.set_ylim(-3, 3)
ax2.set_aspect("equal")
ax2.legend(loc="upper right", fontsize=8)
_chart2.pyplot(fig2)
_notes2.caption(r"Make $a$ and $c$ very different: the bowl becomes a narrow valley and descent zig-zags. "
           r"Raise $\eta$ above $2/\lambda_{max}$ and it diverges.")
st.markdown(r"**Why there's a speed limit (the Hessian, gently).** The **Hessian** $H = \begin{pmatrix} 2a & b \\ b & 2c \end{pmatrix}$ "
            "is just the bowl's curvature written as a little table. Its eigenvalues are how curved the bowl is along its steepest "
            r"and flattest directions. Descent only settles if each step is small enough for the steepest direction: "
            r"$\eta < 2/\lambda_{max}(H)$, the *Stable if* number above. In ML terms, very different curvatures mean your tests "
            "are on very different scales, which is exactly why you standardise before training.")
st.caption(r"How to read this chart: like a contour map of a valley. Coloured rings = lines of equal loss "
           r"(dark = low, yellow = high). Grey arrows = $-\nabla f$, the downhill direction at each point (longer = steeper). "
           r"Orange dots = the descent path, one dot per step; the purple arrow is step $t$ from the live equation. "
           r"Blue and green ticks mark where $f = 1$ on each axis ($w_1 = 1/\sqrt{a}$, $w_2 = 1/\sqrt{c}$); the dotted "
           r"vermillion diagonal shows which way $b$ tilts the bowl. Good: a short path that ends at the centre $(0, 0)$.")

with st.expander("Key takeaways"):
    st.markdown(
        r"""
- A derivative is a local slope: nudge a knob a bit, see how much the output moves.
- In ML training the knobs are the **weights** and the output is the **loss** (how wrong the model is over all the dies). The data stays put.
- Finite differences estimate it; the central difference is far more accurate, and too small an $h$ hurts.
- The gradient $\nabla f$ points uphill; gradient descent steps the other way ($-\eta\nabla f$) to reduce the loss.
- The Hessian's eigenvalues set the safe learning rate ($\eta < 2/\lambda_{max}$) and the zig-zag (their ratio $\lambda_{max}/\lambda_{min}$).
"""
    )
    st.markdown("**Key formula**")
    st.latex(r"f'(x_0)\approx\frac{f(x_0+h)-f(x_0-h)}{2h},\qquad \mathbf{w}_{t+1}=\mathbf{w}_t-\eta\,\nabla f(\mathbf{w}_t)")
    st.markdown("Where $f'(x_0)$ is the slope at $x_0$, $h$ the small step, $\\mathbf{w}_t$ the parameters "
                "$(w_1, w_2)$ after $t$ steps, $\\eta$ (eta) the learning rate and $\\nabla f$ the gradient (vector of slopes; "
                "here $\\nabla f = H\\mathbf{w}$).")
    st.markdown("**Go deeper:** `modules/b0_foundations/m02_calculus_gradients/lesson.ipynb` "
                "(sections 3, 5, 6 and 8).")
module_nav("m02_calculus_gradients")
