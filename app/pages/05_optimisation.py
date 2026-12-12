"""m05 page: gradient descent, momentum, RMSProp and Adam on 2-D loss surfaces."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.live_eq import PARAM_COLORS, color, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.ui import demo_block, step_card  # noqa: E402

# Cheat-sheet diagrams for "The big picture", rendered by scripts/make_m05_bigpicture.py.
BP_ASSETS = (Path(__file__).resolve().parents[2] / "modules" / "b0_foundations"
             / "m05_optimisation_gradient_descent" / "assets")


def _bp_figure(key: str, name: str, width: int, caption: str) -> None:
    """One cheat-sheet diagram directly under the text it explains (left edge aligned with it), caption below.
    ``width`` is the PNG width / 1.5 so every diagram shows its text at the same size; it shrinks to fit narrow screens."""
    with st.container(key=f"dsl_chart_{key}"):
        st.image(str(BP_ASSETS / name), width=width)
    st.caption(caption)


page_header("m05_optimisation_gradient_descent", "m05 Optimisation: watch the optimiser walk")
st.markdown("Page 02 showed you the loss bowl and one way down it. This page is about walking down it *well*: "
            "how big your steps should be, why some bowls are a pain, and the smarter steppers real ML uses.")

with st.expander("The big picture", expanded=True):
    st.markdown(
        r"""
**At a glance**, the whole story in four steps:
1. **Training = rolling downhill on the loss surface** (the same bowl you built from 3 dies on page 02).
2. **The learning rate is your step size**: too small and you crawl, too big and you blow up.
3. **Stretched valleys make plain steps zig-zag** (that stretch is the condition number $\kappa$).
4. **Momentum and Adam take smarter steps**, which is why every neural net uses them.
"""
    )
    with step_card("Training = rolling downhill on the loss surface.", 1):
        st.markdown(
            r"""
Remember page 02's three dies? Pick two weights, run the model on all three dies, square the misses,
average them: that's the loss for that pair. Do it for every pair and you get a map, the loss surface.
Weights 1 and 2 give a loss of 3.75; the bottom sits at weights 3 and 0.5 with loss 0.
**Training is just walking from wherever you start to the bottom of that map**, one step at a time.
The thing doing the walking is called the **optimiser**.
"""
        )
        _bp_figure("bp1", "m05_bp1_roll.png", 760,
                   "Page 02's 3-die loss map. Start at weights (1, 2), 25 downhill steps, end at the green star (3, 0.5).")
    with step_card("The learning rate is your step size.", 2):
        st.markdown(
            r"""
Each step goes "downhill slope times the learning rate $\eta$" (eta). Tiny $\eta$: safe, but you're
still nowhere near the bottom after 5 steps. Just right: you're basically there. Too big: every step jumps
right over the bottom and lands *higher* up the other side, so it gets worse and worse. Every bowl has a
hard speed limit, and it's set by the steepest direction (page 02's "Stable if" number, $2/\lambda_{max}$).
"""
        )
        _bp_figure("bp2", "m05_bp2_step_size.png", 1080,
                   "Bowl loss = w²/2, start w = 2, 5 steps each. 0.1 reaches 1.18, 0.8 reaches 0.00, 2.1 swings out to -3.22.")
    with step_card("Stretched valleys make plain steps zig-zag.", 3):
        st.markdown(
            r"""
Here's the annoying bit. If the bowl is much steeper one way than the other, the steep direction sets the
speed limit, and the flat direction is stuck crawling at that tiny step. Meanwhile the steep direction
bounces side to side. How stretched the bowl is gets one number, $\kappa$ (kappa), the **condition number**:
steepest curvature over flattest. Yep, the same condition number as page 01, where it was the stretched
ellipse (biggest stretch over smallest). $\kappa = 1$ is a round bowl. On this page's bowl, $\kappa = 20$
means 20x steeper in $w_2$ than in $w_1$, and the speed limit drops to $\eta < 2/\kappa = 0.1$.
"""
        )
        _bp_figure("bp3", "m05_bp3_valley.png", 1000,
                   "Same start (-1.5, 1.5). Left: kappa 1, 5 steps, done. Right: kappa 20, 30 steps at 0.0891, still zig-zagging in.")
    with step_card("Momentum and Adam take smarter steps.", 4):
        st.markdown(
            r"""
**Momentum** keeps a running "velocity": each step is part of the last step plus a fresh push downhill.
The side-to-side bounces cancel out, the downhill pushes add up, so it picks up speed along the flat valley.
**Adam** adds a second trick: it scales each weight's step by how steep that weight has been lately, so
steep and flat directions get similar step sizes. That's why Adam is the default for neural nets.
"""
        )
        _bp_figure("bp4", "m05_bp4_momentum.png", 1040,
                   "Kappa 20 bowl, eta = 0.0316. Loss stays under 0.01 from step 22 with momentum (beta 0.7), step 74 without.")
    st.markdown(
        r"""
A few names you'll see on the page, no stress:
- **Optimiser**: the rule that turns "here's the slope" into "here's my next step". Gradient descent is the plainest one.
- **Learning rate** $\eta$: how big each step is. Shown on a log slider: $-1$ means $\eta = 0.1$, $-2$ means $0.01$.
- **Condition number** $\kappa$: how stretched the bowl is. Big $\kappa$ usually means your tests are on very different scales.
- **Momentum** $\beta$ (beta): how much of the last step you keep. **RMSProp** and **Adam**: per-weight step sizes.
- **Rosenbrock** and **double well**: two made-up tricky surfaces, a curved valley and a two-valley landscape.
"""
    )
with st.expander("What is this?", expanded=False):
    st.markdown(
        r"""
Short version: one demo, three loss surfaces and four optimisers. You pick a start point, a learning rate
and (for momentum and Adam) a $\beta$, and watch the path on the map plus the loss after every step.

**Where these maps come from.** On page 02 the map came from real (well, three) dies. Here the three
surfaces are made-up formulas, so you can see the classic troubles cleanly. In real ML, each spot on
the map is still "run the model with these weights over all training dies and score the misses":
- **Bowl**: a simple model (linear or logistic regression) whose tests are on different scales.
- **Rosenbrock valley**: weights that depend strongly on each other, giving a curved, narrow valley.
- **Double well**: a model with more than one decent answer (neural nets). Where you start decides where you end.

The optimiser can't see the map. It only feels the slope under its feet, like walking down a foggy hill.

**From ML to the bench (same words).** An ATE trim loop is an optimiser. The *weight* is the trim code,
the *loss* is the measured error, and the *learning rate* is the loop gain: how far you move the code per
bit of measured error. Too low a gain and you burn test time on loads of steps. Too high and the code
oscillates or runs away. That's exactly the left chart below.
"""
    )
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m05 Optimisation & gradient descent", [
        {
            "concept": "Gradient-descent step with learning rate $\\eta$",
            "formula": r"w_{k+1} = w_k - \eta\,\nabla L(w_k)",
            "ds_role": "Model fitting (optimisation)",
            "ds_detail": "Trains logistic regression (m09), GLMs (m10) and every neural network (Block 5) by minimising the loss.",
            "elec": "Train a WS → FT fail predictor",
            "elec_detail": "Data: one row per die, e.g. 300 WS parametric columns and an FT pass/fail label; minimise cross-entropy. Decision: stop when the loss curve flattens. *Pitfall:* mixed units (V, nA) give an ill-conditioned bowl (large $\\kappa$) - standardise first.",
        },
        {
            "concept": "Learning rate as loop gain: too small is slow, too large oscillates",
            "formula": r"\eta < \frac{2}{\lambda_{\max}}",
            "ds_role": "Step-size / convergence tuning",
            "ds_detail": "Choosing $\\eta$, schedules and early stopping in every iterative fit (m09, Block 5 learning-rate schedules).",
            "elec": "Iterative trim loop on the ATE",
            "elec_detail": "Reference, oscillator or DAC-gain trim: measure error, move the code, repeat; $\\eta$ is the loop gain. Output: code burned into OTP/eFuse. *Pitfall:* noisy measurements make a noisy gradient - average or reduce $\\eta$ near the end.",
        },
        {
            "concept": "Momentum / Adam on curved valleys (Rosenbrock) and local minima (double well)",
            "formula": r"v_{k+1} = \beta v_k - \eta\,\nabla L(w_k),\quad w_{k+1} = w_k + v_{k+1}",
            "ds_role": "Nonlinear model fitting",
            "ds_detail": "Adam is the default optimiser for neural nets (Block 5) and for nonlinear least-squares / likelihood fits (m04 MLE).",
            "elec": "Device-model extraction and nonlinear ADC/DAC correction",
            "elec_detail": "Fit diode $I_S$, $n$, $R_S$ or MOSFET parameters to I-V curves (one row per bias point per device), or nonlinear INL-correction coefficients per part. *Pitfall:* bad start values land in a wrong local minimum - use physical first guesses and several starts; scale coefficients of very different size.",
        },
        {
            "concept": "Minimising a negative log-likelihood on correlated parameters",
            "formula": r"\hat\theta = \arg\min_\theta\ -\ell(\theta)",
            "ds_role": "Model fitting (optimisation)",
            "ds_detail": "The MLE of m04 is solved numerically here; same machinery as m09/m10.",
            "elec": "Reliability lifetime models",
            "elec_detail": "Fit Weibull shape/scale or Arrhenius $E_a$ to HTOL/burn-in failure times; output $E_a$, characteristic life, FIT at use conditions. *Pitfall:* $E_a$ and $\\ln A$ are strongly correlated (long thin valley) - reparameterise and check convergence.",
        },
    ])
    st.markdown(r"""
#### Try it on your own data
1. From your STDF → parquet table (one row per die), pick 2-5 WS parametric columns and the FT pass/fail column; drop dies with missing values in those columns.
2. Split by **lot** (e.g. train on most lots, hold out one or two whole lots) so the model is checked on dies it never saw.
3. Standardise each column using the train lots' mean and sd only, then write your own GD loop for logistic regression: $w_{k+1} = w_k - \eta\,\nabla L(w_k)$.
4. Plot loss vs step for a few values of $\eta$, with and without standardising; compare your final $w$ and held-out loss to scikit-learn's `LogisticRegression`.
#### When NOT to use it
- When a closed-form answer exists, as in ordinary least squares: solve it directly (m07 Linear regression).
- For small, smooth, convex problems use a library solver (L-BFGS, Newton, Levenberg-Marquardt in scipy / scikit-learn) instead of tuning $\eta$ by hand.
- When the objective is not differentiable (counts, rules, tree splits), e.g. test-limit tuning that trades overkill vs escapes: use grid/line search, a smooth surrogate (m09), or tree models (m15, m17).
""")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(r"""
- Model fitting: image, speech and language models are trained with Adam on millions of weights (m31, m32).
- Optimisation: finance portfolio weights; logistics route and inventory optimisation.
- Nonlinear fitting: drug dose-response and pharmacokinetic models in medicine.
""")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"""
1. Pick **Ill-conditioned bowl**, **Gradient descent**, $\kappa = 20$, and set $\log_{10}\eta$ to $-1.05$
   ($\eta \approx 0.089$, just under the limit $2/\kappa = 0.1$; at exactly $-1.0$ you sit *on* the limit and it
   never settles). The path zig-zags across the narrow direction. Now nudge it to $-0.9$ ($\eta \approx 0.126$):
   the path flies off and the red "Diverged" box pops up. **→ in ML this means** the learning rate has a hard
   ceiling set by the steepest direction. Go over it and your training loss blows up (hello, NaN).
2. Same bowl, slide $\kappa$ down to 1. The rings turn into circles and the path heads straight for the star.
   **→ in ML this means** a big $\kappa$ usually comes from tests on very different scales (V next to nA).
   **Standardise your tests** and $\kappa$ drops towards 1, so training gets quick.
3. Back to $\kappa = 20$. Switch Optimiser to **Momentum**, set $\beta = 0.7$ and $\log_{10}\eta = -1.5$
   ($\eta \approx 0.032$). The loss stays under 0.01 from step 22; plain gradient descent at the same $\eta$ needs
   until step 74. Try $\beta = 0.9$ too: too much memory and it swings around the minimum for ages.
   **→ in ML this means** momentum is why real optimisers (SGD with momentum, Adam) beat plain gradient descent.
4. Pick **Rosenbrock valley**, Gradient descent, $\log_{10}\eta = -2$, 100 steps. It gets into the curved
   valley and then crawls (loss still about 1.2 at the end). Raise $\log_{10}\eta$ to $-1.4$: it diverges. Now switch to
   **Adam** with $\log_{10}\eta = -0.7$ ($\eta \approx 0.2$): it survives that big step and ends at a loss of about 0.01.
   **→ in ML this means** Adam is the default for neural nets because it sizes the step for each weight separately.
5. Pick **Double well + saddle**, start $w_1 = -1.5$, then start $w_1 = +0.5$. You land in a different well each
   time. **→ in ML this means** the answer depends on the starting weights (initialisation). Try a few starts and
   compare their losses on held-out lots.
6. Move **Inspect step $k$** and watch one update written out with the real numbers, plus the matching point and
   arrows on the left chart. **→ in ML this means** that's exactly one turn of a training loop: work out the
   gradient, update the weights.
"""
    )


def bowl_factory(kappa):
    A = np.diag([1.0, float(kappa)])
    return (lambda w: 0.5 * w @ A @ w), (lambda w: A @ w), ((-5, 5), (-3, 3)), np.array([0.0, 0.0])


def rosenbrock():
    f = lambda w: (1 - w[0]) ** 2 + 10 * (w[1] - w[0] ** 2) ** 2
    g = lambda w: np.array([-2 * (1 - w[0]) - 40 * w[0] * (w[1] - w[0] ** 2), 20 * (w[1] - w[0] ** 2)])
    return f, g, ((-2, 2), (-1, 3)), np.array([1.0, 1.0])


def saddle_wells():
    f = lambda w: w[0] ** 4 - 3 * w[0] ** 2 + 0.5 * w[0] + w[1] ** 2
    g = lambda w: np.array([4 * w[0] ** 3 - 6 * w[0] + 0.5, 2 * w[1]])
    return f, g, ((-2.2, 2.2), (-2, 2)), None


_chart1, _ctl1, _notes1 = demo_block("05_optimisation_1")
col1 = col2 = _ctl1
surface = col1.selectbox("Loss surface", ["Ill-conditioned bowl", "Rosenbrock valley (non-convex)", "Double well + saddle"],
                         help="The landscape to walk on. Bowl: one minimum, but much steeper in $w_2$ than in $w_1$. "
                              "Rosenbrock: a curved, narrow valley (minimum at $(1, 1)$). Double well: two valleys "
                              "separated by a ridge, so the start point decides where you end.")
kappa = col1.slider(r"Condition number of the bowl $\kappa$", 1.0, 50.0, 20.0, step=1.0,
                    disabled=surface != "Ill-conditioned bowl",
                    help=r"How many times steeper the bowl is in $w_2$ than in $w_1$. $\kappa = 1$: round bowl (easy). "
                         r"Higher: long narrow valley, plain GD must use a small $\eta < 2/\kappa$ and then crawls along $w_1$.")
method = col1.selectbox("Optimiser", ["Gradient descent", "Momentum", "RMSProp", "Adam"],
                        help=r"Gradient descent: $\Delta w = -\eta\,\nabla L(w)$. Momentum: adds a running velocity $v$. "
                             r"RMSProp: divides each direction by its recent typical slope size $\sqrt{s}$. Adam: momentum + RMSProp.")
log_lr = col2.slider(r"$\log_{10}\eta$ (learning rate $\eta$)", -3.0, 0.5, -1.2, step=0.05,
                     help=r"Step size on a log scale: $-1$ means $\eta = 0.1$, $-2$ means $\eta = 0.01$. Higher = bigger "
                          "steps, faster but can oscillate or diverge. Lower = safe but slow.")
beta = col2.slider(r"Momentum $\beta$ (Momentum, and Adam's $\beta_1$)", 0.0, 0.99, 0.9, step=0.01,
                   help=r"How much of the previous velocity is kept each step (Momentum and Adam only). $\beta = 0$: no memory. "
                        r"$\beta \to 1$: long memory, smooths zig-zags but can overshoot and swing around the minimum.")
n_steps = col2.slider("Number of steps", 10, 500, 100, step=10,
                      help="How many updates the optimiser is allowed. More steps = more chance to reach the minimum.")
c3 = c4 = _ctl1
x0 = c3.slider(r"Start $w_1$", -2.0, 2.0, -1.5, step=0.1,
               help=r"Starting value $w_1^{(0)}$ of the first parameter (the red dot). Matters most on the double well.")
y0 = c4.slider(r"Start $w_2$", -1.0, 2.5, 1.5, step=0.1,
               help=r"Starting value $w_2^{(0)}$ of the second parameter (the red dot).")
lr = 10 ** log_lr
C_ETA, C_GRAD, C_BETA, C_KAPPA, C_WK, C_WNEXT = 0, 1, 2, 3, 4, 5

if surface == "Ill-conditioned bowl":
    f, g, (xlim, ylim), w_star = bowl_factory(kappa)
    st.caption(rf"Stable limit for plain GD: $\eta < 2/\lambda_{{\max}} = 2/\kappa = {2 / kappa:.4f}$. "
               rf"Current $\eta = {lr:.4f}$.")
elif surface.startswith("Rosenbrock"):
    f, g, (xlim, ylim), w_star = rosenbrock()
else:
    f, g, (xlim, ylim), w_star = saddle_wells()


def run(theta0):
    theta = np.array(theta0, dtype=float)
    v = np.zeros(2); s = np.zeros(2); m = np.zeros(2)
    path = [theta.copy()]
    rec = []                                   # per-step numbers for the live-equation panel
    for k in range(1, n_steps + 1):
        grad = g(theta)
        r = {"grad": grad.copy(), "v_old": v.copy(), "s_old": s.copy(), "m_old": m.copy()}
        if method == "Gradient descent":
            theta = theta - lr * grad
        elif method == "Momentum":
            v = beta * v - lr * grad
            theta = theta + v
        elif method == "RMSProp":
            s = 0.9 * s + 0.1 * grad ** 2
            theta = theta - lr * grad / (np.sqrt(s) + 1e-8)
        else:
            m = beta * m + (1 - beta) * grad
            s = 0.999 * s + 0.001 * grad ** 2
            r["m_hat"] = m / (1 - beta ** k)
            r["s_hat"] = s / (1 - 0.999 ** k)
            theta = theta - lr * r["m_hat"] / (np.sqrt(r["s_hat"]) + 1e-8)
        r.update(v=v.copy(), s=s.copy(), m=m.copy())
        rec.append(r)
        path.append(theta.copy())
        if not np.all(np.isfinite(theta)) or np.abs(theta).max() > 1e6:
            break
    return np.array(path), rec


with np.errstate(all="ignore"):
    path, rec = run([x0, y0])
losses = np.array([f(w) for w in path])

st.subheader("Live equation: one optimiser step with the real numbers")
k_last = len(rec) - 1
k = _ctl1.slider(r"Inspect step $k$ (which update to write out)", 0, max(k_last, 1), 0,
              help=r"Picks one update $w_k \to w_{k+1}$ of the run above. The panel below plugs in the numbers of that "
                   "step, and the left chart marks the same point and arrows in the same colours.")
k = int(min(k, k_last))
r = rec[k]
wk, wn, grad = path[k], path[k + 1], r["grad"]


def vec(v, idx=None, fmt=".3g"):
    """Coloured 2-vector as a LaTeX column."""
    return sym("vec", r"\begin{pmatrix}" + val(v[0], fmt) + r"\\" + val(v[1], fmt) + r"\end{pmatrix}", idx)


eta_s, beta_s, kap_s = sym("eta", r"\eta", C_ETA), sym("beta", r"\beta", C_BETA), sym("kappa", r"\kappa", C_KAPPA)
wk_s, wn_s, gr_s = sym("wk", "w_k", C_WK), sym("wn", "w_{k+1}", C_WNEXT), sym("g", r"\nabla L(w_k)", C_GRAD)
a1, a2 = val(wk[0], ".3g", C_WK), val(wk[1], ".3g", C_WK)
with np.errstate(all="ignore"):
    L_k = float(f(wk))
if surface == "Ill-conditioned bowl":
    loss_sym = rf"L(w) = \tfrac12\left(w_1^2 + {kap_s}\,w_2^2\right)"
    loss_sub = rf"L({wk_s}) = \tfrac12\left({a1}^2 + {val(kappa, '.0f', C_KAPPA)}\cdot{a2}^2\right)"
elif surface.startswith("Rosenbrock"):
    loss_sym = r"L(w) = (1 - w_1)^2 + 10\,(w_2 - w_1^2)^2"
    loss_sub = rf"L({wk_s}) = (1 - {a1})^2 + 10\,({a2} - {a1}^2)^2"
else:
    loss_sym = r"L(w) = w_1^4 - 3\,w_1^2 + 0.5\,w_1 + w_2^2"
    loss_sub = rf"L({wk_s}) = {a1}^4 - 3\cdot{a1}^2 + 0.5\cdot{a1} + {a2}^2"
loss_res = rf"L({wk_s}) = {val(L_k, '.4g')},\qquad {gr_s} = {vec(grad, C_GRAD)}"
if method == "Gradient descent":
    upd_sym = rf"{wn_s} = {wk_s} - {eta_s}\,{gr_s}"
    upd_sub = rf"{vec(wn, C_WNEXT)} = {vec(wk, C_WK)} - {val(lr, '.4g', C_ETA)}\,{vec(grad, C_GRAD)}"
    upd_res = None
elif method == "Momentum":
    upd_sym = rf"v_{{k+1}} = {beta_s}\,v_k - {eta_s}\,{gr_s},\qquad {wn_s} = {wk_s} + v_{{k+1}}"
    upd_sub = (rf"v_{{k+1}} = {val(beta, '.2f', C_BETA)}\,{vec(r['v_old'])} - {val(lr, '.4g', C_ETA)}\,"
               rf"{vec(grad, C_GRAD)} = {vec(r['v'])}")
    upd_res = rf"{vec(wn, C_WNEXT)} = {vec(wk, C_WK)} + {vec(r['v'])}"
elif method == "RMSProp":
    upd_sym = (rf"s_{{k+1}} = 0.9\,s_k + 0.1\,\left({gr_s}\right)^2,\qquad {wn_s} = {wk_s} - {eta_s}\,"
               rf"\frac{{{gr_s}}}{{\sqrt{{s_{{k+1}}}} + \varepsilon}}")
    upd_sub = rf"s_{{k+1}} = 0.9\,{vec(r['s_old'])} + 0.1\,{vec(grad, C_GRAD)}^2 = {vec(r['s'])}"
    upd_res = (rf"{vec(wn, C_WNEXT)} = {vec(wk, C_WK)} - {val(lr, '.4g', C_ETA)}\,"
               rf"\frac{{{vec(grad, C_GRAD)}}}{{\sqrt{{{vec(r['s'])}}} + \varepsilon}}")
else:
    upd_sym = (rf"m_{{k+1}} = {beta_s}\,m_k + (1 - {beta_s})\,{gr_s},\quad \hat m = \frac{{m_{{k+1}}}}{{1 - {beta_s}^{{k+1}}}},"
               rf"\quad \hat s = \frac{{s_{{k+1}}}}{{1 - 0.999^{{k+1}}}},\quad {wn_s} = {wk_s} - {eta_s}\,"
               rf"\frac{{\hat m}}{{\sqrt{{\hat s}} + \varepsilon}}")
    upd_sub = (rf"m_{{k+1}} = {val(beta, '.2f', C_BETA)}\,{vec(r['m_old'])} + {val(1 - beta, '.2f', C_BETA)}\,"
               rf"{vec(grad, C_GRAD)} = {vec(r['m'])},\quad \hat m = {vec(r['m_hat'])},\quad \hat s = {vec(r['s_hat'])}")
    upd_res = (rf"{vec(wn, C_WNEXT)} = {vec(wk, C_WK)} - {val(lr, '.4g', C_ETA)}\,"
               rf"\frac{{{vec(r['m_hat'])}}}{{\sqrt{{{vec(r['s_hat'])}}} + \varepsilon}}")
eq1, eq2 = st.columns([2, 3])
with eq1:
    live_equation(loss_sym, loss_sub, loss_res, title=rf"Loss surface at step $k = {k}$")
with eq2:
    live_equation(upd_sym, upd_sub, upd_res,
                  title=rf"{method} update at step $k = {k}$ (vectors are $(w_1, w_2)$; operations are element by element)")
legend = [(r"\eta", "learning rate (sets the step length)", val(lr, ".4g"), C_ETA),
          (r"\nabla L(w_k)", "gradient: local uphill slope at the current point", vec(grad), C_GRAD)]
if method in ("Momentum", "Adam"):
    legend.append((r"\beta", "share of the old velocity / gradient average kept", val(beta, ".2f"), C_BETA))
if surface == "Ill-conditioned bowl":
    legend.append((r"\kappa", "how much steeper the bowl is in the second direction than in the first", val(kappa, ".0f"), C_KAPPA))
legend += [("w_k", "parameters before the step", vec(wk), C_WK),
           ("w_{k+1}", "parameters after the step", vec(wn), C_WNEXT)]
if method in ("RMSProp", "Adam"):
    legend.append((r"\varepsilon", "tiny number that avoids dividing by 0", r"10^{-8}", 7))
param_legend(legend)
st.caption(r"Move the $\eta$ slider and watch the blue $\eta$ term change in the equation and the blue step arrow "
           r"from $w_k$ to $w_{k+1}$ grow or shrink in the left chart; move 'Inspect step $k$' to walk the coloured point along the path.")

st.markdown(r"*In test terms:* the left map is the training error of a model (e.g. a WS → FT fail predictor) over two of its "
            r"coefficients $w_1$, $w_2$; each dot on the path is one training step, and the right plot is the error after each "
            r"step, the same loss-vs-step curve you watch in a training log.")
use_style()
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
gx, gy = np.meshgrid(np.linspace(*xlim, 160), np.linspace(*ylim, 160))
gz = np.array([[f(np.array([a, b])) for a, b in zip(ra, rb)] for ra, rb in zip(gx, gy)])
cont_kw = dict(colors=color(C_KAPPA)) if surface == "Ill-conditioned bowl" else dict(cmap="Greys")
axes[0].contour(gx, gy, gz - gz.min() + 1e-3, levels=np.logspace(-3, np.log10(gz.max() - gz.min() + 1e-3), 20),
                linewidths=0.7, alpha=0.8, **cont_kw)
f_ref = min(gz.min(), np.nanmin(losses))
diverged = (not np.all(np.isfinite(path[-1]))) or np.abs(path[-1]).max() > 1e3 or (losses[-1] - f_ref) > 10 * (losses[0] - f_ref) + 1e-9
shown = path[np.all(np.abs(path) < 50, axis=1)]
axes[0].plot(shown[:, 0], shown[:, 1], marker=".", ms=3, color="C1", lw=1, alpha=0.6)
axes[0].plot(x0, y0, "o", color="C3", label=r"start $w^{(0)}$")
if w_star is not None:
    axes[0].plot(*w_star, "*", color="C2", ms=12, label=r"minimum $w^*$")
if np.all(np.isfinite(wk)) and np.abs(wk).max() < 50:
    axes[0].plot(*wk, "o", color=color(C_WK), ms=9, mec="k", label=r"$w_k$", zorder=5)
    span = 0.12 * (xlim[1] - xlim[0])
    gnorm = float(np.linalg.norm(grad))
    if np.isfinite(gnorm) and gnorm > 0:
        tip = wk - span * grad / gnorm
        axes[0].annotate("", xy=tip, xytext=wk, arrowprops=dict(arrowstyle="->", color=color(C_GRAD), lw=2))
        axes[0].annotate(r"$-\nabla L(w_k)$", xy=tip, color=color(C_GRAD), fontsize=10)
    if method == "Momentum" and np.linalg.norm(r["v_old"]) > 0:
        bv = beta * r["v_old"]
        axes[0].annotate("", xy=wk + bv, xytext=wk, arrowprops=dict(arrowstyle="->", color=color(C_BETA), lw=2))
        axes[0].annotate(r"$\beta v_k$", xy=wk + bv, color=color(C_BETA), fontsize=10)
    if np.all(np.isfinite(wn)) and np.abs(wn).max() < 50:
        axes[0].annotate("", xy=wn, xytext=wk, arrowprops=dict(arrowstyle="->", color=color(C_ETA), lw=2.5))
        axes[0].plot(*wn, "s", color=color(C_WNEXT), ms=8, mec="k", label=r"$w_{k+1}$", zorder=5)
        axes[0].annotate(r"step ($\propto\eta$)", xy=(wk + wn) / 2, color=color(C_ETA), fontsize=9,
                         xytext=(6, -12), textcoords="offset points")
axes[0].set_xlim(*xlim); axes[0].set_ylim(*ylim); axes[0].set_title(rf"{method}, $\eta = {lr:.4f}$")
axes[0].set_xlabel(r"$w_1$"); axes[0].set_ylabel(r"$w_2$"); axes[0].legend(fontsize=8)
finite = losses[np.isfinite(losses)]
f_star = f(w_star) if w_star is not None else 0
axes[1].semilogy(np.maximum(finite - f_star + 1e-12, 1e-12))
if np.isfinite(L_k):
    axes[1].axvline(k, color=color(C_WK), ls="--", lw=1)
    axes[1].plot(k, max(L_k - f_star + 1e-12, 1e-12), "o", color=color(C_WK), ms=8, mec="k", label=rf"$L(w_k)$, $k = {k}$")
    axes[1].legend(fontsize=8)
axes[1].set_title(r"loss $L(w_k) - L^*$ vs step $k$"); axes[1].set_xlabel(r"step $k$"); axes[1].set_ylabel(r"$L(w_k) - L^*$ (log)")
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart. Left: a contour map of the loss, like a height map; each ring is one "
           "loss level and the minimum sits inside the innermost ring (green star when known; purple rings on the bowl are "
           r"stretched by $\kappa$). The orange dotted line "
           r"is the path, starting at the red dot. The orange dot is $w_k$, the blue arrow the step to $w_{k+1}$ (sky square), "
           r"the vermillion arrow the downhill direction $-\nabla L(w_k)$. Good: a short, smooth path to the star. Bad: zig-zags across the "
           r"valley, or a path that leaves the map. Right: distance from the best loss $L^*$ vs step, on a log axis. "
           "Good: a steadily falling line (a straight downward line means steady, geometric convergence). "
           "Bad: flat (stuck or crawling) or rising (diverging).")
c1, c2, c3 = st.columns(3)
c1.metric(r"Final loss $L(w_{\text{final}})$", f"{losses[-1]:.3e}" if np.isfinite(losses[-1]) else "inf",
          help="Loss at the last step. Lower is better. The true minimum is 0 for the bowl and Rosenbrock.")
c2.metric(r"Final $w = (w_1, w_2)$", f"({path[-1][0]:.3g}, {path[-1][1]:.3g})",
          help="Where the optimiser stopped. Compare with the minimum: $(0, 0)$ for the bowl, $(1, 1)$ for Rosenbrock.")
c3.metric("Steps run", f"{len(path) - 1}",
          help="Steps actually taken. Fewer than requested means the run was stopped because it blew up.")
st.caption("Metrics: final loss near 0 and final $w$ near the star mean the run converged; 'inf' or huge numbers mean it diverged.")
if surface == "Ill-conditioned bowl" and method == "Gradient descent":
    ratio_lr = lr / (2 / kappa)
    if ratio_lr >= 1:
        st.info(rf"Your $\eta$ is {ratio_lr:.2f}x the stability limit $2/\kappa = {2 / kappa:.4f}$. Plain GD cannot be "
                "stable here: each step overshoots the steep $w_2$ direction by more than it corrects.")
    elif ratio_lr > 0.7:
        st.info(rf"Your $\eta$ is {ratio_lr:.2f}x the stability limit $2/\kappa$: stable, but close to the edge, so expect zig-zags in $w_2$.")
    else:
        st.info(rf"Your $\eta$ is only {ratio_lr:.2f}x the stability limit $2/\kappa$: safe, but progress along the flat $w_1$ direction "
                r"is slow. Try raising $\eta$, or use Momentum or Adam.")
if surface.startswith("Double well") and np.all(np.isfinite(path[-1])):
    side = "left (deeper)" if path[-1][0] < 0 else "right (shallower)"
    st.info(f"The path ended in the {side} well at $w_1 = {path[-1][0]:.2f}$. Move 'Start $w_1$' across 0 to land in the other well.")
if diverged:
    st.error("Diverged: the learning rate is too large for the steepest direction. Divide it by 3 to 10.")
elif len(path) > 3 and np.mean(np.sign(np.diff(path[-10:, 1])) [:-1] * np.sign(np.diff(path[-10:, 1]))[1:] < 0) > 0.5:
    st.warning("Oscillating across the valley: converging (maybe) but zig-zagging. Try momentum or a smaller $\\eta$.")
else:
    st.success("Converging. Is it fast? Compare the number of steps with another optimiser.")

with st.expander("What to try (the short version)"):
    st.markdown(
        "The full walk-through is in **How to use this page** up top. The 30-second version:\n"
        "- Bowl, GD: put $\\eta$ just under, then just over, $2/\\kappa$. Zig-zag, then boom.\n"
        "- Bowl, $\\kappa = 1$ vs $\\kappa = 50$: that's why you standardise your tests.\n"
        "- Momentum on the bowl: the zig-zags cancel and the downhill pushes add up.\n"
        "- Rosenbrock: plain GD crawls or blows up; Adam copes with a much bigger $\\eta$.\n"
        "- Double well: move start $w_1$ from $-1.5$ to $+0.5$ and you end in the other well.")
with st.expander("Key takeaways", expanded=False):
    st.markdown(
        "- The learning rate is the most important knob: too small is slow, too large oscillates and then diverges.\n"
        "- For plain gradient descent on a bowl, the steepest direction sets the limit: $\\eta < 2/\\lambda_{\\max}$ (largest curvature).\n"
        "- Badly scaled inputs make a narrow valley (large $\\kappa$); standardising features makes it rounder and easier.\n"
        "- Momentum cancels zig-zags; RMSProp and Adam give each direction its own step size, which helps on curved valleys.\n"
        "- On non-convex losses the result depends on the starting point; a converged run is not proof of the global minimum.")
    st.markdown("**Key formula** (plain gradient descent, and momentum):")
    st.latex(r"w_{k+1} = w_k - \eta\,\nabla L(w_k) \qquad v_{k+1} = \beta v_k - \eta\,\nabla L(w_k),\quad w_{k+1} = w_k + v_{k+1}")
    st.markdown(
        "- $w_k$: the parameters $(w_1, w_2)$ after step $k$.\n"
        "- $\\eta$: the learning rate (step size).\n"
        "- $\\nabla L(w_k)$: the gradient, the slope of the loss in each direction at the current point.\n"
        "- $v_k$: the velocity (running sum of past steps); $\\beta$: how much of it is kept each step.\n"
        "- For the bowl $L = \\tfrac12 w^\\top A w$ with $A = \\mathrm{diag}(1, \\kappa)$, GD is stable only when $\\eta < 2/\\kappa$.")
    st.markdown("**Go deeper:** `modules/b0_foundations/m05_optimisation_gradient_descent/lesson.ipynb`")
module_nav("m05_optimisation_gradient_descent")
