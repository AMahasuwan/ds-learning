"""m08 Ridge / lasso / elastic net explorer: lambda slider, coefficient path, L1 vs L2 constraint picture, CV curve."""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, Ridge, enet_path
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import ws_ft_wide  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
page_header("m08_ridge_lasso_elastic_net", "m08 Ridge / lasso / elastic net explorer")
st.write("Data: dies with 30 wafer-sort parameters (6 circuit blocks x 5 correlated test conditions) and a final-test "
         "gain error. Only vref_mv_c1, vos_uv_c3 and fosc_khz_c2 really matter. Inputs are standardised. "
         "Move $\\alpha$ and watch which coefficients survive, the CV error, and the constraint geometry.")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "With many correlated inputs (30 wafer-sort tests here), plain least squares gets unstable: it gives large, "
        "noisy coefficients and credits the wrong tests. **Regularisation** adds a penalty on the size of the coefficients, "
        "so the model must 'pay' for every coefficient it uses. **$\\alpha$** is the price. **Ridge (L2)** penalises the squares of "
        "the coefficients: it shrinks them all smoothly but never to exactly 0. **Lasso (L1)** penalises their absolute values: "
        "it pushes weak ones to exactly 0, so it also *selects* tests. **Elastic net** mixes the two. **Cross-validation (CV)** "
        "picks $\\alpha$ by testing on data held out from each fit.\n\n"
        "*Analogy:* a test-time budget. Ridge lets every test stay but trims each one's weight; lasso drops whole tests from "
        "the program and keeps only the few that earn their place. With five near-duplicate tests of the same block, lasso "
        "tends to keep just one of them, and not always the one you would have picked.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m08 Ridge / lasso / elastic net", [
        {
            "concept": "Lasso (L1) penalty: exact zeros",
            "formula": r"\min_\beta \tfrac{1}{2n}\lVert y - X\beta\rVert_2^2 + \alpha\lVert\beta\rVert_1",
            "ds_role": "Feature selection",
            "ds_detail": "Keeps a few non-zero coefficients; reused as L1-penalised logistic regression (m09) and as a "
                         "baseline to compare with tree importance (m16) and SHAP (m43).",
            "elec": "Which WS tests drive an FT parametric fail",
            "elec_detail": "Data: one row per die, standardised WS columns, FT value (e.g. gain error) as target. Decision: "
                           "shortlist suspect tests/blocks with sign and size per 1 sd. Pitfall: among near-duplicate "
                           "tests lasso keeps one almost at random; report the whole block and check stability across "
                           "lots and bootstraps.",
        },
        {
            "concept": "Coefficient path and the 1-SE rule",
            "formula": r"\alpha_{1\mathrm{SE}} = \max\{\alpha : \mathrm{CV}(\alpha) \le \mathrm{CV}_{\min} + \mathrm{SE}_{\min}\}",
            "ds_role": "Model selection by cross-validation",
            "ds_detail": "Choose the simplest model whose CV error is within one error bar of the best; reused for every "
                         "tuned model (trees m15-m17, NNs in Block 5).",
            "elec": "Test-list pruning / test-time reduction",
            "elec_detail": "Data: cheap tests as inputs, an expensive measurement as target. Decision: candidate reduced test "
                           "list at $\\alpha_{1\\mathrm{SE}}$ with its prediction error. Pitfall: a test may still be "
                           "needed for defect coverage (opens, shorts, leakage) or ADI0941; a regression is never enough "
                           "alone to remove a test.",
        },
        {
            "concept": "Ridge (L2) penalty: shrink, never zero",
            "formula": r"\hat\beta_{\mathrm{ridge}} = (X^\top X + \alpha I)^{-1} X^\top y",
            "ds_role": "Regularisation for stable prediction",
            "ds_detail": "Stabilises fits with correlated or more-features-than-rows data; the same L2 idea is weight decay "
                         "in neural networks (Block 5) and the prior in Bayesian regression (Block 4).",
            "elec": "Wafer yield from PCM / e-test",
            "elec_detail": "Data: one row per wafer, tens of correlated PCM parameters, often fewer wafers than parameters. "
                           "Decision: early yield estimate before probe. Pitfall: wafers of one lot are alike; split CV by "
                           "lot. Same role stabilises ADC/DAC calibration with many correlated basis terms (too large "
                           "$\\alpha$ leaves systematic INL) and burn-in drift models with few stressed units.",
        },
        {
            "concept": "Elastic net mix $\\rho$",
            "formula": r"\alpha\left(\rho\lVert\beta\rVert_1 + \tfrac{1-\rho}{2}\lVert\beta\rVert_2^2\right)",
            "ds_role": "Grouped selection of correlated features",
            "ds_detail": "Lets correlated features enter together with shared weight instead of lasso's arbitrary pick.",
            "elec": "Multi-temperature prediction",
            "elec_detail": "Data: room-temperature WS blocks measured at several conditions, hot/cold FT target. Decision: a "
                           "block-level driver list (e.g. $\\rho = 0.3$). Pitfall: standardisation mean and sd must come "
                           "from training lots only.",
        },
    ])
    st.markdown(r"""
#### Try it on your own data
1. From your STDF → parquet table (one row per die), take all WS parametric columns and a continuous FT target; drop columns that are mostly missing or constant, and fill the remaining gaps with the training-lot median.
2. Standardise every column with the training lots' mean and sd (lasso / ridge penalties are unfair across unscaled units).
3. Fit `LassoCV` or `ElasticNetCV` with group-aware folds (`GroupKFold` on lot ID) so $\alpha$ is chosen on unseen lots.
4. Look at the coefficient path, the tests kept at the 1-SE $\alpha$, the held-out-lot error, and whether the same tests are kept when you refit on different lot subsets.
#### When NOT to use it
- The target is pass/fail: use L1- or L2-penalised logistic regression (m09 Logistic regression).
- Strongly nonlinear effects or interactions between tests: use trees and boosting (m15 Decision trees, m16 Random forest, m17 Gradient boosting).
- You need confidence intervals or p-values on the coefficients: lasso does not give valid ones; fit plain OLS on a small, chosen set of tests (m07 Linear regression), or summarise correlated blocks first with PCA (m22 PCA).
""")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(r"""
- Feature selection: genomics (the few genes out of thousands linked to a disease).
- Regularisation: finance credit/return models with many correlated indicators; marketing and web demand or click models with hundreds of features.
""")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. **Lasso, correlation inside a block $= 0$, $\\log_{10}\\alpha = -1$.** Look at the 'Non-zero coefficients' and 'True drivers "
        "kept' metrics: lasso keeps the three real drivers and very few decoys, because uncorrelated inputs are easy to tell apart.\n"
        "2. **Lasso, raise correlation to 0.99.** In the table at the bottom, lasso often keeps a sibling (e.g. vref_mv_c2) "
        "instead of the true vref_mv_c1: the twins carry the same information, so it picks one almost at random.\n"
        "3. **Switch to elastic net, $\\rho$ (l1_ratio) $= 0.3$** (correlation still 0.99). More members of each block enter together with "
        "smaller, shared coefficients: the L2 part spreads weight over correlated twins.\n"
        "4. **Switch to ridge.** On the coefficient path no line ever reaches exactly 0, and 'Non-zero coefficients' stays at $30/30$.\n"
        "5. **Lasso, move $\\log_{10}\\alpha$ from $-3$ to $+1$** and watch the left plot (read it left to right: $\\alpha$ falls along the x axis). "
        "At large $\\alpha$ all coefficients are 0; on the right plot the CV error is high at both ends and lowest in between (green line).\n"
        "6. **$n = 40$.** The CV curve gets noisy with wide error bars: the 1-SE rule (choose the largest $\\alpha$ within one error bar of the minimum) becomes important.")

_chart1, _ctl1, _notes1 = demo_block("08_ridge_lasso_1")
c1 = c2 = c3 = _ctl1
model = c1.radio("Penalty", ["lasso (L1)", "elastic net", "ridge (L2)"], index=0,
                 help="Type of penalty. Lasso sets weak coefficients to exactly 0 (selects tests). Ridge shrinks all "
                      "of them but keeps every test. Elastic net is a mix, controlled by $\\rho$ (l1_ratio).")
l1_ratio = c1.slider(r"$\rho$ = l1_ratio (elastic net only)", 0.05, 1.0, 0.5, step=0.05,
                     help="Share of the penalty that is L1 (lasso-like). $\\rho = 1$: pure lasso; $\\rho$ near 0: nearly ridge. Lower "
                          "values let correlated tests enter as a group.")
log_alpha = c2.slider(r"$\log_{10}\alpha$ (penalty strength)", -3.0, 1.0, -1.0, step=0.1,
                      help="Penalty strength on a log scale ($-1$ means $\\alpha = 0.1$). Higher = stronger shrinkage, fewer "
                           "non-zero coefficients, simpler model, but eventually underfits. Lower = close to plain least squares.")
within_r = c2.slider("Correlation inside a block", 0.0, 0.99, 0.92, step=0.01,
                     help="How strongly the 5 test conditions of one circuit block agree with each other. Near 1 = "
                          "near-duplicate tests, which makes it hard for any method to tell which one really matters.")
n = c3.slider(r"Number of dies $n$", 40, 600, 240, step=20,
              help="How many dies are in the data set. More dies = more stable coefficients and a smoother CV curve.")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Random-number seed. Change it to simulate a new set of dies with the same settings.")
alpha = 10 ** log_alpha

df = ws_ft_wide(n=int(n), within_r=float(within_r), seed=int(seed))
cols = [c for c in df.columns if c not in ("lot", "ft_gain_err_ppm")]
X = StandardScaler().fit_transform(df[cols].to_numpy())
y = df["ft_gain_err_ppm"].to_numpy()
yc = y - y.mean()
truth = ["vref_mv_c1", "vos_uv_c3", "fosc_khz_c2"]
rho = {"lasso (L1)": 1.0, "elastic net": float(l1_ratio), "ridge (L2)": 0.0}[model]


def make(a):
    # ridge expressed on the same scale as Lasso/ElasticNet: Ridge(alpha = n * a) == ElasticNet(a, l1_ratio=0)
    if rho == 0.0:
        return Ridge(alpha=len(y) * a)
    if rho == 1.0:
        return Lasso(alpha=a, max_iter=20000)
    return ElasticNet(alpha=a, l1_ratio=rho, max_iter=20000)


fit = make(alpha).fit(X, y)
coef = fit.coef_
kf = KFold(5, shuffle=True, random_state=0)
grid = np.logspace(-3, 1, 30)
cv_mse = []
for a in grid:
    errs = []
    for tr, te in kf.split(X):
        m = make(a).fit(X[tr], y[tr])
        errs.append(np.mean((y[te] - m.predict(X[te])) ** 2))
    cv_mse.append((np.mean(errs), np.std(errs, ddof=1) / np.sqrt(len(errs))))
cv_mse = np.array(cv_mse)

m1, m2, m3, m4 = st.columns(4)
m1.metric(r"$\alpha$", f"{alpha:.4g}", help="The penalty strength you chose: $\\alpha = 10^{\\text{slider}}$.")
m2.metric("Non-zero coefficients", f"{int(np.sum(np.abs(coef) > 1e-10))}/{len(cols)}",
          help="How many of the 30 tests the model still uses. Ideal here is 3; ridge always shows 30.")
m3.metric("True drivers kept", f"{sum(abs(coef[cols.index(c)]) > 1e-10 for c in truth)}/3",
          help="How many of the 3 real drivers (vref_mv_c1, vos_uv_c3, fosc_khz_c2) have a non-zero coefficient. $3/3$ is the goal.")
m4.metric("Train RMSE (ppm)", f"{np.sqrt(np.mean((y - fit.predict(X)) ** 2)):.3f}",
          help="Typical error on the data used for fitting, $\\sqrt{\\tfrac{1}{n}\\sum_i (y_i - \\hat y_i)^2}$. The noise floor is 1.5 ppm; much lower means overfitting, much higher means too much shrinkage.")
st.caption(r"Metrics: a good setting keeps $3/3$ true drivers with few other non-zero coefficients, and has a CV error close to the noise floor ($1.5^2 = 2.25\ \mathrm{ppm}^2$).")
nz = int(np.sum(np.abs(coef) > 1e-10))
kept = sum(abs(coef[cols.index(c)]) > 1e-10 for c in truth)
i_best = int(np.argmin(cv_mse[:, 0]))
cv_here = float(np.interp(log_alpha, np.log10(grid), cv_mse[:, 0]))
if cv_here > 1.5 * cv_mse[i_best, 0]:
    side = "too strong (underfitting: real effects are shrunk away)" if alpha > grid[i_best] else "too weak (overfitting: noise gets fitted)"
    st.warning(rf"CV error at your $\alpha$ is about ${cv_here:.2f}\ \mathrm{{ppm}}^2$, {cv_here / cv_mse[i_best, 0]:.1f}x the best "
               rf"(${cv_mse[i_best, 0]:.2f}$ at $\alpha = {grid[i_best]:.3g}$). The penalty is {side}.")
else:
    st.success(rf"CV error at your $\alpha$ (${cv_here:.2f}\ \mathrm{{ppm}}^2$) is within 1.5x of the best "
               rf"(${cv_mse[i_best, 0]:.2f}$ at $\alpha = {grid[i_best]:.3g}$).")
if rho > 0 and kept == 3 and nz <= 5:
    st.success(f"The model keeps all 3 true drivers and only {nz - 3} decoy(s): a clean selection.")
elif rho > 0 and kept < 3:
    st.info(f"Only {kept} of the 3 true drivers are kept. With correlation {within_r:.2f}, a sibling test may have taken "
            "its place; check the table at the bottom.")
elif rho > 0:
    st.info(f"{nz - kept} decoy tests are still in the model. Raise $\\alpha$ to prune them (watch the CV error).")
else:
    st.info("Ridge never sets a coefficient to exactly 0, so it does not select tests; it only shrinks them.")

# Live equation: the objective the solver minimised, evaluated at the fitted coefficients.
# Ridge(alpha = n * a) minimises RSS + n*a*sum(b^2), which is 2n times the elastic-net objective with rho = 0,
# so the same formula (with rho = 0) applies to all three penalties.
n_dies = len(y)
resid = y - fit.predict(X)
rss = float(np.sum(resid ** 2))
data_term = rss / (2 * n_dies)
l1_norm = float(np.sum(np.abs(coef)))
l2_sq = float(np.sum(coef ** 2))
pen_term = alpha * (rho * l1_norm + (1 - rho) / 2 * l2_sq)
A_, R_ = sym("alpha", r"\alpha", 0), sym("rho", r"\rho", 1)
st.subheader("Live equation")
live_equation(
    symbolic=rf"J(\beta) = \frac{{1}}{{2n}}\sum_{{i=1}}^{{n}}\left(y_i - \hat y_i\right)^2 + {A_}\left({R_}\sum_j |\beta_j| "
             rf"+ \frac{{1-{R_}}}{{2}}\sum_j \beta_j^2\right)",
    substituted=rf"J = \frac{{{rss:.1f}}}{{2\cdot {n_dies}}} + {val(alpha, '.4g', 0)}\left({val(rho, '.2f', 1)}\cdot {l1_norm:.3f} "
                rf"+ \frac{{1-{val(rho, '.2f', 1)}}}{{2}}\cdot {l2_sq:.3f}\right)",
    result=rf"J = {data_term:.4f} + {pen_term:.4f} = {data_term + pen_term:.4f}",
    title=r"Penalised loss $J(\beta)$ minimised by the fit (data-fit term + penalty), evaluated at the fitted coefficients",
)
b_true = [float(coef[cols.index(c)]) for c in truth]
x_names = [r"x_{\text{vref1}}", r"x_{\text{vos3}}", r"x_{\text{fosc2}}"]
n_other = int(np.sum(np.abs(coef) > 1e-10)) - sum(abs(b) > 1e-10 for b in b_true)
live_equation(
    symbolic=rf"\hat y = \beta_0 + {sym('b1', r'\beta_{vref1}', 2)}\,{x_names[0]} + {sym('b2', r'\beta_{vos3}', 3)}\,{x_names[1]} "
             rf"+ {sym('b3', r'\beta_{fosc2}', 4)}\,{x_names[2]} + \sum_{{\text{{other }} j}} \beta_j x_j",
    substituted=rf"\hat y = {fit.intercept_:.2f} + {val(b_true[0], '.3f', 2)}\,{x_names[0]} + {val(b_true[1], '.3f', 3)}\,{x_names[1]} "
                rf"+ {val(b_true[2], '.3f', 4)}\,{x_names[2]} + (\text{{{n_other} other non-zero terms}})",
    result=rf"\text{{true slopes: }} +3.0,\ -2.0,\ +1.5 \quad(\text{{shrunk towards 0 by }} {A_})",
    title=r"Fitted model at your $\alpha$ (standardised inputs, ppm per 1 sd)",
)
param_legend([
    (r"\alpha", "penalty strength (slider); blue dashed line on both charts", f"{alpha:.4g}", 0),
    (r"\rho", "L1 share of the penalty (1 = lasso, 0 = ridge)", f"{rho:.2f}", 1),
    (r"\beta_{vref1}", "coefficient of vref_mv_c1 (true +3.0)", f"{b_true[0]:.3f}", 2),
    (r"\beta_{vos3}", "coefficient of vos_uv_c3 (true -2.0)", f"{b_true[1]:.3f}", 3),
    (r"\beta_{fosc2}", "coefficient of fosc_khz_c2 (true +1.5)", f"{b_true[2]:.3f}", 4),
])
st.caption(r"Move the $\log_{10}\alpha$ slider and watch the blue $\alpha$ term and the coloured $\beta$ values change in "
           r"the equations, and the blue $\alpha$ line slide along the coefficient path and CV curve below.")

st.markdown(r"*In test terms:* each line on the left chart is the weight of one of the 30 WS tests in a model of FT gain "
            r"error, traced as the penalty $\alpha$ changes; the right chart is the error of that model on held-out dies, so "
            r"you can see which tests survive at the $\alpha$ you would actually use.")
use_style()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
path_alphas = np.logspace(-3, 1, 60)
if rho == 0.0:
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    path = np.array([Vt.T @ (d / (d ** 2 + len(y) * a) * (U.T @ yc)) for a in path_alphas])
else:
    _, cp, _ = enet_path(X, yc, l1_ratio=rho, alphas=path_alphas[::-1], max_iter=20000)
    path = cp.T[::-1]
beta_tex = [r"\beta_{vref1}", r"\beta_{vos3}", r"\beta_{fosc2}"]
for j, c in enumerate(cols):
    if c in truth:
        k = truth.index(c)
        kw = dict(lw=2.2, color=PARAM_COLORS[2 + k], label=rf"${beta_tex[k]}$ ({c})")
    else:
        kw = dict(lw=0.7, color="grey", alpha=0.6)
    axes[0].plot(path_alphas, path[:, j], **kw)
for k, b in enumerate(b_true):
    axes[0].plot(alpha, b, "o", color=PARAM_COLORS[2 + k], ms=7, zorder=5)
    axes[0].annotate(rf"${beta_tex[k]} = {b:.2f}$", (alpha, b), xytext=(6, 4), textcoords="offset points",
                     color=PARAM_COLORS[2 + k], fontsize=8)
axes[0].axvline(alpha, color=PARAM_COLORS[0], ls="--", label=rf"$\alpha = {alpha:.3g}$")
axes[0].set(xscale="log", xlabel=r"$\alpha$ (log scale)", ylabel=r"coefficient $\hat\beta_j$ (per 1 sd)",
            title=rf"{model} coefficient path, $\rho = {rho:.2f}$")
axes[0].invert_xaxis()
axes[0].legend(fontsize=7)
axes[1].errorbar(grid, cv_mse[:, 0], yerr=cv_mse[:, 1], capsize=2, label=r"5-fold CV MSE $\pm 1$ SE")
i_min = int(np.argmin(cv_mse[:, 0]))
axes[1].axvline(grid[i_min], color="C2", ls=":", label=rf"CV minimum $\alpha = {grid[i_min]:.3g}$")
axes[1].axvline(alpha, color=PARAM_COLORS[0], ls="--", label=rf"your $\alpha = {alpha:.3g}$")
axes[1].plot(alpha, cv_here, "o", color=PARAM_COLORS[0], ms=7)
axes[1].axhline(1.5 ** 2, color="k", ls=":", lw=1, label=r"noise floor $1.5^2$")
axes[1].set(xscale="log", xlabel=r"$\alpha$ (log scale)", ylabel=r"CV MSE ($\mathrm{ppm}^2$)", title="cross-validation curve")
axes[1].legend(fontsize=7)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption(r"How to read these charts. Left: the coefficient path. x = $\alpha$ on a log scale, reversed so the penalty gets "
           r"weaker from left to right; y = coefficient $\hat\beta_j$ of each test (per 1 standard deviation). Coloured thick lines are "
           r"the 3 true drivers (same colours as $\beta_{vref1}$, $\beta_{vos3}$, $\beta_{fosc2}$ in the live equation), grey lines "
           r"the 27 decoys; the blue dashed line is your $\alpha$ and the dots on it are the fitted values. Good: at your $\alpha$ the "
           r"coloured lines are clearly away from 0 and the grey ones are at or near 0. Right: 5-fold CV error vs $\alpha$ with $\pm 1$ "
           r"standard-error bars; the green dotted line marks the minimum, the black dotted line the noise floor. Error is high "
           r"at large $\alpha$ (everything shrunk) and can rise again at tiny $\alpha$ (noise fitted).")

st.subheader("L1 vs L2 constraint picture (two correlated inputs)")
st.markdown(r"RSS contours (ellipses) around the OLS solution; the penalised solution is where the smallest ellipse touches "
            r"the constraint region. The budget $t$ shrinks as $\alpha$ grows. The diamond's corners lie on the axes, so the L1 "
            r"solution often has one coefficient exactly 0.")
_chart2, _ctl2, _notes2 = demo_block("08_ridge_lasso_2")
corr2 = _ctl2.slider(r"Correlation $r$ of the two inputs", -0.9, 0.9, 0.6, step=0.05,
                  help="Correlation between the two toy inputs with coefficients $b_1$ and $b_2$. It tilts and stretches the error ellipses. "
                       "$r = 0$: round-ish ellipses; $r$ near $\\pm 1$: long thin ellipses. The budget $t$ comes from the $\\alpha$ slider above.")
b_ols = np.array([1.5, 0.4])
A = np.array([[1.0, corr2], [corr2, 1.0]])
budget = float(np.clip(1.2 / (1 + 3 * alpha), 0.05, 1.9))


def solve2(kind):
    best, best_v = None, np.inf
    th = np.linspace(0, 2 * np.pi, 3601)
    if kind == "L2":
        cand = budget * np.column_stack([np.cos(th), np.sin(th)])
    else:
        s = np.linspace(-1, 1, 1801)
        cand = budget * np.vstack([np.column_stack([s, 1 - np.abs(s)]), np.column_stack([s, -(1 - np.abs(s))])])
    inside = (np.sqrt(b_ols @ b_ols) <= budget) if kind == "L2" else (np.abs(b_ols).sum() <= budget)
    if inside:
        return b_ols
    v = np.einsum("ij,jk,ik->i", cand - b_ols, A, cand - b_ols)
    best = cand[int(np.argmin(v))]
    return best


g1, g2 = np.meshgrid(np.linspace(-2, 2.5, 250), np.linspace(-2, 2.5, 250))
D1, D2 = g1 - b_ols[0], g2 - b_ols[1]
rss = A[0, 0] * D1 ** 2 + 2 * A[0, 1] * D1 * D2 + A[1, 1] * D2 ** 2
sol_l2, sol_l1 = solve2("L2"), solve2("L1")
raw_t = 1.2 / (1 + 3 * alpha)
T_ = sym("t", "t", 5)
st.markdown("**Live equation (constraint picture)**")
live_equation(
    symbolic=rf"{T_} = \operatorname{{clip}}\!\left(\frac{{1.2}}{{1 + 3{A_}}},\ 0.05,\ 1.9\right)",
    substituted=rf"{T_} = \operatorname{{clip}}\!\left(\frac{{1.2}}{{1 + 3\cdot {val(alpha, '.4g', 0)}}},\ 0.05,\ 1.9\right)"
                rf" = \operatorname{{clip}}({raw_t:.3f})",
    result=rf"{T_} = {val(budget, '.3f', 5)}",
    title=r"Budget $t$ (size of the allowed region) set by $\alpha$",
)
B1, B2 = sym("b1", r"\hat b_1", 6), sym("b2", r"\hat b_2", 6)
live_equation(
    symbolic=rf"\text{{L1: }} |{B1}| + |{B2}| \le {T_} \qquad \text{{L2: }} \sqrt{{{B1}^2 + {B2}^2}} \le {T_}",
    substituted=rf"\text{{L1: }} |{val(sol_l1[0], '.3f', 6)}| + |{val(sol_l1[1], '.3f', 6)}| = {np.abs(sol_l1).sum():.3f} \le {val(budget, '.3f', 5)}"
                rf"\qquad \text{{L2: }} \sqrt{{{val(sol_l2[0], '.3f', 6)}^2 + {val(sol_l2[1], '.3f', 6)}^2}} = {np.hypot(*sol_l2):.3f} \le {val(budget, '.3f', 5)}",
    result=rf"\text{{OLS }} (b_1, b_2) = (1.5,\ 0.4):\ |b_1|+|b_2| = 1.900,\ \sqrt{{b_1^2+b_2^2}} = {np.hypot(*b_ols):.3f}",
    title="Constraint met by each penalised solution (on the boundary unless OLS already fits inside)",
)
param_legend([
    (r"\alpha", "penalty strength (slider above)", f"{alpha:.4g}", 0),
    ("t", "budget: size of the circle / diamond (outline on the chart)", f"{budget:.3f}", 5),
    (r"(\hat b_1, \hat b_2)", "penalised solution: L1 (right chart)", f"({sol_l1[0]:.3f},\\ {sol_l1[1]:.3f})", 6),
    (r"(\hat b_1, \hat b_2)", "penalised solution: L2 (left chart)", f"({sol_l2[0]:.3f},\\ {sol_l2[1]:.3f})", 6),
])
st.caption(r"Move the $\log_{10}\alpha$ slider and watch the cyan budget $t$ shrink in the equation and the circle / diamond "
           r"outline shrink in the chart, pulling the gold solution $(\hat b_1, \hat b_2)$ towards the origin.")
fig2, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, kind in zip(axs, ["L2", "L1"]):
    sol = sol_l2 if kind == "L2" else sol_l1
    lev = (sol - b_ols) @ A @ (sol - b_ols)
    ax.contour(g1, g2, rss, levels=[0.05, 0.3, 1, 2, 4], colors="grey", linewidths=0.7)
    if lev > 0:
        ax.contour(g1, g2, rss, levels=[lev], colors="C1", linewidths=2)
    th = np.linspace(0, 2 * np.pi, 300)
    if kind == "L2":
        ax.fill(budget * np.cos(th), budget * np.sin(th), alpha=0.25, color=PARAM_COLORS[5],
                ec=PARAM_COLORS[5], lw=2)
        norm_txt = rf"$\sqrt{{\hat b_1^2+\hat b_2^2}} = {np.hypot(*sol):.2f}$"
    else:
        ax.fill([budget, 0, -budget, 0], [0, budget, 0, -budget], alpha=0.25, color=PARAM_COLORS[5],
                ec=PARAM_COLORS[5], lw=2)
        norm_txt = rf"$|\hat b_1|+|\hat b_2| = {np.abs(sol).sum():.2f}$"
    ax.annotate("", xy=(budget, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="<->", color=PARAM_COLORS[5], lw=1.5))
    ax.annotate(rf"$t = {budget:.2f}$", (budget / 2, 0), xytext=(0, -14), textcoords="offset points",
                ha="center", color=PARAM_COLORS[5], fontsize=10)
    ax.plot(*b_ols, "k*", ms=12, label=r"OLS $(b_1, b_2)$")
    ax.plot(*sol, "o", color=PARAM_COLORS[6], ms=9, label=r"solution $(\hat b_1, \hat b_2)$")
    ax.annotate(rf"$(\hat b_1,\hat b_2) = ({sol[0]:.2f},\ {sol[1]:.2f})$" + "\n" + norm_txt, sol, xytext=(10, 18),
                textcoords="offset points", color=PARAM_COLORS[6], fontsize=9)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set(aspect="equal", title=rf"{kind} ball, budget $t = {budget:.2f}$", xlabel=r"$b_1$", ylabel=r"$b_2$")
    ax.legend(fontsize=8, loc="lower left")
plt.tight_layout()
_chart2.pyplot(fig2)
plt.close(fig2)
_notes2.caption(r"How to read this chart: axes are the two coefficients $b_1$ and $b_2$. Black star = the unpenalised (OLS) answer. "
           r"Grey ellipses = equal-error contours around it. Cyan shape = the allowed region (circle $\sqrt{b_1^2+b_2^2} \le t$ "
           r"for L2, diamond $|b_1|+|b_2| \le t$ for L1) of size $t$. Gold dot = the penalised answer $(\hat b_1, \hat b_2)$, where "
           r"the orange ellipse first touches the shape. If the gold dot sits on an axis, one coefficient is exactly 0: this "
           r"happens often for the diamond (L1), rarely for the circle (L2).")
if np.min(np.abs(sol_l1)) < 1e-3:
    st.info(rf"At budget $t = {budget:.2f}$ the L1 solution $(\hat b_1, \hat b_2) = ({sol_l1[0]:.3f},\ {sol_l1[1]:.3f})$ sits "
            "on a corner of the diamond: one coefficient is exactly 0. This is how lasso selects variables.")
else:
    st.info(rf"At budget $t = {budget:.2f}$ the L1 solution $(\hat b_1, \hat b_2) = ({sol_l1[0]:.3f},\ {sol_l1[1]:.3f})$ has "
            r"both coefficients non-zero. Raise $\alpha$ (smaller budget) to push it onto a corner.")

st.subheader(r"Coefficients at your $\alpha$ (standardised units)")
tab = pd.DataFrame({"coef": coef, "true driver": [c in truth for c in cols]}, index=cols)
st.dataframe(tab[tab["coef"].abs() > 1e-10].style.format({"coef": "{:.4f}"}))
st.caption("How to read this table: only tests with a non-zero coefficient are listed. coef = change in FT gain error (ppm) "
           "for a 1-standard-deviation change in that test. 'true driver' = True for the 3 tests that really drive the "
           "result. The true slopes are +3.0 (vref_mv_c1), -2.0 (vos_uv_c3) and +1.5 (fosc_khz_c2); penalised estimates "
           "are smaller than these because of shrinkage.")
st.info("Things to try: lasso with block correlation 0.99 (it keeps one member of each block, often not c1); the same "
        "with elastic net $\\rho = 0.3$ (whole blocks enter together); ridge (nothing is ever exactly 0); small $n = 40$ (CV curve "
        "gets noisy, the 1-SE rule matters); correlation 0 (lasso finds exactly the three drivers).")
with st.expander("Key takeaways", expanded=False):
    st.markdown(
        "- Regularisation trades a little bias for much less variance: smaller, more stable coefficients.\n"
        "- Ridge (L2) shrinks every coefficient but never to 0; lasso (L1) sets weak ones exactly to 0 and so selects variables.\n"
        "- With highly correlated tests, lasso picks one of the group somewhat arbitrarily; elastic net keeps the group together.\n"
        "- Choose $\\alpha$ by cross-validation, not by train error; the 1-SE rule gives a simpler model at almost the same error.\n"
        "- Always standardise inputs first: the penalty treats every coefficient equally, so units must be comparable.")
    st.markdown(r"**Key formula** (elastic net, as fitted here; $\rho = 1$ is lasso, $\rho = 0$ is ridge):")
    st.latex(r"\hat\beta = \arg\min_\beta \; \frac{1}{2n}\sum_{i=1}^{n}\left(y_i - \beta_0 - x_i^\top\beta\right)^2 "
             r"+ \alpha\left(\rho \sum_j |\beta_j| + \frac{1-\rho}{2}\sum_j \beta_j^2\right)")
    st.markdown(
        "- $y_i$: FT gain error of die $i$; $x_i$: its 30 standardised wafer-sort readings; $n$: number of dies.\n"
        "- $\\beta_0$: intercept (not penalised); $\\beta_j$: coefficient of test $j$.\n"
        "- $\\alpha$: penalty strength (the $\\log_{10}\\alpha$ slider); $\\rho$: l1_ratio, the L1 share of the penalty.\n"
        "- $\\hat y_i = \\beta_0 + x_i^\\top\\beta$: the fitted value of die $i$. Ridge is fitted as `Ridge(alpha` $= n\\alpha$`)`, "
        "which minimises $2n$ times this objective with $\\rho = 0$, so it gives the same $\\hat\\beta$.\n"
        "- $\\sum_j |\\beta_j|$: the L1 (lasso) penalty; $\\sum_j \\beta_j^2$: the L2 (ridge) penalty.")
    st.markdown("**Go deeper:** `modules/b1_linear/m08_ridge_lasso_elastic_net/lesson.ipynb`")
module_nav("m08_ridge_lasso_elastic_net")
