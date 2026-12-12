"""Generate the m47 capstone notebooks (linear & probabilistic models): lesson, assignment, solution.
Run: conda run -n ds_learning python scripts/make_m47.py
Idempotent: overwrites the three notebooks in modules/b7_capstones/m47_capstone_linear_probabilistic/.
The shared problem lives in dslearn/capstone.py (imported, never edited). Running the lesson saves every
m47 model with save_result to modules/b7_capstones/results/; the assignment saves to a temporary registry.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b7_capstones" / "m47_capstone_linear_probabilistic"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP = r'''
import os
import tempfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, SplineTransformer, StandardScaler
from dslearn import capstone as C
from dslearn.grader import check, check_array, check_function, set_module
from dslearn.plotting import use_style
MID = "m47_capstone_linear_probabilistic"
set_module(MID)
use_style()
warnings.filterwarnings("ignore", message=".*groups parameter is ignored.*")
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.precision", 4)
F = list(C.WS_TESTS)                      # the 19 WS tests: no nuisance columns, no leak trap
IDX = {c: i for i, c in enumerate(F)}
PRE_NAMES = F + ["miss_gain_db", "miss_psrr_db", "miss_inl_lsb"]
ENG_NAMES = PRE_NAMES + ["vth_n^2", "vth_p^2", "leak*rcont", "AND hinge"]
def physics_features(Z):
    """Z = output of C.make_preprocessor(F) (scaled WS tests in F order, then missing flags).
    Appends the ring terms z_n^2, z_p^2, the product leak*rcont and the AND hinge (leak > 1)*(rcont > 0.5)."""
    Z = np.asarray(Z, float)
    n, p = Z[:, IDX["vth_n_mv"]], Z[:, IDX["vth_p_mv"]]
    l, r = Z[:, IDX["ileak_vdd_na"]], Z[:, IDX["rcont_ohm"]]
    return np.c_[Z, n ** 2, p ** 2, l * r, np.maximum(l - 1.0, 0) * np.maximum(r - 0.5, 0)]
def lot_bootstrap(y, p, t, lots, wafers, n_boot=500, seed=0):
    """Two-stage lot bootstrap: draw the lots with replacement, then the wafers of each drawn lot with
    replacement. Returns arrays (AP, cost at the fixed threshold t), one value per replicate."""
    rng = np.random.default_rng(seed)
    y, p, lots, wafers = (np.asarray(a) for a in (y, p, lots, wafers))
    ulots = np.unique(lots)
    groups = {l: [np.flatnonzero(wafers == w) for w in np.unique(wafers[lots == l])] for l in ulots}
    aps, costs = [], []
    for _ in range(n_boot):
        idx = []
        for l in rng.choice(ulots, len(ulots), replace=True):
            ws = groups[l]
            idx += [ws[k] for k in rng.integers(0, len(ws), len(ws))]
        idx = np.concatenate(idx)
        yy, pp = y[idx], p[idx]
        aps.append(average_precision_score(yy, pp) if 0 < yy.sum() < len(yy) else np.nan)
        rej = pp >= t
        costs.append(C.COST_ESCAPE * np.sum(~rej & (yy == 1)) + C.COST_OVERKILL * np.sum(rej & (yy == 0)))
    return np.array(aps), np.array(costs, float)
class LaplaceLogit(ClassifierMixin, BaseEstimator):
    """Bayesian logistic regression, Laplace approximation (m26): prior w ~ N(0, prior_sd^2 I) on the slopes
    (flat on the intercept), Newton steps to the MAP, posterior N(w_MAP, H^-1), predictive probability with
    the probit approximation sigma(mu / sqrt(1 + pi s^2 / 8))."""
    def __init__(self, prior_sd=1.0, n_iter=50):
        self.prior_sd = prior_sd
        self.n_iter = n_iter
    def _hess(self, A, w, prec):
        q = 1 / (1 + np.exp(-A @ w))
        return q, (A * (q * (1 - q))[:, None]).T @ A + np.diag(prec)
    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), np.asarray(X, float)]
        y = np.asarray(y, float)
        prec = np.r_[0.0, np.full(A.shape[1] - 1, 1 / self.prior_sd ** 2)]
        w = np.zeros(A.shape[1])
        for _ in range(self.n_iter):
            q, H = self._hess(A, w, prec)
            step = np.linalg.solve(H, A.T @ (y - q) - prec * w)
            w = w + step
            if np.abs(step).max() < 1e-10:
                break
        self.w_ = w
        self.cov_ = np.linalg.inv(self._hess(A, w, prec)[1])
        self.classes_ = np.array([0, 1])
        return self
    def predict_proba(self, X):
        A = np.c_[np.ones(len(X)), np.asarray(X, float)]
        mu = A @ self.w_
        s2 = np.einsum("ij,jk,ik->i", A, self.cov_, A)
        q = 1 / (1 + np.exp(-mu / np.sqrt(1 + np.pi * s2 / 8)))
        return np.c_[1 - q, q]
    def decision_function(self, X):
        q = self.predict_proba(X)[:, 1]
        return np.log(q) - np.log1p(-q)
tr, va = C.get_train(), C.get_val()
C.assert_no_test_lots(tr)
C.assert_no_test_lots(va)
ytr, yv = tr[C.TARGET].to_numpy(), va[C.TARGET].to_numpy()
def lot_cv(model, cols=F):
    """Lot-CV AP of a pipeline on the train lots (5 folds, 2 whole lots per fold)."""
    return cross_val_score(model, tr[cols], ytr, groups=tr["lot"], cv=C.LotGroupKFold(5), scoring="average_precision")
'''
LESSON = [md(r"""
# m47 Capstone: linear & probabilistic models (lesson)
**The capstone question (m46):** using only the wafer-sort readings of a die, which dies should be rejected at WS so that the cost $20\,n_{esc} + n_{ovk}$ on new lots is as low as possible?
This capstone attacks it with the **linear and probabilistic family**: logistic regression (m09) with feature engineering, ridge/lasso/elastic net (m08), the GLM view (m10), naive Bayes (m11), LDA/QDA (m12) and a Bayesian logistic regression (m26). It is a guided project: every decision is explained, tuned with lot-grouped CV on the train lots only, the threshold is chosen on the validation lots, and every model is saved to the shared registry for m52.
| Part | Content |
|---|---|
| 1 | Recap of the family and the data-preparation decisions |
| 2 | Why plain logistic regression fails here (the ring and the AND) |
| 3 | Feature engineering: physics features, splines, all pairwise products |
| 4 | L1 / elastic net (m08): letting the penalty choose the features |
| 5 | The GLM view (m10) and IRLS from scratch |
| 6 | Naive Bayes (m11), LDA and QDA (m12) |
| 7 | Bayesian logistic regression with the Laplace approximation (m26) |
| 8 | Comparison, threshold, diagnostics (calibration, per lot, lot bootstrap, escapes) and the registry |
**Rules (from m46):** `get_test()` is never called; CV is `C.LotGroupKFold(5)` on L01-L10; every data-dependent step sits inside the pipeline; the threshold comes from `C.choose_threshold` on L11-L13; pass bar = validation AP above the best m46 baseline (0.118) and cost below no screen (1500).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck) › Chapter 4. Regression and Prediction › Polynomial and Spline Regression › p.205 (non-linear effects inside a linear model: polynomial and spline terms; GAMs choose the knots automatically).
- Practical Statistics for Data Scientists › Chapter 4. Regression and Prediction › Polynomial and Spline Regression / Splines › p.207 (a spline is a set of piecewise polynomials joined smoothly at knots; degree and knot positions are the two choices).
- Practical Statistics for Data Scientists › Chapter 4. Regression and Prediction › Polynomial and Spline Regression / Splines › p.208 (spline coefficients are not interpretable one by one: read the fitted curve, the partial-effect plot, instead).
- Not in the course library: Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (2nd ed.), ch. 4 (LDA/QDA, logistic regression, IRLS) and ch. 5 (basis expansions); MacKay, *The evidence framework applied to classification networks* (Neural Computation 1992) for the probit approximation.
"""), code(SETUP), md(r"""
## Part 1. The family in one table, and the data decisions
| Model | Module | Score it produces | Boundary in the feature space |
|---|---|---|---|
| Logistic regression | m09 | $p = \sigma(w_0 + w^\top x)$ | a hyperplane in $x$ (but any shape in the original tests if $x$ contains engineered features) |
| Ridge / lasso / elastic net | m08 | same, with a penalty $\lambda\big(\alpha\lVert w\rVert_1 + \tfrac{1-\alpha}{2}\lVert w\rVert_2^2\big)$ | same, fewer / smaller weights |
| GLM (binomial, logit link) | m10 | same model, read as a likelihood: deviance, standard errors, odds ratios | same |
| Gaussian naive Bayes | m11 | $p(y\mid x) \propto \pi_y \prod_j \mathcal N(x_j; \mu_{yj}, \sigma^2_{yj})$ | quadratic, axis-aligned (each class has its own variance per test) |
| LDA | m12 | Gaussian classes with one shared covariance | linear |
| QDA | m12 | Gaussian classes with their own covariance | quadratic |
| Bayesian logistic | m26 | $p = \int \sigma(w^\top x)\,p(w\mid D)\,dw$ | as logistic, plus an uncertainty per die |
**Data decisions (and why).**
| Decision | Choice | Why |
|---|---|---|
| Features | the 19 WS tests `C.WS_TESTS` | the nuisance columns carry no physics: `chuck_temp_c` is a lot fingerprint (constant per lot), `probe_card` and `test_time_ms` describe the prober; a screen built on them learns the lot, not the die |
| Leak trap | `ft_idd_ma` dropped | measured at final test (m46 3.4) |
| Preparation | `C.make_preprocessor(F)` as the first pipeline step | log of the leakages, median imputation + missing flags, robust clipping, scaling, refitted inside every CV fold |
| Scaling | on (inside the preprocessor) | gradient-based fits, penalties and squared features all need comparable units: a penalty on unscaled tests punishes a mV-scale test differently from an ohm-scale test |
| Twins | kept | the L2 penalty shares the weight between twins (m08); the L1 model shows which twin it keeps |
| Class imbalance | no re-weighting | the threshold is chosen by cost afterwards (m42); re-weighting would only distort the probabilities |
"""), code(r"""
reg = C.load_results()
base = reg[reg["module_id"] == "m46_capstone_problem_data"].set_index("model_name")
BEST_BASE_AP = float(base["ap"].max()) if len(base) else 0.118
NO_SCREEN_COST = int(C.score(yv, np.zeros(len(yv)), 0.5)["cost"])
print(f"train {len(tr)} dies ({ytr.sum()} fails) | validation {len(va)} dies ({yv.sum()} fails)")
print(f"pass bar: validation AP > {BEST_BASE_AP:.4f} (best m46 baseline), cost < {NO_SCREEN_COST} (no screen)")
display(base[["auc", "ap", "cost", "escapes", "overkill"]].round(4))
check("the leak trap is not a feature", "ft_idd_ma" in F, False)
check("no nuisance column is a feature", bool(set(F) & set(C.NUISANCE)), False)
check("no-screen cost = 20 x validation fails", NO_SCREEN_COST, 20 * int(yv.sum()))
"""), md(r"""
## Part 2. Why plain logistic regression fails here
Logistic regression models the **log-odds as a straight line** in every feature: $\log\frac{p}{1-p} = w_0 + \sum_j w_j x_j$. So the fail risk can only rise *monotonically* along each test. Two of the strongest effects in this data are not monotone:
1. **The threshold-voltage ring.** Dies fail when $v_{th,n}$ or $v_{th,p}$ is far from nominal in **either** direction (too low: leaky, too fast; too high: too slow, no margin). The fail rate against $z_{vth}$ is a **U**; the best straight line through a U is flat, so $w_{vth} \approx 0$.
2. **The leakage AND contact interaction.** Dies with high leakage *and* high contact resistance fail; either one alone hardly matters. A sum $w_1 x_{leak} + w_2 x_{rc}$ cannot express "only when both".
"""), code(r"""
pre_only = C.make_preprocessor(F).fit(tr[F])
Ztr = pre_only.transform(tr[F])
check("preprocessor output = 19 tests + 3 missing flags", Ztr.shape[1], len(PRE_NAMES))
zn, zp = Ztr[:, IDX["vth_n_mv"]], Ztr[:, IDX["vth_p_mv"]]
zl, zr = Ztr[:, IDX["ileak_vdd_na"]], Ztr[:, IDX["rcont_ohm"]]
bins = np.array([-9, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 9])
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for z, name, col in [(zn, "vth_n", "#0072B2"), (zp, "vth_p", "#D55E00")]:
    b = pd.cut(z, bins)
    rate = pd.Series(ytr).groupby(b, observed=True).mean()
    axes[0].plot([iv.mid if np.isfinite(iv.mid) else np.nan for iv in rate.index], 100 * rate.values, "o-", color=col, label=name)
axes[0].set(xlabel="z (scaled WS value)", ylabel="FT fail rate (%)", title="fail rate is a U in both vth")
axes[0].legend()
good = ytr == 0
axes[1].scatter(zn[good][::8], zp[good][::8], s=2, color="#999999", label="FT good (1 in 8)")
axes[1].scatter(zn[~good], zp[~good], s=6, color="#D55E00", label="FT fail")
axes[1].add_patch(plt.Circle((0, 0), 2, fill=False, ls="--", color="k"))
axes[1].set(xlabel="z vth_n", ylabel="z vth_p", title="fails sit outside a ring", aspect="equal")
axes[1].legend(fontsize=7, loc="upper right")
qb = np.array([-9, 0, 0.5, 1, 1.5, 9])
H = pd.DataFrame({"l": pd.cut(zl, qb), "r": pd.cut(zr, qb), "y": ytr}).pivot_table(index="l", columns="r", values="y", aggfunc="mean", observed=False)
im = axes[2].imshow(100 * H.to_numpy(float), origin="lower", cmap="Reds")
axes[2].set(xticks=range(5), yticks=range(5), xticklabels=["<0", "0-.5", ".5-1", "1-1.5", ">1.5"], yticklabels=["<0", "0-.5", ".5-1", "1-1.5", ">1.5"],
            xlabel="z rcont", ylabel="z log leakage", title="fail rate (%): only the corner is hot")
plt.colorbar(im, ax=axes[2], shrink=0.8)
plt.tight_layout(); plt.show()
centre = ytr[np.abs(zn) < 0.5].mean(); tails = ytr[np.abs(zn) > 1.5].mean()
corner = ytr[(zl > 1) & (zr > 0.5)].mean(); rest = ytr[~((zl > 1) & (zr > 0.5))].mean()
print(f"vth_n: fail rate |z|>1.5 {tails:.2%} vs |z|<0.5 {centre:.2%} | leak>1 & rcont>0.5: {corner:.2%} vs rest {rest:.2%}")
check("the vth tails fail far more than the centre (U shape)", bool(tails > 3 * centre), True)
check("the leak-AND-contact corner is hot", bool(corner > 4 * rest), True)
"""), md(r"""
The plain model, tuned only in its L2 strength `C` (inverse penalty: small C = strong shrinkage, m08):
"""), code(r"""
RESULTS = {}
def finish(name, model, cv, cols=F, extra=None):
    # fit on all train lots, score the validation lots at the cost-optimal validation threshold
    model.fit(tr[cols], ytr)
    p = model.predict_proba(va[cols])[:, 1]
    t = C.choose_threshold(yv, p)
    s = C.score(yv, p, t)
    RESULTS[name] = {"model": model, "p": p, "t": t, "score": s, "cv": np.asarray(cv), "extra": dict(extra or {})}
    print(f"{name}: lot-CV AP {np.mean(cv):.3f} +- {np.std(cv):.3f} | val AP {s['ap']:.3f}, AUC {s['auc']:.3f}, "
          f"cost {s['cost']} ({s['escapes']} escapes, {s['overkill']} overkill)")
    return s
def tune(make, grid):
    rows = [dict(**g, folds=lot_cv(make(**g))) for g in grid]
    df = pd.DataFrame(rows)
    df["cv_ap"] = df["folds"].apply(np.mean)
    df["cv_sd"] = df["folds"].apply(np.std)
    best = df.loc[df["cv_ap"].idxmax()]
    display(df.drop(columns="folds").round(4))
    return {k: best[k] for k in grid[0]}, best["folds"]
plain = lambda C_: make_pipeline(C.make_preprocessor(F), LogisticRegression(C=C_, max_iter=3000))
hp, folds = tune(plain, [{"C_": c} for c in (0.01, 0.1, 1.0)])
s_plain = finish("plain logistic", plain(**hp), folds, extra={"C": hp["C_"], "features": "19 WS tests"})
coef = pd.Series(RESULTS["plain logistic"]["model"][-1].coef_[0], index=PRE_NAMES)
print("plain-logistic weights of the ring tests:", coef[["vth_n_mv", "vth_p_mv"]].round(3).to_dict(),
      "| largest:", coef.abs().sort_values(ascending=False).index[:3].tolist())
check("plain logistic is below the best m46 baseline AP", bool(s_plain["ap"] < BEST_BASE_AP + 0.02), True)
"""), md(r"""
**Reading the result.** The plain model keeps the linear signals (Idd, bandgap, PSRR) but gives the two threshold voltages almost no weight: it cannot draw a ring, so it ignores the strongest signal, and its validation AP is about the same as the one-limit baseline. The m46 baseline did slightly better only because its single limit caught *one* side of the U. The fix is not a different algorithm but **different inputs**: logistic regression is linear in its *parameters*, not in the tests, so we may feed it $z^2$, products and spline bases and it stays a convex, well-understood GLM.
## Part 3. Feature engineering: three ways to bend a linear model
### 3.1 Physics features (hand-made from the EDA)
From the plots above: the ring is $z_n^2 + z_p^2$ (a circle in the vth plane), the AND is a product or a **hinge** $\max(z_{leak}-1, 0)\max(z_{rc}-0.5, 0)$ that is zero unless both are high. The hinge corners (1.0 and 0.5) come from the train-lot heat map above (where the fail rate starts to rise), not from the validation lots. `physics_features` appends four columns after the preprocessor; it has no fitted state, so it is safe inside the CV.
$$\log\frac{p}{1-p} = w_0 + w^\top z + a_n z_n^2 + a_p z_p^2 + b\, z_{leak} z_{rc} + h\,(z_{leak}-1)_+ (z_{rc}-0.5)_+$$
| Parameter | Plain words | Grid | Recommended and why |
|---|---|---|---|
| `C` | inverse L2 strength: how far the weights may grow | 0.03, 0.1, 1 | 0.1-1: 26 inputs on 19 000 dies is a small model; mild shrinkage tames the twins |
| `max_iter` | optimiser steps of lbfgs | 3000 | enough on scaled inputs |
"""), code(r"""
physics = lambda C_: make_pipeline(C.make_preprocessor(F), FunctionTransformer(physics_features), LogisticRegression(C=C_, max_iter=3000))
hp, folds = tune(physics, [{"C_": c} for c in (0.03, 0.1, 1.0)])
s_phys = finish("logistic + physics features", physics(**hp), folds, extra={"C": hp["C_"], "features": "19 WS tests + vth_n^2, vth_p^2, leak*rcont, AND hinge"})
w = pd.Series(RESULTS["logistic + physics features"]["model"][-1].coef_[0], index=ENG_NAMES)
display(w[["vth_n^2", "vth_p^2", "leak*rcont", "AND hinge", "idd_q_ma", "vbg_mv", "psrr_db"]].round(3).to_frame("weight"))
with_nuis = lot_cv(make_pipeline(C.make_preprocessor(C.FEATURES), FunctionTransformer(physics_features), LogisticRegression(C=hp["C_"], max_iter=3000)), C.FEATURES)
print(f"same model with the 3 nuisance columns added: lot-CV AP {with_nuis.mean():.3f} (vs {folds.mean():.3f}): no gain, so they stay out")
check("the squared vth terms get positive weight (the ring)", bool(w["vth_n^2"] > 0.3 and w["vth_p^2"] > 0.3), True)
check("physics features lift the validation AP far above plain logistic", bool(s_phys["ap"] > s_plain["ap"] + 0.2), True)
"""), md(r"""
**Reading the result.** The weights of $z_n^2$ and $z_p^2$ are positive and nearly equal (a circle), the AND terms are large, and the linear Idd, bandgap and PSRR weights stay. Validation AP jumps from ~0.08 to ~0.48: the same algorithm, four more columns.
### 3.2 Splines: let the data draw each curve (a GAM-style additive model)
Instead of guessing $z^2$, replace every test by a **cubic B-spline basis** (`SplineTransformer`): piecewise cubics joined smoothly at knots (Practical Statistics p.207). The log-odds becomes a sum of smooth curves $\sum_j f_j(z_j)$, an additive model. It finds the U on its own, but being additive it still **cannot** see the AND interaction.
| Parameter | Plain words | Grid | Recommended and why |
|---|---|---|---|
| `n_knots` | knots per test (more = wigglier curve) | 4, 6 | 4-6: a U needs few knots; more fit noise in the sparse tails where the fails are |
| `degree` | polynomial degree between knots | 3 | cubic: smooth first and second derivative |
| `C` | inverse L2 strength on the spline weights | 0.1, 1 | spline bases are many correlated columns; shrinkage keeps the curves smooth |
"""), code(r"""
spline = lambda k, C_: make_pipeline(C.make_preprocessor(F), SplineTransformer(n_knots=k, degree=3), LogisticRegression(C=C_, max_iter=3000))
hp, folds = tune(spline, [{"k": k, "C_": c} for k in (4, 6) for c in (0.1, 1.0)])
hp = {"k": int(hp["k"]), "C_": float(hp["C_"])}
s_spl = finish("spline logistic (GAM-style)", spline(**hp), folds, extra={"n_knots": hp["k"], "degree": 3, "C": hp["C_"]})
grid = np.linspace(-3, 3, 61)
def partial_logit(name, j):
    m = RESULTS[name]["model"]
    Zg = np.zeros((len(grid), len(PRE_NAMES))); Zg[:, j] = grid
    out = m[-1].decision_function(m[1].transform(Zg)) if len(m) == 3 else m[-1].decision_function(Zg)
    return out - out[len(grid) // 2]
fig, ax = plt.subplots(figsize=(7, 3.4))
for name, col in [("plain logistic", "#999999"), ("logistic + physics features", "#0072B2"), ("spline logistic (GAM-style)", "#009E73")]:
    ax.plot(grid, partial_logit(name, IDX["vth_n_mv"]), color=col, label=name)
ax.plot(grid, 0.75 * grid ** 2, "k:", label="true term 0.75 z^2 (generator)")
ax.set(xlabel="z vth_n (others at their median)", ylabel="change in log-odds", title="partial effect of vth_n", ylim=(-1, 7))
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
spl_curve = partial_logit("spline logistic (GAM-style)", IDX["vth_n_mv"])
check("the spline finds the U on its own (both tails above the centre)", bool(spl_curve[5] > 1 and spl_curve[-6] > 1), True)
check("the spline model beats plain logistic", bool(s_spl["ap"] > s_plain["ap"] + 0.1), True)
"""), md(r"""
**Reading the result.** The spline's partial effect of $v_{th,n}$ is a U close to the true $0.75z^2$; the plain line is flat. Spline AP is below the physics model because the additive model misses the AND corner, a useful lesson: **splines fix the shape of one test, interactions need products** (or trees, m48).
### 3.3 All pairwise products (degree-2 polynomial) with L2
The brute-force version: `PolynomialFeatures(2)` adds every square and every product of two inputs (22 inputs give 275 columns). It contains the ring *and* the AND, without any EDA, at the price of many weak columns that the penalty must suppress.
| Parameter | Plain words | Grid | Recommended and why |
|---|---|---|---|
| `degree` | highest power / product order | 2 | 3 would give 2000+ columns for 75-ish fails per lot fold: pure variance |
| `C` | inverse L2 strength | 0.003, 0.01, 0.03 | strong shrinkage: 275 columns, most of them noise |
"""), code(r"""
poly = lambda C_: make_pipeline(C.make_preprocessor(F), PolynomialFeatures(2, include_bias=False), LogisticRegression(C=C_, max_iter=3000))
hp, folds = tune(poly, [{"C_": c} for c in (0.003, 0.01, 0.03)])
s_poly = finish("logistic poly2 (all pairs)", poly(**hp), folds, extra={"degree": 2, "C": hp["C_"], "n_columns": 275})
check("poly2 contains the ring and the AND: far above plain logistic", bool(s_poly["ap"] > s_plain["ap"] + 0.2), True)
"""), md(r"""
## Part 4. L1 and elastic net (m08): let the penalty choose
The elastic-net logistic loss (sklearn's form) is
$$\min_{w}\ \tfrac{1}{C}\Big(\alpha\lVert w\rVert_1 + \tfrac{1-\alpha}{2}\lVert w\rVert_2^2\Big) + \sum_i \ell\big(y_i, \sigma(w_0 + w^\top x_i)\big),$$
$\alpha$ = `l1_ratio`. The L1 part sets weak weights **exactly to zero** (a screen that reads fewer tests is cheaper to explain and to maintain); the L2 part spreads weight over twins instead of picking one at random. Applied to the 26 physics columns after a second `StandardScaler` (the squared and hinge columns must be on the same scale, or the penalty treats them unequally).
| Parameter | Plain words | Grid | Recommended and why |
|---|---|---|---|
| `l1_ratio` | share of L1 in the penalty (1 = lasso) | 0.5, 1 | 0.5 when twins are present (keeps both, smaller), 1 for the sparsest screen |
| `C` | inverse penalty strength | 0.01, 0.03, 0.1 | lot-CV chooses; too small drops real signals (the ring) |
| `solver` | `saga`, the solver that supports elastic net | saga | the only sklearn solver with `l1_ratio` |
| `max_iter`, `tol` | stopping rule of saga | 2000, 1e-4 | saga converges slowly; scaled inputs help |
"""), code(r"""
enet = lambda C_, l1: make_pipeline(C.make_preprocessor(F), FunctionTransformer(physics_features), StandardScaler(),
                                    LogisticRegression(C=C_, l1_ratio=l1, solver="saga", max_iter=2000, tol=1e-4))
hp, folds = tune(enet, [{"C_": c, "l1": a} for a in (0.5, 1.0) for c in (0.01, 0.03, 0.1)])
hp = {"C_": float(hp["C_"]), "l1": float(hp["l1"])}
s_enet = finish("elastic-net logistic", enet(**hp), folds, extra={"C": hp["C_"], "l1_ratio": hp["l1"], "features": "physics"})
we = pd.Series(RESULTS["elastic-net logistic"]["model"][-1].coef_[0], index=ENG_NAMES)
kept = we[we.abs() > 1e-8]
print(f"kept {len(kept)} of {len(we)} columns:", kept.abs().sort_values(ascending=False).round(3).to_dict())
path = []
for c in (0.003, 0.01, 0.03, 0.1, 1.0):
    m = enet(c, 1.0).fit(tr[F], ytr)
    path.append({"C": c, "nonzero": int((np.abs(m[-1].coef_) > 1e-8).sum()),
                 "vth^2 kept": bool(np.all(np.abs(m[-1].coef_[0][[ENG_NAMES.index("vth_n^2"), ENG_NAMES.index("vth_p^2")]]) > 1e-8))})
display(pd.DataFrame(path))
check("the elastic net keeps the ring terms", bool(abs(we["vth_n^2"]) > 0 and abs(we["vth_p^2"]) > 0), True)
check("the elastic net drops some columns", bool(len(kept) < len(we)), True)
check("the L1 path is monotone in C (more columns as C grows)", bool(np.all(np.diff([r["nonzero"] for r in path]) >= 0)), True)
"""), md(r"""
**Reading the result.** The L1 path shows the order in which the penalty admits columns: the ring terms, the AND hinge, Idd, bandgap and PSRR first; the "no FT signal" tests (vos, ibias, rpoly, gain, inl, dnl) last or never. That is a *data-driven* confirmation of the physics.
## Part 5. The GLM view (m10) and IRLS from scratch
Logistic regression is the binomial GLM with the logit link. Read as a likelihood model (no penalty) it gives standard errors, Wald z-tests, odds ratios and the deviance. Its fit is **iteratively reweighted least squares** (IRLS), i.e. Newton's method on the log-likelihood $\ell(w) = \sum_i y_i\eta_i - \log(1+e^{\eta_i})$, $\eta = Aw$:
$$g = A^\top(y-p),\qquad H = A^\top W A,\ W = \operatorname{diag}\big(p_i(1-p_i)\big),\qquad w \leftarrow w + H^{-1} g .$$
At convergence $\widehat{\operatorname{Cov}}(w) = H^{-1}$ (standard errors) and the deviance $D = -2\ell(\hat w)$. We build the design $A$ from the physics features (scaled), fit IRLS in NumPy and match statsmodels and sklearn (`penalty=None`).
"""), code(r"""
glm_pre = make_pipeline(C.make_preprocessor(F), FunctionTransformer(physics_features), StandardScaler()).fit(tr[F])
A = np.c_[np.ones(len(tr)), glm_pre.transform(tr[F])]
w_irls = np.zeros(A.shape[1])
for it in range(50):
    q = 1 / (1 + np.exp(-A @ w_irls))
    step = np.linalg.solve((A * (q * (1 - q))[:, None]).T @ A, A.T @ (ytr - q))
    w_irls += step
    if np.abs(step).max() < 1e-10:
        break
q = 1 / (1 + np.exp(-A @ w_irls))
se_irls = np.sqrt(np.diag(np.linalg.inv((A * (q * (1 - q))[:, None]).T @ A)))
dev_irls = -2 * np.sum(ytr * np.log(q) + (1 - ytr) * np.log(1 - q))
glm = sm.GLM(ytr, A, family=sm.families.Binomial()).fit()
sk = LogisticRegression(penalty=None, max_iter=20000, tol=1e-10).fit(A[:, 1:], ytr)
print(f"IRLS converged in {it + 1} Newton steps")
print(f"max |w_IRLS - w_statsmodels| = {np.abs(w_irls - glm.params).max():.2e}, max |se diff| = {np.abs(se_irls - glm.bse).max():.2e}, "
      f"|deviance diff| = {abs(dev_irls - glm.deviance):.2e}")
print(f"max |w_IRLS - w_sklearn(penalty=None)| = {np.abs(w_irls - np.r_[sk.intercept_, sk.coef_[0]]).max():.2e}")
check_array("IRLS weights = statsmodels GLM", w_irls, np.asarray(glm.params), tol=1e-6)
check_array("IRLS standard errors = statsmodels GLM", se_irls, np.asarray(glm.bse), tol=1e-6)
check("IRLS deviance = statsmodels deviance", dev_irls, float(glm.deviance), tol=1e-5)
check("sklearn (no penalty) matches to 1e-3", bool(np.abs(w_irls - np.r_[sk.intercept_, sk.coef_[0]]).max() < 1e-3), True)
tab = pd.DataFrame({"weight": glm.params, "se": glm.bse, "z": glm.tvalues, "p-value": glm.pvalues,
                    "odds ratio per sd": np.exp(glm.params)}, index=["intercept"] + ENG_NAMES)
display(tab.loc[["vth_n^2", "vth_p^2", "leak*rcont", "AND hinge", "idd_q_ma", "vbg_mv", "psrr_db", "vos_uv", "rpoly_ohm"]].round(4))
print(f"null deviance {glm.null_deviance:.1f} -> residual deviance {glm.deviance:.1f} (drop {glm.null_deviance - glm.deviance:.1f} on {A.shape[1] - 1} df), AIC {glm.aic:.1f}")
"""), md(r"""
**Reading the GLM table.** $|z| > 2$ for the ring, AND, Idd, bandgap and PSRR terms; `vos_uv` and `rpoly_ohm` (no FT physics) have $|z| < 2$. An odds ratio of, say, 1.9 for `vth_n^2` per sd means each sd of $z_n^2$ nearly doubles the odds of an FT fail. Caveat: the p-values assume independent dies, but dies of a lot share a lot effect, so the real uncertainty is larger (that is why we validate by lot, not by p-value). The deviance drop is the likelihood-ratio statistic of the whole model against the intercept-only model.
The GLM is the unpenalised physics model; its lot-CV and validation scores:
"""), code(r"""
glm_model = make_pipeline(C.make_preprocessor(F), FunctionTransformer(physics_features), StandardScaler(),
                          LogisticRegression(penalty=None, max_iter=20000, tol=1e-8))
s_glm = finish("GLM binomial (IRLS, physics)", glm_model, lot_cv(glm_model),
               extra={"penalty": "none", "irls_vs_statsmodels_max_abs": float(np.abs(w_irls - glm.params).max()),
                      "deviance": float(glm.deviance), "aic": float(glm.aic)})
check("the GLM agrees with the L2 physics model (AP within 0.03)", bool(abs(s_glm["ap"] - s_phys["ap"]) < 0.03), True)
"""), md(r"""
## Part 6. Generative models: naive Bayes (m11), LDA and QDA (m12)
These model **each class's distribution** $p(x\mid y)$ and turn it into $p(y\mid x)$ with Bayes' rule. Here lies the interesting twist: the ring means the FT fails have a **larger variance** in $v_{th}$ than the good dies (they sit in both tails) but about the same mean.
- **LDA** assumes one shared covariance: the classes differ only in their means, so the log-ratio is linear. Same mean in $v_{th}$ → it sees nothing of the ring, like plain logistic.
- **Gaussian NB** gives each class its own variance per test: the log-ratio contains $\big(\tfrac{1}{2\sigma^2_{0j}} - \tfrac{1}{2\sigma^2_{1j}}\big)x_j^2$, a squared term per test. It catches the ring "for free", but its independence assumption counts the twins twice (overconfident probabilities).
- **QDA** gives each class its own full covariance: quadratic boundaries including products, so it can partly see the ring and the AND. With only ~240 train fails, the fail-class covariance (22x22 = 253 numbers) is noisy; `reg_param` shrinks it toward the identity.
| Model | Parameter | Plain words | Grid / value | Recommended and why |
|---|---|---|---|---|
| GaussianNB | `var_smoothing` | adds a small fraction of the largest variance to every variance | 1e-9 (default) | the data are scaled and continuous; no zero variances |
| LDA | `solver` | `svd` (default) | svd | no covariance inversion problems with twins |
| QDA | `reg_param` | shrinks each class covariance toward the identity: $(1-r)\Sigma + r I$ | 0.01, 0.1, 0.5 | 0.1-0.5: the fail class has few dies |
"""), code(r"""
gnb = lambda: make_pipeline(C.make_preprocessor(F), GaussianNB())
s_gnb = finish("Gaussian naive Bayes", gnb(), lot_cv(gnb()), extra={"var_smoothing": 1e-9})
m = RESULTS["Gaussian naive Bayes"]["model"][-1]
vr = m.var_[1, IDX["vth_n_mv"]] / m.var_[0, IDX["vth_n_mv"]]
print(f"GNB: variance of z vth_n in the fail class / good class = {vr:.2f}; mean difference = {m.theta_[1, IDX['vth_n_mv']] - m.theta_[0, IDX['vth_n_mv']]:.2f} sd")
Zv = RESULTS["Gaussian naive Bayes"]["model"][0].transform(va[F])
ll = np.stack([np.log(m.class_prior_[k]) - 0.5 * np.sum(np.log(2 * np.pi * m.var_[k]) + (Zv - m.theta_[k]) ** 2 / m.var_[k], axis=1) for k in (0, 1)], 1)
p_scratch = 1 / (1 + np.exp(ll[:, 0] - ll[:, 1]))
print(f"from-scratch GNB posterior vs sklearn: max abs diff {np.abs(p_scratch - RESULTS['Gaussian naive Bayes']['p']).max():.2e}")
check_array("GNB from scratch = sklearn predict_proba", p_scratch, RESULTS["Gaussian naive Bayes"]["p"], tol=1e-8)
check("fails have a larger vth_n variance (the ring seen by NB)", bool(vr > 1.3), True)
lda = lambda: make_pipeline(C.make_preprocessor(F), LinearDiscriminantAnalysis())
s_lda = finish("LDA", lda(), lot_cv(lda()), extra={"solver": "svd"})
qda = lambda r: make_pipeline(C.make_preprocessor(F), QuadraticDiscriminantAnalysis(reg_param=r))
hp, folds = tune(qda, [{"r": r} for r in (0.01, 0.1, 0.5)])
s_qda = finish("QDA", qda(**hp), folds, extra={"reg_param": float(hp["r"])})
check("LDA (shared covariance, linear) is no better than plain logistic + 0.05", bool(s_lda["ap"] < s_plain["ap"] + 0.05), True)
check("QDA (own covariances) beats LDA", bool(s_qda["ap"] > s_lda["ap"]), True)
"""), md(r"""
**Reading the result.** LDA ≈ plain logistic (both linear). Naive Bayes and QDA, which give the fail class its own spread, do clearly better, but stay below the engineered logistic: their Gaussian class models are wrong for a ring (the fail class is a ring-shaped shell, not a wider Gaussian) and for a corner. Generative models are fast, need no tuning and give a useful second opinion, but here the discriminative model with the right features wins.
## Part 7. Bayesian logistic regression (m26), Laplace approximation
Put a prior $w \sim \mathcal N(0, s^2 I)$ on the slopes (flat on the intercept). The posterior $p(w\mid D)$ has no closed form; the **Laplace approximation** replaces it by a Gaussian at the MAP: $w \mid D \approx \mathcal N\big(\hat w, H^{-1}\big)$ with $H = A^\top W A + s^{-2}I$ (the same Newton step as IRLS, plus the prior). The predictive fail probability averages $\sigma(w^\top x)$ over that Gaussian; MacKay's probit approximation gives it in closed form:
$$p(y=1\mid x, D) \approx \sigma\!\Big(\frac{\mu_x}{\sqrt{1 + \pi\,s_x^2/8}}\Big),\qquad \mu_x = \hat w^\top x,\quad s_x^2 = x^\top H^{-1}x .$$
Dies far from the training data (large $s_x^2$) are pulled toward 0.5 on the log-odds scale: honest uncertainty. The MAP with prior sd $s$ is **exactly** sklearn's L2 logistic with `C` = $s^2$ (sklearn minimises $\tfrac12\lVert w\rVert^2 + C\sum\ell$): the from-scratch check.
| Parameter | Plain words | Grid | Recommended and why |
|---|---|---|---|
| `prior_sd` $s$ | how large a weight (per sd of a scaled feature) we believe possible before seeing data | 0.3, 1, 3 | 1: a weight of 2-3 per sd is already a strong effect; lot-CV confirms |
"""), code(r"""
bayes = lambda s: make_pipeline(C.make_preprocessor(F), FunctionTransformer(physics_features), StandardScaler(), LaplaceLogit(prior_sd=s))
hp, folds = tune(bayes, [{"s": s} for s in (0.3, 1.0, 3.0)])
s_bay = finish("Bayesian logistic (Laplace)", bayes(**hp), folds, extra={"prior_sd": float(hp["s"]), "approximation": "Laplace + probit"})
mb = RESULTS["Bayesian logistic (Laplace)"]["model"]
sk_map = LogisticRegression(C=float(hp["s"]) ** 2, max_iter=20000, tol=1e-10).fit(mb[:-1].transform(tr[F]), ytr)
gap = np.abs(mb[-1].w_ - np.r_[sk_map.intercept_, sk_map.coef_[0]]).max()
print(f"MAP (Newton, prior sd {hp['s']}) vs sklearn L2 logistic with C = s^2: max |diff| = {gap:.2e}")
check("Laplace MAP = sklearn L2 logistic with C = prior_sd^2", bool(gap < 1e-3), True)
post_sd = np.sqrt(np.diag(mb[-1].cov_))[1:]
ci = pd.DataFrame({"posterior mean": mb[-1].w_[1:], "posterior sd": post_sd,
                   "2.5 %": mb[-1].w_[1:] - 1.96 * post_sd, "97.5 %": mb[-1].w_[1:] + 1.96 * post_sd}, index=ENG_NAMES)
display(ci.loc[["vth_n^2", "vth_p^2", "AND hinge", "idd_q_ma", "vos_uv"]].round(3))
Xv_s = mb[:-1].transform(va[F]); Av = np.c_[np.ones(len(Xv_s)), Xv_s]
s_x = np.sqrt(np.einsum("ij,jk,ik->i", Av, mb[-1].cov_, Av))
print(f"posterior sd of the log-odds on the validation dies: median {np.median(s_x):.3f}, 99th percentile {np.quantile(s_x, 0.99):.3f}")
"""), md(r"""
**Reading the result.** The Bayesian model ranks the dies almost exactly like the L2 physics model (it *is* that model at the MAP); what it adds is a **per-die uncertainty** $s_x$: the dies with the largest $s_x$ are unusual combinations the training lots hardly covered, candidates for a manual review instead of an automatic ink decision. The credible intervals of `vos_uv` straddle 0, those of the ring terms do not. A full MCMC (m26) would give the same answer here: with 19 000 dies the posterior is very close to Gaussian.
## Part 8. Comparison, threshold, diagnostics and the registry
### 8.1 The table, and which model to carry forward
The model to carry forward is chosen by **lot-CV AP on the train lots**, not by the validation AP (choosing by the validation lots would make their score optimistic, m45).
"""), code(r"""
rows = []
for name, r in RESULTS.items():
    s = r["score"]
    rows.append({"model": name, "cv_ap": r["cv"].mean(), "cv_sd": r["cv"].std(), "val_ap": s["ap"], "val_auc": s["auc"], "cost": s["cost"],
                 "escapes": s["escapes"], "overkill": s["overkill"], "dppm": s["dppm"], "reject_rate": s["reject_rate"], "threshold": s["threshold"]})
comp = pd.DataFrame(rows).set_index("model").sort_values("cv_ap", ascending=False)
display(comp.round(4))
BEST = comp.index[0]
print(f"carried forward (best lot-CV AP): {BEST}")
check("the best model by lot-CV uses engineered features (not plain/LDA/NB)", BEST not in ("plain logistic", "LDA", "Gaussian naive Bayes"), True)
"""), md(r"""
### 8.2 Calibration and per-lot metrics of the chosen model
A screen score is also read as a probability (expected fails per wafer, a cost forecast), so it should be **calibrated**: among dies with $p\approx 0.2$, about 20 % should fail. Reliability curve with equal-count bins, and the Brier score $\tfrac1n\sum(p_i-y_i)^2$ against the no-skill Brier score $\bar y(1-\bar y)$.
"""), code(r"""
pb, tb = RESULTS[BEST]["p"], RESULTS[BEST]["t"]
order = np.argsort(pb); chunks = np.array_split(order, 10)
mp = np.array([pb[c].mean() for c in chunks]); fr = np.array([yv[c].mean() for c in chunks])
brier, brier0 = brier_score_loss(yv, pb), yv.mean() * (1 - yv.mean())
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].plot([0, mp.max() * 1.1], [0, mp.max() * 1.1], "k:", label="perfect")
axes[0].plot(mp, fr, "o-", color="#0072B2", label=BEST)
axes[0].set(xlabel="mean predicted p (decile)", ylabel="observed fail rate", title=f"reliability (Brier {brier:.4f} vs no-skill {brier0:.4f})")
axes[0].legend(fontsize=8)
per_lot = pd.DataFrame({lot: C.score(yv[m_], pb[m_], tb) for lot in C.SPLIT["val"] for m_ in [va["lot"].to_numpy() == lot]}).T
axes[1].bar(per_lot.index, per_lot["capture"].astype(float), color="#009E73")
axes[1].set(ylabel="capture at the chosen threshold", title="per validation lot", ylim=(0, 1))
plt.tight_layout(); plt.show()
display(per_lot[["n_fail", "ap", "capture", "escapes", "overkill", "cost", "dppm"]].astype(float).round(3))
check("the chosen model has skill (Brier below no-skill)", bool(brier < brier0), True)
"""), md(r"""
### 8.3 How sure are we? A lot bootstrap of AP and cost
The validation lots hold only about 75 fails, so one AP number is noisy. A **lot bootstrap** respects the structure that makes the data dependent: draw the 3 validation lots with replacement, then the 6 wafers inside each drawn lot with replacement, rescore at the fixed threshold, repeat 500 times, and read the 2.5 % and 97.5 % percentiles. (Resampling only the 3 lots gives just 10 distinct sets; resampling single dies would pretend the dies are independent and give intervals that are too narrow.) The threshold was chosen on the same lots, so the cost interval is slightly optimistic.
"""), code(r"""
CI = {}
for name, r in RESULTS.items():
    a, c = lot_bootstrap(yv, r["p"], r["t"], va["lot"], va["wafer"], n_boot=500, seed=47)
    CI[name] = {"ap_lo": np.nanpercentile(a, 2.5), "ap_hi": np.nanpercentile(a, 97.5), "cost_lo": np.percentile(c, 2.5), "cost_hi": np.percentile(c, 97.5),
                "p_ap_above_base": float(np.nanmean(a > BEST_BASE_AP))}
ci_tab = comp[["val_ap", "cost"]].join(pd.DataFrame(CI).T)
display(ci_tab.round(3))
a_plain, _ = lot_bootstrap(yv, RESULTS["plain logistic"]["p"], RESULTS["plain logistic"]["t"], va["lot"], va["wafer"], n_boot=500, seed=47)
a_best, c_best = lot_bootstrap(yv, pb, tb, va["lot"], va["wafer"], n_boot=500, seed=47)
print(f"{BEST}: AP 95 % CI [{CI[BEST]['ap_lo']:.3f}, {CI[BEST]['ap_hi']:.3f}], cost 95 % CI [{CI[BEST]['cost_lo']:.0f}, {CI[BEST]['cost_hi']:.0f}]; "
      f"paired AP gain over plain logistic > 0 in {np.mean(a_best > a_plain):.0%} of the replicates")
check("the AP interval of the chosen model lies above the baseline", bool(CI[BEST]["ap_lo"] > BEST_BASE_AP), True)
check("the bootstrap interval contains the point AP", bool(CI[BEST]["ap_lo"] <= RESULTS[BEST]["score"]["ap"] <= CI[BEST]["ap_hi"]), True)
"""), md(r"""
**Reading the result.** The intervals are wide (75 fails over 3 lots), but the lower AP bound of the engineered models is still several times the 0.118 baseline, and the paired bootstrap (same replicates for both models) says the gain over plain logistic is not luck. Differences of a few hundredths *between* the engineered models are inside the noise: m52 compares them on the test lots.
### 8.4 Failure analysis: which fails escape?
Compare the escapes of the chosen model with the captured fails on label-free die properties: distance from the vth centre, the AND corner, the **mean leakage of the 8 neighbours** (`C.neighbour_features`, WS readings only) and the edge ring.
"""), code(r"""
Zva = pre_only.transform(va[F])
nb = C.neighbour_features(va, ["ileak_io_na"])["ileak_io_na_nb"]
r_all = pre_only.transform(tr[F])
nb_tr = C.neighbour_features(tr, ["ileak_io_na"])["ileak_io_na_nb"]
props = pd.DataFrame({"vth radius": np.hypot(Zva[:, IDX["vth_n_mv"]], Zva[:, IDX["vth_p_mv"]]),
                      "AND corner": (Zva[:, IDX["ileak_vdd_na"]] > 1) & (Zva[:, IDX["rcont_ohm"]] > 0.5),
                      "neighbour log leakage (z)": (nb - nb_tr.mean()) / nb_tr.std(),
                      "edge ring": np.hypot(va["x"], va["y"]) / 10 > 0.92})
fails = yv == 1
grp = np.where(pb[fails] >= tb, "captured", "escape")
fa = props[fails].groupby(grp).mean().T
fa["all dies"] = props.mean()
display(fa.round(3))
print("escapes per lot:", pd.Series(va.loc[fails, "lot"].to_numpy()[grp == "escape"]).value_counts().to_dict())
check("escapes sit closer to the vth centre than captured fails", bool(fa.loc["vth radius", "escape"] < fa.loc["vth radius", "captured"]), True)
"""), md(r"""
**Reading the result.** The captured fails are the ring and AND-corner dies (what the features describe). The escapes look like normal dies on every single-die WS test, but they have a **higher neighbour leakage** and more of them sit on the edge ring: they come from local wafer defects (blobs) and the lot/wafer effects that no die-level linear feature describes. That is the remaining gap, for the spatial models of m49 (kNN with neighbour features) and m51 (deep learning).
### 8.5 Pass bar and the registry
"""), code(r"""
saved = []
for name, r in RESULTS.items():
    s = r["score"]
    assert s["threshold"] == C.choose_threshold(yv, r["p"]), name
    extra = dict(r["extra"], cv_ap=float(r["cv"].mean()), cv_ap_sd=float(r["cv"].std()), cv_ap_folds=r["cv"].tolist(),
                 ap_ci95=[float(CI[name]["ap_lo"]), float(CI[name]["ap_hi"])], cost_ci95=[float(CI[name]["cost_lo"]), float(CI[name]["cost_hi"])],
                 features=r["extra"].get("features", "19 WS tests"), cv="LotGroupKFold(5) on L01-L10", threshold_from="validation lots L11-L13")
    saved.append(C.save_result(MID, name, s, r["p"], extra=extra))
reg = C.load_results()
mine = reg[reg["module_id"] == MID].set_index("model_name")
display(mine[["ap", "auc", "cost", "escapes", "overkill", "dppm"]].round(4))
passed = mine[(mine["ap"] > BEST_BASE_AP) & (mine["cost"] < NO_SCREEN_COST)].index.tolist()
print("models passing the bar:", passed)
check(f"{len(RESULTS)} m47 models in the registry", len(mine), len(RESULTS))
check("the chosen model passes the bar", BEST in passed, True)
check("the test lots were never touched by m47", C.results_dir().joinpath("test_access.log").exists() and "m47" in C.results_dir().joinpath("test_access.log").read_text(), False)
print(f"DPPM of {BEST}: {RESULTS[BEST]['score']['dppm']:.0f} (target {C.DPPM_TARGET}) at reject rate {RESULTS[BEST]['score']['reject_rate']:.1%}")
"""), md(r"""
## Summary
| What | Result |
|---|---|
| Why plain logistic fails | the log-odds are linear in each test, but the risk is a U in $v_{th}$ (a ring) and an AND of leakage and contact: the line through a U is flat |
| What fixes it | give the linear model the right inputs: $z^2$ terms (or splines) for the ring, a product/hinge for the AND; the model stays a convex GLM with readable weights |
| L1 / elastic net | confirms the physics: ring, AND, Idd, bandgap, PSRR enter first; the "no FT signal" tests are dropped |
| GLM view | IRLS from scratch = statsmodels to 1e-6; odds ratios and deviance; p-values assume independent dies (too optimistic with lot effects) |
| NB, LDA, QDA | LDA is linear (fails like plain logistic); NB/QDA see the ring through the class variances but model its shape badly |
| Bayesian logistic | same ranking as L2 logistic (MAP = L2 with $C=s^2$) plus a per-die uncertainty for manual review |
| Remaining gap | escapes come from local blobs and wafer effects: neighbour features (m49), trees for the AND (m48), deep models (m51) |
Now open `assignment.ipynb`.
""")]
SETUP_ASSIGN = SETUP + r'''
_reg = C.load_results()
BEST_BASE_AP = float(_reg.loc[_reg["module_id"] == "m46_capstone_problem_data", "ap"].max()) if len(_reg) else 0.118
NO_SCREEN_COST = 20 * int(yv.sum())
_pre = C.make_preprocessor(F).fit(tr[F])
Ztr = _pre.transform(tr[F])
print(tr.shape, va.shape, f"pass bar: AP > {BEST_BASE_AP:.4f}, cost < {NO_SCREEN_COST}")
'''
TASKS = [
    (r"""**Task 1 (the U shape).** `Ztr` is the preprocessed train matrix (columns in `PRE_NAMES` order). With `zn = Ztr[:, IDX["vth_n_mv"]]`, store `tail_ratio` = FT fail rate of the train dies with $|z_n| > 1.5$ divided by the fail rate of the dies with $|z_n| < 0.5$.""",
     "tail_ratio = None  # YOUR CODE HERE",
     "zn = Ztr[:, IDX['vth_n_mv']]\ntail_ratio = ytr[np.abs(zn) > 1.5].mean() / ytr[np.abs(zn) < 0.5].mean()",
     r"""_z = C.make_preprocessor(F).fit(C.get_train()[F]).transform(C.get_train()[F])[:, IDX["vth_n_mv"]]
_y = C.get_train()[C.TARGET].to_numpy()
check("T1 tail_ratio", tail_ratio, float(_y[np.abs(_z) > 1.5].mean() / _y[np.abs(_z) < 0.5].mean()), tol=1e-9)
check("T1 the tails fail more (U shape)", bool(tail_ratio > 2), True)"""),
    (r"""**Task 2 (plain logistic fails).** Store `ap_plain` = mean lot-CV AP (use the helper `lot_cv`) of `make_pipeline(C.make_preprocessor(F), LogisticRegression(C=0.1, max_iter=3000))` on the 19 WS tests.""",
     "ap_plain = None  # YOUR CODE HERE",
     "ap_plain = lot_cv(make_pipeline(C.make_preprocessor(F), LogisticRegression(C=0.1, max_iter=3000))).mean()",
     r"""_a = cross_val_score(make_pipeline(C.make_preprocessor(F), LogisticRegression(C=0.1, max_iter=3000)), tr[F], ytr,
                     groups=tr["lot"], cv=C.LotGroupKFold(5), scoring="average_precision").mean()
check("T2 ap_plain", ap_plain, float(_a), tol=1e-6)
check("T2 plain logistic does not beat the m46 baseline", bool(ap_plain < BEST_BASE_AP), True)"""),
    (r"""**Task 3 (ring and AND features).** Write `ring_features(Z)` that returns `Z` with four columns appended, in this order: $z_n^2$, $z_p^2$, $z_{leak} z_{rc}$ and the hinge $\max(z_{leak}-1, 0)\max(z_{rc}-0.5, 0)$, where $z_n, z_p, z_{leak}, z_{rc}$ are the columns `IDX["vth_n_mv"]`, `IDX["vth_p_mv"]`, `IDX["ileak_vdd_na"]`, `IDX["rcont_ohm"]` of `Z`.""",
     "def ring_features(Z):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def ring_features(Z):\n    Z = np.asarray(Z, float)\n    n, p = Z[:, IDX['vth_n_mv']], Z[:, IDX['vth_p_mv']]\n    l, r = Z[:, IDX['ileak_vdd_na']], Z[:, IDX['rcont_ohm']]\n    return np.c_[Z, n ** 2, p ** 2, l * r, np.maximum(l - 1, 0) * np.maximum(r - 0.5, 0)]",
     r"""_Z = np.random.default_rng(3).normal(0, 1.5, (50, len(PRE_NAMES)))
_R = ring_features(_Z)
check("T3 shape", _R.shape, (50, len(PRE_NAMES) + 4))
check_array("T3 original columns kept", _R[:, :len(PRE_NAMES)], _Z)
check_array("T3 vth_n^2", _R[:, -4], _Z[:, IDX["vth_n_mv"]] ** 2)
check_array("T3 vth_p^2", _R[:, -3], _Z[:, IDX["vth_p_mv"]] ** 2)
check_array("T3 product", _R[:, -2], _Z[:, IDX["ileak_vdd_na"]] * _Z[:, IDX["rcont_ohm"]])
check_array("T3 hinge", _R[:, -1], np.maximum(_Z[:, IDX["ileak_vdd_na"]] - 1, 0) * np.maximum(_Z[:, IDX["rcont_ohm"]] - 0.5, 0))"""),
    (r"""**Task 4 (features fix it).** Store `ap_eng` = mean lot-CV AP of `make_pipeline(C.make_preprocessor(F), FunctionTransformer(ring_features), LogisticRegression(C=0.1, max_iter=3000))`.""",
     "ap_eng = None  # YOUR CODE HERE",
     "ap_eng = lot_cv(make_pipeline(C.make_preprocessor(F), FunctionTransformer(ring_features), LogisticRegression(C=0.1, max_iter=3000))).mean()",
     r"""_a = lot_cv(make_pipeline(C.make_preprocessor(F), FunctionTransformer(physics_features), LogisticRegression(C=0.1, max_iter=3000))).mean()
check("T4 ap_eng", ap_eng, float(_a), tol=1e-6)
check("T4 the features lift the lot-CV AP by more than 0.2", bool(ap_eng > ap_plain + 0.2), True)"""),
    (r"""**Task 5 (IRLS from scratch).** Write `irls(A, y, n_iter=50)` returning the maximum-likelihood logistic weights for the design matrix `A` (which already contains a column of ones), by Newton steps $w \leftarrow w + (A^\top W A)^{-1} A^\top (y - p)$ from $w = 0$, stopping when the largest step is below 1e-10.""",
     "def irls(A, y, n_iter=50):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def irls(A, y, n_iter=50):\n    A, y = np.asarray(A, float), np.asarray(y, float)\n    w = np.zeros(A.shape[1])\n    for _ in range(n_iter):\n        p = 1 / (1 + np.exp(-A @ w))\n        step = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A, A.T @ (y - p))\n        w = w + step\n        if np.abs(step).max() < 1e-10:\n            break\n    return w",
     r"""_r = np.random.default_rng(5)
_X = _r.normal(size=(400, 3)); _A = np.c_[np.ones(400), _X]
_yy = (_r.random(400) < 1 / (1 + np.exp(-(-0.5 + _X @ np.array([1.0, -0.7, 0.3]))))).astype(float)
check_array("T5 irls = statsmodels GLM", irls(_A, _yy), np.asarray(sm.GLM(_yy, _A, family=sm.families.Binomial()).fit().params), tol=1e-6)"""),
    (r"""**Task 6 (naive Bayes sees the ring).** Fit `GaussianNB()` on `Ztr` and the train labels. Store `var_ratio` = variance of the `vth_n_mv` column in the fail class divided by the variance in the good class (attribute `var_`, rows = classes 0, 1).""",
     "var_ratio = None  # YOUR CODE HERE",
     "_nb = GaussianNB().fit(Ztr, ytr)\nvar_ratio = _nb.var_[1, IDX['vth_n_mv']] / _nb.var_[0, IDX['vth_n_mv']]",
     r"""_j = IDX["vth_n_mv"]
check("T6 var_ratio", var_ratio, float(np.var(Ztr[ytr == 1, _j]) / np.var(Ztr[ytr == 0, _j])), tol=1e-4)
check("T6 fails are more spread in vth_n", bool(var_ratio > 1.3), True)"""),
    (r"""**Task 7 (lasso selects).** Fit `make_pipeline(C.make_preprocessor(F), FunctionTransformer(ring_features), StandardScaler(), LogisticRegression(C=0.03, penalty="l1", solver="liblinear"))` on the train lots. Store `n_nonzero` = number of weights with $|w| > 10^{-8}$ and `ring_kept` = True if both squared-vth weights (the 4th- and 3rd-last columns) are non-zero.""",
     "n_nonzero = None  # YOUR CODE HERE\nring_kept = None",
     "_l1 = make_pipeline(C.make_preprocessor(F), FunctionTransformer(ring_features), StandardScaler(), LogisticRegression(C=0.03, penalty='l1', solver='liblinear')).fit(tr[F], ytr)\n_w = _l1[-1].coef_[0]\nn_nonzero = int((np.abs(_w) > 1e-8).sum())\nring_kept = bool(abs(_w[-4]) > 1e-8 and abs(_w[-3]) > 1e-8)",
     r"""_m = make_pipeline(C.make_preprocessor(F), FunctionTransformer(physics_features), StandardScaler(),
                   LogisticRegression(C=0.03, penalty="l1", solver="liblinear")).fit(tr[F], ytr)
check("T7 n_nonzero", n_nonzero, int((np.abs(_m[-1].coef_[0]) > 1e-8).sum()))
check("T7 fewer columns than inputs", bool(n_nonzero < len(ENG_NAMES)), True)
check("T7 ring_kept", ring_kept, True)"""),
    (r"""**Task 8 (lot bootstrap).** Write `boot_ap_ci(y, p, lots, wafers, n_boot=300, seed=0)` returning `(lo, hi)`, the 2.5 % and 97.5 % percentiles of the AP over a two-stage bootstrap: draw the lots with replacement, then the wafers inside each drawn lot with replacement (the lesson's `lot_bootstrap` shows one way; write your own).""",
     "def boot_ap_ci(y, p, lots, wafers, n_boot=300, seed=0):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def boot_ap_ci(y, p, lots, wafers, n_boot=300, seed=0):\n    rng = np.random.default_rng(seed)\n    y, p, lots, wafers = (np.asarray(a) for a in (y, p, lots, wafers))\n    ul = np.unique(lots)\n    ws = {l: [np.flatnonzero(wafers == w) for w in np.unique(wafers[lots == l])] for l in ul}\n    aps = []\n    for _ in range(n_boot):\n        idx = np.concatenate([ws[l][k] for l in rng.choice(ul, len(ul)) for k in rng.integers(0, len(ws[l]), len(ws[l]))])\n        if 0 < y[idx].sum() < len(idx):\n            aps.append(average_precision_score(y[idx], p[idx]))\n    return float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))",
     r"""_m = make_pipeline(C.make_preprocessor(F), FunctionTransformer(physics_features), LogisticRegression(C=0.1, max_iter=3000)).fit(tr[F], ytr)
_p = _m.predict_proba(va[F])[:, 1]
_lo, _hi = boot_ap_ci(yv, _p, va["lot"], va["wafer"])
_ap = average_precision_score(yv, _p)
_ref = lot_bootstrap(yv, _p, 0.5, va["lot"], va["wafer"], n_boot=300, seed=1)[0]
check("T8 interval is ordered and contains the point AP", bool(_lo < _ap < _hi), True)
check("T8 interval width close to the reference lot bootstrap (within 50 %)",
      bool(0.5 < (_hi - _lo) / (np.nanpercentile(_ref, 97.5) - np.nanpercentile(_ref, 2.5)) < 1.5), True)"""),
    (r"""**Task 9 (your own capstone model, auto-graded).** Build any linear or probabilistic model of your choice (engineered logistic, splines + products, elastic net, QDA on engineered features, ...). Store:
- `my_features`: the list of input columns you used (from `C.FEATURES`; no leak trap),
- `my_splits = C.lot_cv_splits(tr, 5)` and `my_cv_ap`: your mean lot-CV AP on those splits,
- `my_model`: the pipeline fitted on all train lots, `p_val`: its FT-fail scores for `va` (row order of `C.get_val()`),
- `t_val = C.choose_threshold(yv, p_val)` and `metrics = C.score(yv, p_val, t_val)`.
The grader checks the leakage rules and the quality bar (AP above the best m46 baseline, cost below no screen).""",
     "my_features = None  # YOUR CODE HERE\nmy_splits = None\nmy_cv_ap = None\nmy_model = None\np_val = None\nt_val = None\nmetrics = None",
     "my_features = F\nmy_splits = C.lot_cv_splits(tr, 5)\n_mk = lambda: make_pipeline(C.make_preprocessor(F), FunctionTransformer(ring_features), SplineTransformer(n_knots=4, degree=3), LogisticRegression(C=0.1, max_iter=3000))\nmy_cv_ap = cross_val_score(_mk(), tr[F], ytr, cv=my_splits, scoring='average_precision').mean()\nmy_model = _mk().fit(tr[my_features], ytr)\np_val = my_model.predict_proba(va[my_features])[:, 1]\nt_val = C.choose_threshold(yv, p_val)\nmetrics = C.score(yv, p_val, t_val)\nprint(f'lot-CV AP {my_cv_ap:.3f}, val AP {metrics[\"ap\"]:.3f}, cost {metrics[\"cost\"]}')",
     r"""check("T9 no leak-trap column", bool(set(my_features) & set(C.LEAK_COLUMNS)), False)
check("T9 only allowed features", bool(set(my_features) <= set(C.FEATURES)), True)
C.assert_lot_grouped(my_splits, tr["lot"])
check("T9 splits are the lot-grouped train splits", sorted(len(set(tr["lot"].to_numpy()[te])) for _, te in my_splits), [2, 2, 2, 2, 2])
check("T9 one score per validation die", len(np.asarray(p_val)), len(C.get_val()))
check("T9 threshold chosen on the validation lots", t_val, C.choose_threshold(C.get_val()[C.TARGET], p_val), tol=1e-12)
check("T9 metrics = C.score", metrics["cost"], C.score(yv, p_val, t_val)["cost"])
check("T9 AP above the best m46 baseline", bool(metrics["ap"] > BEST_BASE_AP), True)
check("T9 cost below no screen", bool(metrics["cost"] < NO_SCREEN_COST), True)"""),
    (r"""**Task 10 (save it).** Save your model with `C.save_result(MID, "assignment model", metrics, p_val, extra={"cv_ap": float(my_cv_ap)})` into a **temporary registry** so the course registry is not changed: set `os.environ["DSLEARN_CAPSTONE_RESULTS"] = tmp_dir` (already created below) before saving. Store `saved_path` (the returned path) and `n_saved` = number of rows of `C.load_results()` in that registry.""",
     "tmp_dir = tempfile.mkdtemp(prefix='m47_assignment_')\nsaved_path = None  # YOUR CODE HERE\nn_saved = None",
     "tmp_dir = tempfile.mkdtemp(prefix='m47_assignment_')\nos.environ['DSLEARN_CAPSTONE_RESULTS'] = tmp_dir\nsaved_path = C.save_result(MID, 'assignment model', metrics, p_val, extra={'cv_ap': float(my_cv_ap)})\nn_saved = len(C.load_results())",
     r"""check("T10 saved in the temporary registry", str(saved_path).startswith(tmp_dir), True)
check("T10 file exists", Path(saved_path).exists() if saved_path else False, True)
check("T10 n_saved", n_saved, 1)
os.environ.pop("DSLEARN_CAPSTONE_RESULTS", None)"""),
    (r"""**Task 11 (interpretation).** Answer `True` / `False`:
- `linear_in_tests`: is plain logistic regression's log-odds a straight line in each WS test?
- `splines_see_and`: can an additive spline model (one curve per test) express the leakage-AND-contact interaction?
- `lda_sees_ring`: can LDA (one shared covariance) detect a class difference that is only in the variance?
- `map_equals_l2`: is the Laplace MAP with prior sd $s$ the same as L2 logistic with `C` $= s^2$?
- `glm_pvalues_honest`: are the GLM p-values honest when dies of the same lot share a lot effect?""",
     "linear_in_tests = None  # YOUR CODE HERE\nsplines_see_and = None\nlda_sees_ring = None\nmap_equals_l2 = None\nglm_pvalues_honest = None",
     "linear_in_tests = True\nsplines_see_and = False\nlda_sees_ring = False\nmap_equals_l2 = True\nglm_pvalues_honest = False",
     r"""check("T11 linear_in_tests", linear_in_tests, True)
check("T11 splines_see_and", splines_see_and, False)
check("T11 lda_sees_ring", lda_sees_ring, False)
check("T11 map_equals_l2", map_equals_l2, True)
check("T11 glm_pvalues_honest", glm_pvalues_honest, False)"""),
]
def build(kind: str):
    head = (f"# m47 Capstone: linear & probabilistic models ({kind})\n\n"
            "Data: the shared capstone problem of `dslearn/capstone.py`: train lots L01-L10 (`tr`), validation lots "
            "L11-L13 (`va`). The test lots stay untouched. Helpers from the lesson are defined in the first cell "
            "(`physics_features`, `lot_bootstrap`, `LaplaceLogit`, `lot_cv`). Write your code in the cells marked "
            "`# YOUR CODE HERE`, then run the check cell below it. Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN + "from pathlib import Path\n")]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("from dslearn.grader import summary\nsummary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
if __name__ == "__main__":
    main()
