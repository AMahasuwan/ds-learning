"""Generate the m44 uncertainty notebooks (lesson, assignment, solution) with nbformat,
and the precomputed deep-ensemble / MC-dropout result used by app/pages/44_uncertainty.py.
Run: conda run -n ds_learning python scripts/make_m44.py            (notebooks + assets/ensemble.json, GPU)
     conda run -n ds_learning python scripts/make_m44.py --no-assets (notebooks only)
Idempotent: overwrites the three notebooks and the asset in modules/b6_trustworthy/m44_uncertainty/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py / make_m40.py.
Data: dslearn/data_m44_m45.ws_ft_lots (time-ordered lots and wafers, rare FT fail, continuous FT vref, lot shift).
"""
import json
import sys
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b6_trustworthy" / "m44_uncertainty"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
# Shared helpers (lesson, assignment setup and compute_assets).
HELPERS = r"""
def prep(df):
    X = df[FEATS].to_numpy(float).copy()
    X[:, 1] = np.log(X[:, 1])                         # leakage is log-normal: use log(nA)
    return X
def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return out
def platt_fit(s, y, iters=50):
    n1 = y.sum(); n0 = len(y) - n1
    T = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))   # Platt's smoothed targets
    A, B = 0.0, np.log((n1 + 1) / (n0 + 1))
    nll = lambda A_, B_: np.sum(np.logaddexp(0, A_ * s + B_) - T * (A_ * s + B_))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A * s + B)))
        g = np.array([np.sum((p - T) * s), np.sum(p - T)])
        w = p * (1 - p)
        H = np.array([[np.sum(w * s * s), np.sum(w * s)], [np.sum(w * s), np.sum(w)]])
        d = np.linalg.solve(H, g)
        step = 1.0
        while nll(A - step * d[0], B - step * d[1]) > nll(A, B) and step > 1e-8:
            step /= 2                                  # damped Newton: never increase the loss
        A, B = A - step * d[0], B - step * d[1]
    return A, B
def pav(yv, w=None):
    w = np.ones(len(yv)) if w is None else np.asarray(w, float)
    vals, wts, cnt = [], [], []
    for v, wi in zip(np.asarray(yv, float), w):
        vals.append(v); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:    # pool adjacent violators
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
    return np.repeat(vals, cnt)
def auc_rank(s, y):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def conformal_q(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(scores)[k - 1])
def cp_upper(k, n, conf=0.95):
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(conf, k + 1, n - k))
"""
SETUP_LESSON = r"""
import os
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")   # share the GPU with other notebooks
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import warnings
warnings.filterwarnings("ignore", message=".*device.*")   # xgboost: CUDA model, NumPy input (harmless copy)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, _sigmoid_calibration
from sklearn.frozen import FrozenEstimator
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_auc_score, brier_score_loss
from dslearn.data_m44_m45 import ws_ft_lots, trim_curve, trim_truth, screen_cost, FEATS
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m44_uncertainty")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
DEVICE = "cuda"
try:
    xgb.XGBClassifier(n_estimators=2, device="cuda").fit(np.random.rand(50, 2), np.arange(50) % 2)
except Exception as exc:
    DEVICE = "cpu"
    print("WARNING: xgboost CUDA not available, using the CPU:", exc)
print("xgboost device:", DEVICE)
""" + HELPERS
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m44 Uncertainty: lesson
**Question this module answers:** *"My WS->FT model says this die has a 3 % chance to fail FT, and predicts its FT vref as 1250.4 mV. How sure is it? Can I trust the 3 %? How wide is the honest range for the 1250.4 mV, and how sure am I about the DPPM I quote to the customer?"*
A point prediction without an uncertainty is half an answer. In test engineering the other half decides money: a guard-band, a skip-test decision, a DPPM claim. This module builds every tool from scratch, checks it against the library, and then shows **where each guarantee breaks on real lot-structured test data**.
| Part | Content |
|---|---|
| 1 | How it thinks: aleatoric (noise in the die) vs epistemic (ignorance of the model), shown with a bootstrap ensemble |
| 2 | The math: calibration, reliability diagram, ECE, Brier decomposition, Platt and isotonic, bootstrap and cluster bootstrap, prediction intervals, split conformal with the $(n+1)$ quantile and its proof, CQR, ensembles and MC dropout, Clopper-Pearson for DPPM |
| 3 | Build it from scratch: ECE, Brier decomposition, Platt (damped Newton), isotonic (PAV), cluster bootstrap CI of AUC and capture, linear prediction interval, split conformal, CQR, each checked against sklearn / scipy / statsmodels |
| 4 | Statistics behind it: exchangeability, marginal vs conditional coverage, coverage per lot, coverage under lot shift and how to repair it |
| 5 | Data: what each method needs |
| 6 | Library version: `CalibratedClassifierCV`, quantile boosting, and a Keras deep ensemble + MC dropout on the GPU (NumPy forward checked against Keras) |
| 7 | Failure modes, each with a check |
| 8 | Electronics: guard-band a test limit with a prediction interval (skip FT safely), and the uncertainty of a DPPM estimate |
**Data:** `ws_ft_lots` from `dslearn/data_m44_m45.py`: 24 time-ordered lots x 4 wafers x 100 dies, WS tests (vref, log leakage, offset, Idd, two noise columns), a rare FT fail (about 1.5-2.5 %) with a hidden lot effect, and a continuous FT vref (mV) whose noise grows with leakage. Lot order is time order: we always train on old lots and judge on new ones.
**Reading:** *Practical Statistics for Data Scientists*, 2nd ed. › Chapter 4. Regression and Prediction › Confidence and Prediction Intervals › p.179-181 (bootstrap CI vs prediction interval; "using a confidence interval when you should be using a prediction interval will greatly underestimate the uncertainty"). Angelopoulos & Bates (2021) *A gentle introduction to conformal prediction*; Romano, Patterson & Candès (2019) CQR; Platt (1999); Zadrozny & Elkan (2002) isotonic calibration; Murphy (1973) Brier decomposition; Lakshminarayanan et al. (2017) deep ensembles; Gal & Ghahramani (2016) MC dropout.
"""), code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks: two kinds of not knowing
Predict a die's trim error (ppm) from its trim position $x$. Two different things make the prediction uncertain:
* **Aleatoric uncertainty** (Latin *alea*, dice): the die itself is noisy. Two dies with the same $x$ still differ by the measurement noise and the unmodelled physics. **More data does not shrink it.** It is what a *prediction interval* must cover.
* **Epistemic uncertainty** (Greek *episteme*, knowledge): the model does not know the true curve well, because data were few or **absent** in that region. **More data shrinks it**; it explodes when you extrapolate (a new process corner, a shifted lot).
**Picture:** fit a cubic to 40 noisy points on $x\in[-1,1]$, 200 times on bootstrap resamples. The spread of the 200 curves is the epistemic part; the noise sd (6 ppm) is the aleatoric part. Look at what happens beyond $|x| = 1$, where there are no data.
"""), code(r"""
x, y = trim_curve(n=40, noise_sd=6.0, seed=0)
xg = np.linspace(-1.6, 1.6, 161)
rng = np.random.default_rng(0)
curves = []
for b in range(200):
    i = rng.integers(0, len(x), len(x))                     # bootstrap resample of the 40 dies
    curves.append(np.polyval(np.polyfit(x[i], y[i], 3), xg))
curves = np.array(curves)
epi_sd = curves.std(0)                                      # epistemic: spread of the fitted mean
resid_sd = np.std(y - np.polyval(np.polyfit(x, y, 3), x), ddof=4)   # aleatoric: noise around the curve
fig, ax = new_figure("Aleatoric vs epistemic (40 dies, 200 bootstrap cubics)", "trim position x", "trim error (ppm)")
ax.scatter(x, y, s=12, color="k", label="data")
ax.plot(xg, trim_truth(xg), "k--", lw=1, label="truth")
ax.fill_between(xg, curves.mean(0) - 2 * epi_sd, curves.mean(0) + 2 * epi_sd, alpha=0.35, label="epistemic +-2 sd")
ax.fill_between(xg, curves.mean(0) - 2 * np.hypot(epi_sd, resid_sd), curves.mean(0) + 2 * np.hypot(epi_sd, resid_sd),
                alpha=0.15, label="total +-2 sd (prediction)")
ax.axvspan(-1.6, -1, color="grey", alpha=0.1); ax.axvspan(1, 1.6, color="grey", alpha=0.1)
ax.legend(fontsize=8); plt.show()
i0, i15 = np.argmin(np.abs(xg)), np.argmin(np.abs(xg - 1.5))
print(f"aleatoric sd {resid_sd:.2f} ppm everywhere; epistemic sd at x=0: {epi_sd[i0]:.2f}, at x=1.5 (no data): {epi_sd[i15]:.2f}")
check("epistemic sd at x=1.5 is > 3x the sd at x=0 (extrapolation)", bool(epi_sd[i15] > 3 * epi_sd[i0]), True)
check("inside the data the noise (aleatoric) dominates", bool(resid_sd > epi_sd[i0]), True)
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 Calibration
A classifier outputs $p(x)$. It is **calibrated** if, among all dies that get $p(x) = q$, a fraction $q$ really fails: $\;P(Y=1 \mid p(X) = q) = q$ for all $q$. AUC does not care (any monotone transform of $p$ keeps the same AUC); a cost-based threshold, an expected-DPPM estimate or a fail-rate forecast does care.
**Reliability diagram.** Cut $[0,1]$ into $B$ bins; in bin $b$ with $n_b$ dies plot $\bar p_b = \frac1{n_b}\sum_{i\in b} p_i$ (x) against $\bar y_b = \frac1{n_b}\sum_{i\in b} y_i$ (y). Calibrated = on the diagonal.
**Expected calibration error.** $\mathrm{ECE} = \sum_b \frac{n_b}{n}\,\lvert \bar y_b - \bar p_b \rvert$. It depends on $B$ and, with rare fails, most bins are empty or hold 1-2 fails: always report $B$ and the counts.
### 2.2 Brier score and its decomposition (Murphy 1973)
$\mathrm{BS} = \frac1n\sum_i (p_i - y_i)^2$. Suppose the forecasts take only the values $\bar p_b$ (one per bin, so $p_i = \bar p_b$ for $i\in b$) and let $\bar y$ be the overall fail rate. Write $p_i - y_i = (\bar p_b - \bar y_b) + (\bar y_b - y_i)$ and square. Within a bin $\sum_{i\in b}(\bar y_b - y_i) = 0$, so the cross term vanishes:
$$\mathrm{BS} = \frac1n\sum_b n_b(\bar p_b - \bar y_b)^2 + \frac1n\sum_b\sum_{i\in b}(y_i - \bar y_b)^2 .$$
For 0/1 outcomes $\frac1{n_b}\sum_{i\in b}(y_i - \bar y_b)^2 = \bar y_b(1-\bar y_b)$, and the total variance splits into between-bin and within-bin parts, $\bar y(1-\bar y) = \frac1n\sum_b n_b(\bar y_b - \bar y)^2 + \frac1n\sum_b n_b\bar y_b(1-\bar y_b)$. Hence
$$\boxed{\mathrm{BS} = \underbrace{\tfrac1n\textstyle\sum_b n_b(\bar p_b - \bar y_b)^2}_{\text{reliability (want 0)}} - \underbrace{\tfrac1n\textstyle\sum_b n_b(\bar y_b - \bar y)^2}_{\text{resolution (want large)}} + \underbrace{\bar y(1-\bar y)}_{\text{uncertainty (fixed by the data)}}}$$
Calibration fixes the first term only; resolution (how well the model separates dies) is untouched by any monotone recalibration within bins. With continuous $p$ the identity holds up to a small within-bin term; it is exact when $p$ takes one value per bin.
### 2.3 Platt scaling and isotonic regression
**Platt:** fit $\tilde p = \sigma(A s + B)$ on a *calibration set* of scores $s$ (the model's logit), by minimising the cross-entropy. Platt (1999) replaces the 0/1 targets by $t_+ = \frac{N_+ + 1}{N_+ + 2}$ and $t_- = \frac{1}{N_- + 2}$ (a Bayesian prior that stops $A$ from blowing up on separable data). Newton's method: with $p_i = \sigma(As_i + B)$, $g = \sum_i (p_i - t_i)\,(s_i, 1)^\top$, $H = \sum_i p_i(1-p_i)\,(s_i,1)^\top(s_i,1)$, update $(A,B) \leftarrow (A,B) - H^{-1}g$ (halving the step if the loss goes up). Two parameters: safe with few fails.
**Isotonic:** find the non-decreasing step function $f$ minimising $\sum_i (y_i - f(s_i))^2$. The **pool-adjacent-violators** (PAV) algorithm sorts by $s$, then merges any neighbouring blocks whose means are out of order into their weighted mean, until all block means increase. Flexible, but with $\approx 100$ fails it overfits (steps on single dies): prefer Platt for rare fails.
### 2.4 Bootstrap confidence intervals and the cluster bootstrap
A metric $\hat\theta$ (AUC, capture) computed on test dies has a sampling distribution. Bootstrap: resample the $n$ dies with replacement $B$ times, recompute $\hat\theta^{*b}$, and take the 2.5 and 97.5 percentiles (percentile CI). **This assumes the dies are independent.** Dies of one lot share the lot effect, so the real unit of independence is the **lot**: resample *lots* with replacement (all dies of a drawn lot come along). This **cluster bootstrap** gives the honest, wider interval. The variance of a mean over $L$ lots of $m$ dies with intra-lot correlation $\rho$ is $\frac{\sigma^2}{Lm}\,[1 + (m-1)\rho]$: the factor $1 + (m-1)\rho$ (the *design effect*) is large even for a small $\rho$ because $m = 400$.
### 2.5 Prediction interval of a linear model
For OLS $\hat y_0 = x_0^\top\hat\beta$ with $\hat\beta = (X^\top X)^{-1}X^\top y$, $\operatorname{Var}(y_0 - \hat y_0) = \sigma^2\,[1 + x_0^\top (X^\top X)^{-1} x_0]$: the **1** is aleatoric (the new die's own noise), the leverage term $h_0 = x_0^\top(X^\top X)^{-1}x_0$ is epistemic (error of $\hat\beta$). With $s^2 = \mathrm{RSS}/(n-p)$:
$$\hat y_0 \pm t_{n-p,\,1-\alpha/2}\; s\sqrt{1 + h_0}\quad\text{(prediction interval)},\qquad \hat y_0 \pm t_{n-p,\,1-\alpha/2}\; s\sqrt{h_0}\quad\text{(confidence interval of the mean)}.$$
It is exact only if the noise is Gaussian with constant variance. Our FT vref noise grows with leakage: the interval is too wide for low-leakage dies and too narrow for high-leakage dies.
### 2.6 Split conformal prediction: a distribution-free guarantee
Fit any model $\hat\mu$ on a training set. On a separate **calibration set** of $n$ dies compute the scores $R_i = \lvert y_i - \hat\mu(x_i)\rvert$. Let $k = \lceil (n+1)(1-\alpha)\rceil$ and $\hat q = R_{(k)}$, the $k$-th smallest score ($\hat q = \infty$ if $k > n$). Predict $C(x) = [\hat\mu(x) - \hat q,\; \hat\mu(x) + \hat q]$.
**Theorem.** If the calibration dies and the new die are **exchangeable** (their joint distribution does not change when you permute them, for example i.i.d.), then $P\big(Y_{n+1} \in C(X_{n+1})\big) \ge 1-\alpha$, and with no ties also $\le 1 - \alpha + \frac{1}{n+1}$.
**Proof.** By exchangeability the rank of $R_{n+1}$ among $R_1..R_{n+1}$ is uniform on $\{1,\dots,n+1\}$ (no ties). $Y_{n+1}\in C$ $\iff$ $R_{n+1} \le R_{(k)}$ of the first $n$ $\iff$ the rank of $R_{n+1}$ among all $n+1$ is $\le k$. So the probability is $k/(n+1) = \lceil (n+1)(1-\alpha)\rceil/(n+1) \in [1-\alpha,\, 1-\alpha+\frac1{n+1})$. $\square$
Why $(n+1)$ and not $n$: the new die is the $(n+1)$-th member of the exchangeable set. Using the plain empirical $(1-\alpha)$ quantile of $n$ scores under-covers by up to $1/(n+1)$; tiny calibration sets ($n < 1/\alpha - 1$) give $k > n$ and an infinite interval, which is the honest answer. The guarantee is **marginal** (on average over dies), not per die and not per lot.
### 2.7 Conformalised quantile regression (CQR)
Fit two quantile models $\hat q_{lo}(x)$, $\hat q_{hi}(x)$ at levels $\alpha/2$ and $1-\alpha/2$ with the pinball loss $\rho_\tau(u) = u(\tau - \mathbb 1[u<0])$. Score $E_i = \max\{\hat q_{lo}(x_i) - y_i,\; y_i - \hat q_{hi}(x_i)\}$ (negative inside the band), $\hat Q = E_{(k)}$ as above, interval $[\hat q_{lo}(x) - \hat Q,\, \hat q_{hi}(x) + \hat Q]$. Same proof, same guarantee, but the width **adapts** to $x$: narrow for quiet dies, wide for leaky dies.
### 2.8 Ensembles and MC dropout
Train $M$ networks (different seeds) or keep dropout active at inference and run $T$ passes. With predictions $\hat\mu_m(x)$, by the law of total variance
$$\operatorname{Var}(Y\mid x) \approx \underbrace{\frac1M\sum_m \sigma_m^2(x)}_{\text{aleatoric}} + \underbrace{\frac1M\sum_m\big(\hat\mu_m(x) - \bar\mu(x)\big)^2}_{\text{epistemic}} .$$
The member spread is a heuristic for epistemic uncertainty (no coverage guarantee); its job is to **flag dies far from the training data**.
### 2.9 Uncertainty of a DPPM estimate
$k$ escapes in $n$ shipped dies: $\hat p = k/n$. Exact (Clopper-Pearson) one-sided upper bound at confidence $1-\gamma$: the $p_U$ with $P(\text{Bin}(n,p_U) \le k) = \gamma$, which equals the Beta quantile $p_U = \mathrm{Beta}^{-1}(1-\gamma;\, k+1,\, n-k)$. For $k = 0$: $p_U = 1 - \gamma^{1/n} \approx -\ln\gamma/n = 3/n$ at 95 % (the **rule of three**). To claim $< 100$ DPPM at 95 % with zero fails you need $n \ge \ln 0.05/\ln(1-10^{-4}) \approx 29\,956$ dies.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy), checked against the library
### 3.1 The data and a deliberately mis-calibrated screen
24 lots in time order: **train** on lots 0-11, **calibrate** on lots 12-17, **test** on lots 18-23. The screen is a logistic regression on the WS tests plus $z_{vref}^2$ and an Idd-above-limit flag, trained with `class_weight="balanced"`: balancing makes the rare fails count as much as the passes, which helps ranking but **inflates every probability** (a 2 % fail rate is treated as 50 %). That is a common, realistic source of mis-calibration.
"""), code(r"""
df = ws_ft_lots(seed=0)
X0 = prep(df)
mu0, sd0 = X0[df.lot < 12].mean(0), X0[df.lot < 12].std(0)
Z = (X0 - mu0) / sd0
Xf = np.c_[Z, Z[:, 0] ** 2, (df.idd_ws_ma.to_numpy() > 5.45).astype(float)]   # + vref^2 and the Idd flag
yb = df.ft_fail.to_numpy()
lot = df.lot.to_numpy()
tr, ca, te = lot < 12, (lot >= 12) & (lot < 18), lot >= 18
clf = LogisticRegression(class_weight="balanced", max_iter=5000).fit(Xf[tr], yb[tr])
s_ca, s_te = clf.decision_function(Xf[ca]), clf.decision_function(Xf[te])   # logit scores
p_ca, p_te = clf.predict_proba(Xf[ca])[:, 1], clf.predict_proba(Xf[te])[:, 1]
print(f"dies train/cal/test: {tr.sum()}/{ca.sum()}/{te.sum()}, fails: {yb[tr].sum()}/{yb[ca].sum()}/{yb[te].sum()}")
print(f"test AUC {roc_auc_score(yb[te], p_te):.3f}; mean predicted p {p_te.mean():.3f} vs real fail rate {yb[te].mean():.3f}")
"""), md(r"""
### 3.2 Reliability diagram, ECE and the Brier decomposition
"""), code(r"""
def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = [(b, (k == b).sum(), p[k == b].mean(), y[k == b].mean()) for b in range(bins) if (k == b).any()]
    return pd.DataFrame(rows, columns=["bin", "n", "mean_p", "fail_rate"])
def brier_decomp(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    yb_ = y.mean(); rel = res = 0.0
    for b in range(bins):
        m = k == b
        if m.any():
            rel += m.sum() * (p[m].mean() - y[m].mean()) ** 2
            res += m.sum() * (y[m].mean() - yb_) ** 2
    return rel / len(y), res / len(y), yb_ * (1 - yb_)
print(reliability(p_te, yb[te]).to_string(index=False))
e_raw = ece(p_te, yb[te])
print(f"ECE (10 bins) of the balanced logistic on the test lots: {e_raw:.4f}")
# exact Brier identity when the forecast takes one value per bin: round p to the bin centre
pr = (np.clip(np.floor(p_te * 10), 0, 9) + 0.5) / 10
rel, res, unc = brier_decomp(pr, yb[te])
bs = brier_score_loss(yb[te], pr)
print(f"Brier {bs:.6f} = REL {rel:.6f} - RES {res:.6f} + UNC {unc:.6f} = {rel - res + unc:.6f}")
check("Brier identity is exact for binned forecasts", rel - res + unc, bs, tol=1e-12)
check("from-scratch Brier = sklearn brier_score_loss", np.mean((p_te - yb[te]) ** 2), brier_score_loss(yb[te], p_te), tol=1e-12)
"""), md(r"""
### 3.3 Platt scaling (damped Newton) and isotonic regression (PAV), vs sklearn
sklearn's `CalibratedClassifierCV(FrozenEstimator(clf), method=...)` fits the calibrator on `clf.decision_function` of the calibration set (the frozen model is not refitted). Our `platt_fit` uses Platt's smoothed targets exactly as sklearn does, so the two must agree to round-off.
"""), code(r"""
A, B = platt_fit(s_ca, yb[ca])
a_sk, b_sk = _sigmoid_calibration(s_ca, yb[ca])            # sklearn convention: p = 1/(1+exp(a s + b))
p_platt = 1 / (1 + np.exp(-(A * s_te + B)))
cal_sig = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid").fit(Xf[ca], yb[ca])
d_platt = np.abs(cal_sig.predict_proba(Xf[te])[:, 1] - p_platt).max()
print(f"Platt from scratch A={A:.6f}, B={B:.6f}; sklearn A={-a_sk:.6f}, B={-b_sk:.6f}; max |dp| on test = {d_platt:.2e}")
o = np.argsort(s_ca)
fit_iso = pav(yb[ca][o])                                  # isotonic fit on the sorted calibration scores
p_iso = np.interp(s_te, s_ca[o], fit_iso)                 # sklearn interpolates linearly and clips outside
cal_iso = CalibratedClassifierCV(FrozenEstimator(clf), method="isotonic").fit(Xf[ca], yb[ca])
d_iso = np.abs(cal_iso.predict_proba(Xf[te])[:, 1] - p_iso).max()
d_iso_fit = np.abs(IsotonicRegression(out_of_bounds="clip").fit(s_ca, yb[ca]).predict(s_ca[o]) - fit_iso).max()
print(f"isotonic: PAV vs IsotonicRegression max diff {d_iso_fit:.2e}; vs CalibratedClassifierCV on test {d_iso:.2e}; "
      f"{len(np.unique(fit_iso))} steps from {yb[ca].sum()} fails")
check("Platt from scratch = sklearn sigmoid calibration", d_platt, 0.0, tol=1e-6)
check("PAV from scratch = sklearn isotonic", d_iso, 0.0, tol=1e-9)
for name, p in [("raw (balanced)", p_te), ("Platt", p_platt), ("isotonic", p_iso)]:
    print(f"{name:15s} ECE {ece(p, yb[te]):.4f}  Brier {brier_score_loss(yb[te], p):.5f}  AUC {roc_auc_score(yb[te], p):.4f}  mean p {p.mean():.4f}")
check("Platt lowers the ECE", bool(ece(p_platt, yb[te]) < ece(p_te, yb[te])), True)
check("Platt keeps the AUC (monotone map)", roc_auc_score(yb[te], p_platt), roc_auc_score(yb[te], p_te), tol=1e-12)
fig, ax = new_figure("Reliability diagram, test lots 18-23", "mean predicted p (bin)", "observed FT fail rate (bin)")
for name, p in [("raw (balanced)", p_te), ("Platt", p_platt), ("isotonic", p_iso)]:
    r = reliability(p, yb[te])
    ax.plot(r.mean_p, r.fail_rate, "o-", label=f"{name}, ECE {ece(p, yb[te]):.3f}")
ax.plot([0, 1], [0, 1], "k:", lw=1); ax.legend(fontsize=8); plt.show()
"""), md(r"""
### 3.4 Bootstrap CI of AUC and capture: die-level vs cluster (lot) bootstrap
`auc_rank` computes the AUC as the Mann-Whitney statistic $\frac{\sum_{i:y=1}\mathrm{rank}_i - n_1(n_1+1)/2}{n_1 n_0}$ (it equals `roc_auc_score`, including ties). We score the test lots with an XGBoost screen (trained on lots 0-17, device printed above), then bootstrap.
"""), code(r"""
gbm = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, device=DEVICE,
                        tree_method="hist", random_state=0).fit(X0[~te], yb[~te])
g_te = gbm.predict_proba(X0[te])[:, 1]
y_te, lot_te = yb[te], lot[te]
check("rank AUC = sklearn roc_auc_score", auc_rank(g_te, y_te), roc_auc_score(y_te, g_te), tol=1e-12)
t_screen = np.quantile(g_te, 0.97)                      # reject the top 3 % of scores
def capture(p, y):
    return np.sum((p >= t_screen) & (y == 1)) / max(y.sum(), 1)
rng = np.random.default_rng(0)
B_ = 1000
die_auc, die_cap, lot_auc, lot_cap = [], [], [], []
lots_u = np.unique(lot_te)
idx_by_lot = {L: np.flatnonzero(lot_te == L) for L in lots_u}
for b in range(B_):
    i = rng.integers(0, len(y_te), len(y_te))           # die bootstrap
    die_auc.append(auc_rank(g_te[i], y_te[i])); die_cap.append(capture(g_te[i], y_te[i]))
    j = np.concatenate([idx_by_lot[L] for L in rng.choice(lots_u, len(lots_u), replace=True)])   # lot bootstrap
    lot_auc.append(auc_rank(g_te[j], y_te[j])); lot_cap.append(capture(g_te[j], y_te[j]))
ci = lambda v: np.percentile(v, [2.5, 97.5])
print(f"AUC {auc_rank(g_te, y_te):.3f}: die CI {ci(die_auc).round(3)}, lot CI {ci(lot_auc).round(3)}")
print(f"capture {capture(g_te, y_te):.3f}: die CI {ci(die_cap).round(3)}, lot CI {ci(lot_cap).round(3)}")
sp = stats.bootstrap((g_te, y_te), lambda s_, y_: auc_rank(s_, y_), paired=True, vectorized=False, n_resamples=1000,
                     method="percentile", random_state=1)
lo_sp, hi_sp = sp.confidence_interval
w_die, w_sp = np.ptp(ci(die_auc)), hi_sp - lo_sp
print(f"scipy.stats.bootstrap (die level, percentile): [{lo_sp:.3f}, {hi_sp:.3f}] width {w_sp:.3f} vs ours {w_die:.3f}")
check("die-level CI width matches scipy.stats.bootstrap within 25 %", bool(abs(w_die / w_sp - 1) < 0.25), True)
"""), md(r"""
With only 6 test lots the lot bootstrap is itself rough (6 clusters), but it is the honest direction: the die-level CI treats 2400 dies as 2400 independent experiments, while the lot effect makes them closer to 6. With few lots, report the per-lot values next to the CI.
"""), md(r"""
### 3.5 Prediction interval of a linear model, vs statsmodels
Regress FT vref on the WS tests (lots 0-11), then compute the 90 % prediction interval for test dies from the formula of 2.5 and compare with `statsmodels` `get_prediction(...).summary_frame(alpha=0.1)` (`obs_ci_lower/upper`).
"""), code(r"""
import statsmodels.api as sm
yr = df.ft_vref_mv.to_numpy()
Xd = np.c_[np.ones(len(Z)), Z]
beta = np.linalg.lstsq(Xd[tr], yr[tr], rcond=None)[0]
n_, p_ = Xd[tr].shape
s2 = np.sum((yr[tr] - Xd[tr] @ beta) ** 2) / (n_ - p_)
XtXi = np.linalg.inv(Xd[tr].T @ Xd[tr])
h0 = np.einsum("ij,jk,ik->i", Xd[te], XtXi, Xd[te])
tq = stats.t.ppf(0.95, n_ - p_)
pi_lo, pi_hi = Xd[te] @ beta - tq * np.sqrt(s2 * (1 + h0)), Xd[te] @ beta + tq * np.sqrt(s2 * (1 + h0))
ci_half = tq * np.sqrt(s2 * h0)
sf = sm.OLS(yr[tr], Xd[tr]).fit().get_prediction(Xd[te]).summary_frame(alpha=0.1)
d_pi = max(np.abs(sf.obs_ci_lower.to_numpy() - pi_lo).max(), np.abs(sf.obs_ci_upper.to_numpy() - pi_hi).max())
print(f"max |PI from scratch - statsmodels| = {d_pi:.2e} mV; mean PI half width {np.mean(pi_hi - pi_lo) / 2:.3f} mV, "
      f"mean CI-of-mean half width {ci_half.mean():.4f} mV")
cov_pi = np.mean((yr[te] >= pi_lo) & (yr[te] <= pi_hi))
print(f"coverage of the 90 % PI on the test lots: {cov_pi:.3f}")
check("prediction interval = statsmodels obs_ci", d_pi, 0.0, tol=1e-8)
check("the CI of the mean is far narrower than the PI (it ignores the die's own noise)", bool(ci_half.mean() < 0.2 * np.mean(pi_hi - pi_lo) / 2), True)
"""), md(r"""
### 3.6 Split conformal from scratch: the coverage guarantee and the $(n+1)$ quantile
First a **pure exchangeable** check: many random splits of i.i.d. residual scores. With $n = 19$ and $\alpha = 0.1$, $k = \lceil 20\cdot 0.9\rceil = 18$, and the theory says the coverage is exactly $18/20 = 0.90$; the naive empirical quantile (`np.quantile(..., 0.9)` interpolates between the 17th and 18th scores) under-covers.
"""), code(r"""
rng = np.random.default_rng(1)
n_cal, alpha, R = 19, 0.1, 20000
S = np.abs(rng.standard_t(3, size=(R, n_cal + 1)))       # heavy-tailed scores: the guarantee needs no distribution
q_conf = np.array([conformal_q(row[:n_cal], alpha) for row in S])
q_naive = np.quantile(S[:, :n_cal], 1 - alpha, axis=1)
cov_conf, cov_naive = np.mean(S[:, n_cal] <= q_conf), np.mean(S[:, n_cal] <= q_naive)
k = int(np.ceil((n_cal + 1) * (1 - alpha)))
print(f"k = {k}; theory {k / (n_cal + 1):.4f}; conformal coverage {cov_conf:.4f}; naive quantile {cov_naive:.4f}")
check("conformal coverage = k/(n+1) (20000 repeats)", cov_conf, k / (n_cal + 1), tol=0.01)
check("naive quantile under-covers", bool(cov_naive < 1 - alpha), True)
check("n=8, alpha=0.1 gives an infinite interval", bool(np.isinf(conformal_q(np.arange(8.0), 0.1))), True)
"""), md(r"""
Now on the dies. **Random die split** (train, calibration and test dies drawn from the same lots): exchangeable, so the guarantee holds. Then the realistic **time split** (calibrate on lots 12-17, test on lots 18-23): the lot offsets make lots differ, and coverage of a new lot can fall below target.
"""), code(r"""
lin = LinearRegression().fit(Z[tr], yr[tr])
alpha = 0.1
rng = np.random.default_rng(2)
idx_rest = np.flatnonzero(~tr)
cov_rand = []
for r in range(200):
    perm = rng.permutation(idx_rest)
    c_i, t_i = perm[: len(perm) // 2], perm[len(perm) // 2:]
    q = conformal_q(np.abs(yr[c_i] - lin.predict(Z[c_i])), alpha)
    cov_rand.append(np.mean(np.abs(yr[t_i] - lin.predict(Z[t_i])) <= q))
q_time = conformal_q(np.abs(yr[ca] - lin.predict(Z[ca])), alpha)
res_te = np.abs(yr[te] - lin.predict(Z[te]))
cov_lot = pd.Series(res_te <= q_time).groupby(lot[te]).mean()
print(f"random die split: mean coverage {np.mean(cov_rand):.4f} over 200 splits (target {1 - alpha})")
print(f"time split: q = {q_time:.3f} mV, overall coverage {np.mean(res_te <= q_time):.4f}; per test lot:")
print(cov_lot.round(3).to_string())
check("random die split covers on average (exchangeable)", bool(np.mean(cov_rand) >= 1 - alpha - 0.005), True)
"""), md(r"""
### 3.7 Conformalised quantile regression (CQR)
The FT vref noise grows with leakage, so a constant $\pm\hat q$ is too wide for quiet dies and too narrow for leaky ones. CQR with two quantile gradient-boosting models fixes the *shape*; the conformal step fixes the *level*. Random die split, so the comparison of widths is not confused with lot shift.
"""), code(r"""
rng = np.random.default_rng(3)
perm = rng.permutation(len(yr))
i_tr, i_ca, i_te = perm[:4000], perm[4000:6800], perm[6800:]
gq = dict(n_estimators=150, max_depth=3, learning_rate=0.05, min_samples_leaf=40, random_state=0)
q_lo = GradientBoostingRegressor(loss="quantile", alpha=alpha / 2, **gq).fit(Z[i_tr], yr[i_tr])
q_hi = GradientBoostingRegressor(loss="quantile", alpha=1 - alpha / 2, **gq).fit(Z[i_tr], yr[i_tr])
E = np.maximum(q_lo.predict(Z[i_ca]) - yr[i_ca], yr[i_ca] - q_hi.predict(Z[i_ca]))
Q = conformal_q(E, alpha)
lo_c, hi_c = q_lo.predict(Z[i_te]) - Q, q_hi.predict(Z[i_te]) + Q
lin2 = LinearRegression().fit(Z[i_tr], yr[i_tr])
q_sc = conformal_q(np.abs(yr[i_ca] - lin2.predict(Z[i_ca])), alpha)
cov_cqr = np.mean((yr[i_te] >= lo_c) & (yr[i_te] <= hi_c))
cov_sc = np.mean(np.abs(yr[i_te] - lin2.predict(Z[i_te])) <= q_sc)
leak = np.abs(Z[i_te, 1])
terc = np.digitize(leak, np.quantile(leak, [1 / 3, 2 / 3]))
tab = pd.DataFrame({"|z_leak| tercile": ["low", "mid", "high"],
                    "split conformal width": [2 * q_sc] * 3,
                    "CQR width": [np.mean((hi_c - lo_c)[terc == g]) for g in range(3)],
                    "split conformal cover": [np.mean((np.abs(yr[i_te] - lin2.predict(Z[i_te])) <= q_sc)[terc == g]) for g in range(3)],
                    "CQR cover": [np.mean(((yr[i_te] >= lo_c) & (yr[i_te] <= hi_c))[terc == g]) for g in range(3)]})
print(f"overall coverage: split conformal {cov_sc:.3f}, CQR {cov_cqr:.3f} (target {1 - alpha}); Q = {Q:.3f}")
print(tab.round(3).to_string(index=False))
check("CQR covers at least 1 - alpha - 0.02", bool(cov_cqr >= 1 - alpha - 0.02), True)
check("CQR is narrower for low-leakage dies than for high-leakage dies", bool(tab["CQR width"].iloc[0] < tab["CQR width"].iloc[2]), True)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it: when does the guarantee hold?
* **Exchangeability is the only assumption** of conformal prediction, and it is about the *calibration dies and the new die together*. Train/calibrate/test drawn at random from the same lots: satisfied. Calibrate on old lots, predict a new lot: satisfied only if lots are themselves exchangeable (no trend, no process change).
* **Marginal, not conditional.** $P(Y\in C)\ge 1-\alpha$ is an average over dies. A sub-group (high leakage, one wafer, one lot) can be under-covered while the average is fine (Part 3.7). Conditional coverage per group needs **Mondrian (group-wise) conformal**: one $\hat q$ per group, each with its own $(n_g+1)$ quantile.
* **Lot shift.** A process change after lot 17 (FT vref +0.8 mV, noise x1.3) breaks exchangeability: the calibration scores come from the old process, so $\hat q$ is too small. Repair: **recalibrate on the newest data** (e.g. the first wafer of every new lot is fully FT-tested and becomes the calibration set for the rest of the lot).
"""), code(r"""
def shift_coverage(shift_mv, shift_scale, alpha=0.1, seed=0):
    d = ws_ft_lots(seed=seed, shift_from=18, shift_mv=shift_mv, shift_scale=shift_scale)
    Zs = (prep(d) - mu0) / sd0
    ys, ls, wf = d.ft_vref_mv.to_numpy(), d.lot.to_numpy(), d.wafer.to_numpy()
    m = LinearRegression().fit(Zs[ls < 12], ys[ls < 12])
    r = np.abs(ys - m.predict(Zs))
    q_old = conformal_q(r[(ls >= 12) & (ls < 18)], alpha)
    out = []
    for L in range(18, 24):
        in_lot = ls == L
        first_wafer = in_lot & (wf == wf[in_lot].min())
        rest = in_lot & ~first_wafer
        q_new = conformal_q(r[first_wafer], alpha)        # recalibrate on the lot's first wafer (100 dies)
        out.append((L, np.mean(r[rest] <= q_old), np.mean(r[rest] <= q_new), q_old, q_new))
    return pd.DataFrame(out, columns=["lot", "cover old q", "cover recal q", "q old", "q recal"])
for sh, sc in [(0.0, 0.0), (0.8, 0.3)]:
    t_ = shift_coverage(sh, sc)
    print(f"shift +{sh} mV, noise x{1 + sc}: mean coverage old q {t_['cover old q'].mean():.3f}, "
          f"recalibrated per lot {t_['cover recal q'].mean():.3f}")
tab_shift = shift_coverage(0.8, 0.3)
print(tab_shift.round(3).to_string(index=False))
check("lot shift breaks the old calibration (coverage < 0.8)", bool(tab_shift["cover old q"].mean() < 0.8), True)
check("recalibrating on the first wafer restores coverage (> 0.85)", bool(tab_shift["cover recal q"].mean() > 0.85), True)
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what each method needs
| Method | Needs | Prepare |
|---|---|---|
| Calibration (Platt / isotonic) | a **calibration set never used to fit the model**, with enough fails | Platt: 2 parameters, fine with 20-50 fails. Isotonic: hundreds of fails, else steps on single dies. Use later lots than training (time order). |
| ECE / reliability diagram | many dies per bin | with rare fails use fewer bins or equal-count bins; always show the counts $n_b$ |
| Bootstrap CI of a metric | the **unit of independence** | resample lots (or wafers) when dies share a lot effect; need >= 8-10 clusters for a stable interval |
| Linear prediction interval | Gaussian, constant-variance residuals | check a residual vs fitted plot; log-transform leakage-type tests |
| Split conformal / CQR | exchangeable calibration and future dies; $n \ge 1/\alpha$ calibration dies (better > 500) | calibrate on data that look like tomorrow's (recent lots, same tester); refresh after process changes |
| Ensembles / MC dropout | standardised inputs (NN), a few seeds | same preprocessing for every member; no guarantee, only a ranking of "how unusual" |
| DPPM bound | count of escapes $k$ and shipped $n$ | $n$ must be the dies the claim is about (not all tested dies) |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version
**`CalibratedClassifierCV(estimator, method, cv, ensemble)`**
* `estimator`: the fitted model. Wrap it as `FrozenEstimator(model)` to calibrate an already-trained screen on a separate calibration set (recommended for lot-split data: you control which lots calibrate).
* `method="sigmoid"` (Platt, 2 parameters; recommended for rare fails) or `"isotonic"` (non-parametric; only with hundreds of fails).
* `cv`: when the estimator is *not* frozen, the number of folds used to fit model + calibrator. A plain integer makes **random** folds: with lots use a `GroupKFold` iterator instead, else the calibrator sees lot information leaked across folds.
* `ensemble=True` (default with cv): averages the calibrated fold models; `False` refits one model on all data and calibrates it on the out-of-fold predictions.
**`GradientBoostingRegressor(loss="quantile", alpha=tau)`**: fits the $\tau$-quantile with the pinball loss. `n_estimators=150`, `max_depth=3`, `learning_rate=0.05` (small steps, robust), `min_samples_leaf=40` (a quantile at 5 % needs many dies per leaf, else the leaf quantile is one die). Fit one model per quantile.
**Keras deep ensemble and MC dropout** (TensorFlow, GPU first). A small MLP regresses FT vref on the six WS tests. `Dense(32, relu)` x 2 with `Dropout(0.1)`: small, since the true relation is nearly linear. `Adam(1e-2)`, 40 epochs, batch 256: enough to converge on 4800 dies in a few seconds. **Ensemble:** 5 seeds. **MC dropout:** call the model with `training=True` 50 times, so dropout stays on. We first check that a NumPy forward pass with the Keras weights reproduces `model(x, training=False)`, and that NumPy inverted dropout reproduces the MC-dropout mean.
"""), code(r"""
import tensorflow as tf
tf.config.experimental.enable_tensor_float_32_execution(False)   # exact float32 matmuls
GPUS = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPUs:", GPUS)
if not GPUS:
    print("WARNING: NO GPU VISIBLE - Keras runs on the CPU (same results, slower).")
def make_net(seed, rate=0.1):
    tf.keras.utils.set_random_seed(seed)
    m = tf.keras.Sequential([tf.keras.Input((Z.shape[1],)), tf.keras.layers.Dense(32, activation="relu"),
                             tf.keras.layers.Dropout(rate), tf.keras.layers.Dense(32, activation="relu"),
                             tf.keras.layers.Dropout(rate), tf.keras.layers.Dense(1)])
    m.compile(tf.keras.optimizers.Adam(1e-2), "mse")
    return m
ym = yr[tr].mean()
tr_nn = lot < 12
nets = []
for seed in range(5):
    m = make_net(seed)
    m.fit(Z[tr_nn].astype("float32"), (yr[tr_nn] - ym).astype("float32"), epochs=40, batch_size=256, verbose=0)
    nets.append(m)
dev = "GPU" if GPUS else "CPU"   # Keras places every layer on the first GPU when one is visible
print("trained on:", dev)
Zt = Z[te].astype("float32")
W = [w.numpy() for w in nets[0].weights]
h = np.maximum(Zt @ W[0] + W[1], 0); h = np.maximum(h @ W[2] + W[3], 0); out_np = h @ W[4] + W[5]
out_tf = nets[0](Zt, training=False).numpy()
d_fw = np.abs(out_np - out_tf).max()
print(f"NumPy forward vs Keras (training=False): max |diff| = {d_fw:.2e}")
check("NumPy forward = Keras forward", d_fw, 0.0, tol=1e-4)
rng = np.random.default_rng(0)
def np_mc(x, T=200, rate=0.1):
    outs = []
    for _ in range(T):
        a = np.maximum(x @ W[0] + W[1], 0) * (rng.uniform(size=(len(x), 32)) >= rate) / (1 - rate)
        a = np.maximum(a @ W[2] + W[3], 0) * (rng.uniform(size=(len(x), 32)) >= rate) / (1 - rate)
        outs.append(a @ W[4] + W[5])
    return np.array(outs)[..., 0]
x_few = Zt[:200]
mc_np = np_mc(x_few)
mc_tf = np.array([nets[0](x_few, training=True).numpy()[:, 0] for _ in range(200)])
d_mc = np.abs(mc_np.mean(0) - mc_tf.mean(0)).mean()
print(f"MC-dropout mean, NumPy vs Keras (200 passes each): mean |diff| = {d_mc:.4f} mV; "
      f"sd NumPy {mc_np.std(0).mean():.4f} vs Keras {mc_tf.std(0).mean():.4f}")
check("NumPy MC dropout reproduces Keras MC dropout (mean)", bool(d_mc < 0.05), True)
check("NumPy MC dropout reproduces Keras MC dropout (sd within 15 %)", bool(abs(mc_np.std(0).mean() / mc_tf.std(0).mean() - 1) < 0.15), True)
"""), code(r"""
# epistemic signal: in-distribution test dies vs dies far outside the training range (vref and Idd +6 sd, a new process corner)
Z_far = Zt.copy(); Z_far[:, [0, 3]] += 6.0
def ens_sd(x):
    P = np.array([n_(x, training=False).numpy()[:, 0] for n_ in nets])
    return P.mean(0), P.std(0)
def mc_sd(x, T=50):
    P = np.array([nets[0](x, training=True).numpy()[:, 0] for _ in range(T)])
    return P.mean(0), P.std(0)
mu_in, sd_in = ens_sd(Zt); mu_far, sd_far = ens_sd(Z_far)
_, mc_in = mc_sd(Zt); _, mc_far = mc_sd(Z_far)
alea = np.std(yr[te] - ym - mu_in)
print(f"aleatoric (residual sd) {alea:.3f} mV")
print(f"ensemble sd: in-distribution {sd_in.mean():.4f} mV, far (vref, Idd +6 sd) {sd_far.mean():.4f} mV")
print(f"MC-dropout sd: in-distribution {mc_in.mean():.4f} mV, far {mc_far.mean():.4f} mV")
check("ensemble spread grows outside the training data", bool(sd_far.mean() > 1.5 * sd_in.mean()), True)
check("MC-dropout spread grows outside the training data", bool(mc_far.mean() > 2 * mc_in.mean()), True)
check("in-distribution the epistemic sd is small next to the aleatoric sd", bool(sd_in.mean() < alea / 3), True)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check you can run)
1. **Calibrating on the training data.** The model has seen those dies, its scores there are over-confident; the calibrator learns the wrong map. *Check:* fit Platt on training scores and on calibration-lot scores; compare the test ECE.
2. **ECE depends on the binning.** With 50 fails in 2400 dies, 10 equal-width bins leave most fails in 1-2 bins. *Check:* report ECE for 5, 10 and 20 bins.
3. **Die-level bootstrap on lot data.** Too narrow when lots differ (Part 3.4). *Check:* compare die vs lot bootstrap widths; list the per-lot metric.
4. **Conformal after a process change.** Coverage collapses silently (Part 4). *Check:* monitor the coverage on the fully tested first wafer of each lot; alarm below $1-\alpha$ minus a binomial margin.
5. **MC dropout as a calibrated interval.** Its spread is not a coverage-guaranteed interval and depends on the dropout rate you chose. *Check:* the coverage of $\hat\mu \pm 1.645\,\mathrm{sd}_{MC}$ on the test lots.
"""), code(r"""
deep = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, device=DEVICE, tree_method="hist",
                         random_state=0).fit(X0[tr], yb[tr])            # a flexible model that memorises its training dies
m_tr, m_ca, m_te = (deep.predict(X0[i], output_margin=True) for i in (tr, ca, te))
A_tr, B_tr = platt_fit(m_tr, yb[tr]); A_ca, B_ca = platt_fit(m_ca, yb[ca])
p_bad, p_good = 1 / (1 + np.exp(-(A_tr * m_te + B_tr))), 1 / (1 + np.exp(-(A_ca * m_te + B_ca)))
print(f"1. deep XGBoost, test ECE: Platt fitted on its training lots {ece(p_bad, yb[te]):.4f} (A = {A_tr:.2f}) vs on "
      f"calibration lots {ece(p_good, yb[te]):.4f} (A = {A_ca:.2f}); mean p {p_bad.mean():.4f} / {p_good.mean():.4f} vs fail rate {yb[te].mean():.4f}")
check("calibrating on training scores is worse than on held-out lots", bool(ece(p_bad, yb[te]) > ece(p_good, yb[te])), True)
print("2. ECE of the Platt output vs number of bins:", {b: round(ece(p_platt, yb[te], b), 4) for b in (5, 10, 20)})
print(f"3. AUC CI widths: die {np.ptp(ci(die_auc)):.3f}, lot {np.ptp(ci(lot_auc)):.3f}")
print(f"4. coverage after the shift with the old q: {tab_shift['cover old q'].mean():.3f}")
cov_mc = np.mean(np.abs(yr[te] - ym - mu_in) <= 1.645 * mc_in)
print(f"5. coverage of mean +- 1.645 sd_MC (nominal 90 %): {cov_mc:.3f}")
check("MC-dropout sd alone badly under-covers (< 0.5)", bool(cov_mc < 0.5), True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to electronics: guard-banding and the uncertainty of DPPM
### 8.1 Classic guard-band for measurement uncertainty
The FT vref spec is $[\mathrm{LSL}, \mathrm{USL}] = [1246.5, 1253.5]$ mV. The tester reads $m = v + e$ with $e\sim N(0, \sigma_m^2)$. A die with true $v$ just above USL can read below USL and ship. Tighten the **test limit** to $\mathrm{USL} - z_{1-\beta}\sigma_m$: a die exactly at USL then passes with probability at most $\beta$.
### 8.2 Guard-band with a prediction interval: skip FT vref safely
Predict FT vref from WS and build a conformal interval $C(x)$. **Ship without the FT vref test** only if $C(x)\subset[\mathrm{LSL}, \mathrm{USL}]$; else test it. An escape needs $y\notin$ spec while $C(x)\subset$ spec, hence $y \notin C(x)$, so $P(\text{escape}) \le P(Y\notin C) \le \alpha$ (marginally, if exchangeable). With CQR the leaky dies get wide intervals and are routed to test. Then quote the DPPM of the skipped dies with a Clopper-Pearson upper bound.
"""), code(r"""
LSL, USL = 1246.5, 1253.5
sig_m, beta_ = 0.3, 0.01
lim = USL - stats.norm.ppf(1 - beta_) * sig_m
print(f"8.1 test limit = {USL} - {stats.norm.ppf(1 - beta_):.3f} x {sig_m} = {lim:.3f} mV; "
      f"P(pass | true = USL) = {stats.norm.cdf(lim, USL, sig_m):.4f}")
check("guard-banded limit passes a die at USL with probability beta", stats.norm.cdf(lim, USL, sig_m), beta_, tol=1e-9)
# 8.2 CQR trained on lots 0-11, calibrated on lots 12-17, applied to lots 18-23 (time order)
alpha_g = 0.01
qlo = GradientBoostingRegressor(loss="quantile", alpha=alpha_g / 2, **gq).fit(Z[tr], yr[tr])
qhi = GradientBoostingRegressor(loss="quantile", alpha=1 - alpha_g / 2, **gq).fit(Z[tr], yr[tr])
Eg = np.maximum(qlo.predict(Z[ca]) - yr[ca], yr[ca] - qhi.predict(Z[ca]))
Qg = conformal_q(Eg, alpha_g)
lo_g, hi_g = qlo.predict(Z[te]) - Qg, qhi.predict(Z[te]) + Qg
skip = (lo_g >= LSL) & (hi_g <= USL)
out_spec = (yr[te] < LSL) | (yr[te] > USL)
esc = int(np.sum(skip & out_spec))
n_skip = int(skip.sum())
print(f"8.2 alpha {alpha_g}: Q = {Qg:.3f} mV; FT vref test skipped for {skip.mean():.1%} of {te.sum()} dies; "
      f"out-of-spec dies {out_spec.sum()}, of which caught by testing {np.sum(~skip & out_spec)}, escapes {esc}")
dppm_hat, dppm_up = 1e6 * esc / n_skip, 1e6 * cp_upper(esc, n_skip)
print(f"DPPM of the skipped dies: point {dppm_hat:.0f}, 95 % upper bound {dppm_up:.0f}")
check("escape rate of skipped dies is below alpha", bool(esc / max(n_skip, 1) <= alpha_g), True)
print("Note: the escape rate is bounded by alpha only on average; the DPPM claim is the upper bound, which shrinks only with more skipped dies.")
"""), md(r"""
### 8.3 How sure is a DPPM number?
`cp_upper(k, n)` is the Beta quantile of 2.9; we check it against `statsmodels.stats.proportion.proportion_confint(method="beta")` (two-sided at level $2\gamma$, whose upper end is the one-sided bound). Then the rule of three and the sample size needed for a 100-DPPM claim.
"""), code(r"""
from statsmodels.stats.proportion import proportion_confint
for k_, n_d in [(0, 30000), (2, 50000), (5, 20000)]:
    up_sm = proportion_confint(k_, n_d, alpha=0.10, method="beta")[1]
    print(f"k={k_}, n={n_d}: point {1e6 * k_ / n_d:.0f} DPPM, 95 % upper {1e6 * cp_upper(k_, n_d):.1f} DPPM "
          f"(statsmodels {1e6 * up_sm:.1f}); rule of three for k=0: {3e6 / n_d:.1f}")
    check(f"Clopper-Pearson upper bound k={k_}", cp_upper(k_, n_d), up_sm, tol=1e-10)
n_need = int(np.ceil(np.log(0.05) / np.log(1 - 1e-4)))
print(f"dies with zero fails needed to claim < 100 DPPM at 95 %: {n_need}")
check("n needed for 100 DPPM", n_need, 29956)
"""), md(r"""
**Take-aways.** (1) Report calibration (ECE with counts, reliability diagram) next to AUC whenever a probability is used as a probability. (2) Bootstrap by lot. (3) Use conformal intervals for guaranteed coverage, CQR for the right shape, and recalibrate after every process change. (4) A DPPM without its upper bound is not a claim. The graded assignment rebuilds each tool.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
warnings.filterwarnings("ignore", message=".*device.*")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.calibration import _sigmoid_calibration
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint
from dslearn.data_m44_m45 import ws_ft_lots, FEATS
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m44_uncertainty")
df = ws_ft_lots(seed=5)
X0 = df[FEATS].to_numpy(float).copy(); X0[:, 1] = np.log(X0[:, 1])
lot = df.lot.to_numpy(); yb = df.ft_fail.to_numpy(); yr = df.ft_vref_mv.to_numpy()
tr, ca, te = lot < 12, (lot >= 12) & (lot < 18), lot >= 18
Z = (X0 - X0[tr].mean(0)) / X0[tr].std(0)
Xf = np.c_[Z, Z[:, 0] ** 2, (df.idd_ws_ma.to_numpy() > 5.45).astype(float)]
clf = LogisticRegression(class_weight="balanced", max_iter=5000).fit(Xf[tr], yb[tr])
s_ca, s_te = clf.decision_function(Xf[ca]), clf.decision_function(Xf[te])
p_te = clf.predict_proba(Xf[te])[:, 1]
print(f"dies {len(df)}, fails train/cal/test {yb[tr].sum()}/{yb[ca].sum()}/{yb[te].sum()}")
"""
TASKS = [
    (r"""**Task 1 (ECE).** Write `ece(p, y, bins=10)`: equal-width bins on $[0,1]$ (a value exactly 1.0 goes in the last bin; use `np.clip(np.digitize(p, edges[1:-1]), 0, bins-1)`), $\sum_b \frac{n_b}{n}|\bar y_b - \bar p_b|$ over non-empty bins. Then store `ece_raw = ece(p_te, yb[te])`.""",
     "def ece(p, y, bins=10):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nece_raw = None",
     "def ece(p, y, bins=10):\n    edges = np.linspace(0, 1, bins + 1)\n    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)\n    return sum((k == b).mean() * abs(y[k == b].mean() - p[k == b].mean()) for b in range(bins) if (k == b).any())\n\n\nece_raw = ece(p_te, yb[te])",
     r"""def _ece(p, y, bins=10):
    k = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return sum((k == b).mean() * abs(y[k == b].mean() - p[k == b].mean()) for b in range(bins) if (k == b).any())
check_function("T1 ece", ece, [((np.array([0.1, 0.2, 0.9, 1.0]), np.array([0, 0, 1, 1])), 0.1),
                               ((np.array([0.05, 0.55, 0.56]), np.array([1, 0, 1]), 2), _ece(np.array([0.05, 0.55, 0.56]), np.array([1, 0, 1]), 2))], tol=1e-9)
check("T1 ece_raw", ece_raw, _ece(p_te, yb[te]), tol=1e-9)"""),
    (r"""**Task 2 (Brier decomposition).** Round the test probabilities to bin centres, `pr = (np.clip(np.floor(p_te * 10), 0, 9) + 0.5) / 10`, and compute `rel`, `res`, `unc` (Part 2.2, 10 bins) and `brier = np.mean((pr - yb[te])**2)`.""",
     "pr = (np.clip(np.floor(p_te * 10), 0, 9) + 0.5) / 10\nrel = res = unc = brier = None  # YOUR CODE HERE",
     "pr = (np.clip(np.floor(p_te * 10), 0, 9) + 0.5) / 10\ny_ = yb[te]\nrel = res = 0.0\nfor v in np.unique(pr):\n    m = pr == v\n    rel += m.sum() * (v - y_[m].mean()) ** 2\n    res += m.sum() * (y_[m].mean() - y_.mean()) ** 2\nrel, res = rel / len(y_), res / len(y_)\nunc = y_.mean() * (1 - y_.mean())\nbrier = np.mean((pr - y_) ** 2)",
     r"""_y = yb[te]; _pr = (np.clip(np.floor(p_te * 10), 0, 9) + 0.5) / 10
_rel = sum((_pr == v).sum() * (v - _y[_pr == v].mean()) ** 2 for v in np.unique(_pr)) / len(_y)
check("T2 rel", rel, _rel, tol=1e-10)
check("T2 unc", unc, _y.mean() * (1 - _y.mean()), tol=1e-12)
check("T2 identity brier = rel - res + unc", rel - res + unc, np.mean((_pr - _y) ** 2), tol=1e-12)"""),
    (r"""**Task 3 (Platt).** Write `platt_fit(s, y)` returning `(A, B)` so that $\tilde p = \sigma(As + B)$ minimises the cross-entropy against Platt's smoothed targets $t_+ = (N_++1)/(N_++2)$, $t_- = 1/(N_-+2)$ (Newton with step halving, Part 2.3). Fit it on `s_ca, yb[ca]`.""",
     "def platt_fit(s, y, iters=50):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nA, B = None, None",
     "def platt_fit(s, y, iters=50):\n    n1 = y.sum(); n0 = len(y) - n1\n    T = np.where(y == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))\n    A, B = 0.0, np.log((n1 + 1) / (n0 + 1))\n    nll = lambda a, b: np.sum(np.logaddexp(0, a * s + b) - T * (a * s + b))\n    for _ in range(iters):\n        p = 1 / (1 + np.exp(-(A * s + B)))\n        g = np.array([np.sum((p - T) * s), np.sum(p - T)])\n        w = p * (1 - p)\n        H = np.array([[np.sum(w * s * s), np.sum(w * s)], [np.sum(w * s), np.sum(w)]])\n        d = np.linalg.solve(H, g)\n        st = 1.0\n        while nll(A - st * d[0], B - st * d[1]) > nll(A, B) and st > 1e-8:\n            st /= 2\n        A, B = A - st * d[0], B - st * d[1]\n    return A, B\n\n\nA, B = platt_fit(s_ca, yb[ca])",
     r"""_a, _b = _sigmoid_calibration(s_ca, yb[ca])
check("T3 A = sklearn Platt slope", A, -_a, tol=1e-5)
check("T3 B = sklearn Platt intercept", B, -_b, tol=1e-5)"""),
    (r"""**Task 4 (PAV).** Write `pav(y)` returning the isotonic (non-decreasing) least-squares fit of the sequence `y` (pool adjacent violators). Then `iso_fit = pav(yb[ca][np.argsort(s_ca)])`.""",
     "def pav(y):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\niso_fit = None",
     "def pav(y):\n    vals, cnt = [], []\n    for v in np.asarray(y, float):\n        vals.append(v); cnt.append(1)\n        while len(vals) > 1 and vals[-2] > vals[-1]:\n            v2, c2 = vals.pop(), cnt.pop(); v1, c1 = vals.pop(), cnt.pop()\n            vals.append((v1 * c1 + v2 * c2) / (c1 + c2)); cnt.append(c1 + c2)\n    return np.repeat(vals, cnt)\n\n\niso_fit = pav(yb[ca][np.argsort(s_ca)])",
     r"""check_function("T4 pav", pav, [(np.array([1.0, 3, 2, 4]), np.array([1.0, 2.5, 2.5, 4])), (np.array([3.0, 2, 1]), np.array([2.0, 2, 2]))], tol=1e-12)
_o = np.argsort(s_ca)
check_array("T4 iso_fit = sklearn IsotonicRegression", iso_fit, IsotonicRegression().fit(s_ca, yb[ca]).predict(s_ca[_o]), tol=1e-10)"""),
    (r"""**Task 5 (rank AUC).** Write `auc_rank(s, y)` with the Mann-Whitney formula (use `scipy.stats.rankdata`, which averages ties). Store `auc_te = auc_rank(p_te, yb[te])`.""",
     "def auc_rank(s, y):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nauc_te = None",
     "def auc_rank(s, y):\n    r = stats.rankdata(s)\n    n1 = y.sum(); n0 = len(y) - n1\n    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)\n\n\nauc_te = auc_rank(p_te, yb[te])",
     r"""check_function("T5 auc_rank with ties", auc_rank, [((np.array([0.1, 0.4, 0.4, 0.8]), np.array([0, 0, 1, 1])), 0.875)], tol=1e-12)
check("T5 auc_te", auc_te, roc_auc_score(yb[te], p_te), tol=1e-12)"""),
    (r"""**Task 6 (cluster bootstrap).** Bootstrap the test-lot AUC of `p_te` **by lot**: `rng = np.random.default_rng(0)`; for `b in range(500)`: draw `rng.choice(lots_u, size=len(lots_u), replace=True)` with `lots_u = np.unique(lot[te])`, concatenate the dies of the drawn lots (in drawn order), compute `auc_rank`. Store `ci_lot = np.percentile(aucs, [2.5, 97.5])`.""",
     "lots_u = np.unique(lot[te])\nci_lot = None  # YOUR CODE HERE",
     "lots_u = np.unique(lot[te])\n_p, _y, _l = p_te, yb[te], lot[te]\nrng = np.random.default_rng(0)\naucs = []\nfor b in range(500):\n    j = np.concatenate([np.flatnonzero(_l == L) for L in rng.choice(lots_u, size=len(lots_u), replace=True)])\n    aucs.append(auc_rank(_p[j], _y[j]))\nci_lot = np.percentile(aucs, [2.5, 97.5])",
     r"""_rng = np.random.default_rng(0); _l = lot[te]; _a = []
for _b in range(500):
    _j = np.concatenate([np.flatnonzero(_l == L) for L in _rng.choice(np.unique(_l), size=6, replace=True)])
    _a.append(roc_auc_score(yb[te][_j], p_te[_j]))
check_array("T6 ci_lot", ci_lot, np.percentile(_a, [2.5, 97.5]), tol=1e-9)"""),
    (r"""**Task 7 (finite-sample conformal quantile).** Write `conformal_q(scores, alpha)`: $k = \lceil (n+1)(1-\alpha)\rceil$, return the $k$-th smallest score, or `np.inf` if $k > n$.""",
     "def conformal_q(scores, alpha):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def conformal_q(scores, alpha):\n    n = len(scores)\n    k = int(np.ceil((n + 1) * (1 - alpha)))\n    return np.inf if k > n else float(np.sort(scores)[k - 1])",
     r"""check_function("T7 conformal_q", conformal_q, [((np.arange(1.0, 20.0), 0.1), 18.0), ((np.arange(1.0, 100.0), 0.05), 95.0),
                                              ((np.array([3.0, 1, 2]), 0.5), 2.0)], tol=1e-12)
check("T7 too few scores -> infinite", bool(np.isinf(conformal_q(np.arange(5.0), 0.1))), True)"""),
    (r"""**Task 8 (split conformal on lots).** Fit `LinearRegression` of `yr` on `Z` on the training lots, compute absolute residual scores on the calibration lots, $\hat q$ at $\alpha = 0.1$, and store `q_hat`, `cov_te` (fraction of test-lot dies with $|y - \hat\mu| \le \hat q$) and `width` $= 2\hat q$.""",
     "q_hat = cov_te = width = None  # YOUR CODE HERE",
     "lin = LinearRegression().fit(Z[tr], yr[tr])\nq_hat = conformal_q(np.abs(yr[ca] - lin.predict(Z[ca])), 0.1)\ncov_te = np.mean(np.abs(yr[te] - lin.predict(Z[te])) <= q_hat)\nwidth = 2 * q_hat",
     r"""_m = LinearRegression().fit(Z[tr], yr[tr]); _r = np.sort(np.abs(yr[ca] - _m.predict(Z[ca])))
_q = _r[int(np.ceil((len(_r) + 1) * 0.9)) - 1]
check("T8 q_hat", q_hat, _q, tol=1e-9)
check("T8 cov_te", cov_te, np.mean(np.abs(yr[te] - _m.predict(Z[te])) <= _q), tol=1e-12)
check("T8 width", width, 2 * _q, tol=1e-9)"""),
    (r"""**Task 9 (DPPM bound).** Write `cp_upper(k, n, conf=0.95)`, the exact one-sided Clopper-Pearson upper bound ($\mathrm{Beta}^{-1}(\text{conf}; k+1, n-k)$, 1.0 if $k \ge n$). Store `dppm_up = 1e6 * cp_upper(3, 40000)` and `n_50` = the smallest number of fail-free dies that proves < 50 DPPM at 95 %.""",
     "def cp_upper(k, n, conf=0.95):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndppm_up = None\nn_50 = None",
     "def cp_upper(k, n, conf=0.95):\n    return 1.0 if k >= n else float(stats.beta.ppf(conf, k + 1, n - k))\n\n\ndppm_up = 1e6 * cp_upper(3, 40000)\nn_50 = int(np.ceil(np.log(0.05) / np.log(1 - 50e-6)))",
     r"""check("T9 cp_upper k=3 n=40000 (vs statsmodels)", dppm_up, 1e6 * proportion_confint(3, 40000, alpha=0.1, method="beta")[1], tol=1e-6)
check("T9 n_50", n_50, int(np.ceil(np.log(0.05) / np.log(1 - 50e-6))))
check("T9 cp_upper(0, n) = 1 - 0.05**(1/n)", cp_upper(0, 1000), 1 - 0.05 ** (1 / 1000), tol=1e-10)"""),
    (r"""**Task 10 (guard-band: skip FT vref).** Spec $[1246.5, 1253.5]$ mV. Using `lin` and `q_hat` of Task 8, a test die skips the FT vref test if $[\hat\mu - \hat q, \hat\mu + \hat q] \subset$ spec. Store `skip_frac` (fraction of test-lot dies skipped), `escapes` (skipped dies whose true `yr` is out of spec) and `dppm_up_skip = 1e6 * cp_upper(escapes, n_skipped)`.""",
     "skip_frac = escapes = dppm_up_skip = None  # YOUR CODE HERE",
     "mu_te = lin.predict(Z[te])\nskip = (mu_te - q_hat >= 1246.5) & (mu_te + q_hat <= 1253.5)\nout = (yr[te] < 1246.5) | (yr[te] > 1253.5)\nskip_frac = skip.mean()\nescapes = int(np.sum(skip & out))\ndppm_up_skip = 1e6 * cp_upper(escapes, int(skip.sum()))",
     r"""_mu = _m.predict(Z[te]); _s = (_mu - _q >= 1246.5) & (_mu + _q <= 1253.5); _o = (yr[te] < 1246.5) | (yr[te] > 1253.5)
check("T10 skip_frac", skip_frac, _s.mean(), tol=1e-12)
check("T10 escapes", escapes, int(np.sum(_s & _o)))
check("T10 dppm_up_skip", dppm_up_skip, 1e6 * stats.beta.ppf(0.95, int(np.sum(_s & _o)) + 1, int(_s.sum()) - int(np.sum(_s & _o))), tol=1e-6)"""),
    (r"""**Task 11 (interpretation).** Answer `True` / `False`:
- `platt_changes_auc`: does Platt scaling change the AUC?
- `conformal_needs_gaussian`: does split conformal need Gaussian residuals for its guarantee?
- `conformal_survives_shift`: does the coverage guarantee still hold after a process change between calibration and test lots?
- `die_bootstrap_too_narrow`: is a die-level bootstrap CI usually too narrow when dies share a lot effect?""",
     "platt_changes_auc = None  # YOUR CODE HERE\nconformal_needs_gaussian = None\nconformal_survives_shift = None\ndie_bootstrap_too_narrow = None",
     "platt_changes_auc = False\nconformal_needs_gaussian = False\nconformal_survives_shift = False\ndie_bootstrap_too_narrow = True",
     r"""check("T11 platt_changes_auc", platt_changes_auc, False)
check("T11 conformal_needs_gaussian", conformal_needs_gaussian, False)
check("T11 conformal_survives_shift", conformal_survives_shift, False)
check("T11 die_bootstrap_too_narrow", die_bootstrap_too_narrow, True)"""),
]
def build(kind: str):
    head = (f"# m44 Uncertainty: {kind}\n\n"
            "Data: `ws_ft_lots(seed=5)` (24 time-ordered lots; train lots 0-11, calibration lots 12-17, test lots 18-23) "
            "and a balanced logistic WS->FT screen `clf` (deliberately mis-calibrated). "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def compute_assets() -> None:
    """Train the Keras deep ensemble once (GPU) and save the epistemic sd vs distance for the Streamlit page."""
    import os
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    from dslearn.data_m44_m45 import ws_ft_lots, FEATS
    tf.config.experimental.enable_tensor_float_32_execution(False)
    df = ws_ft_lots(seed=0)
    X = df[FEATS].to_numpy(float).copy(); X[:, 1] = np.log(X[:, 1])
    lot = df.lot.to_numpy(); y = df.ft_vref_mv.to_numpy()
    tr, te = lot < 12, lot >= 18
    Z = ((X - X[tr].mean(0)) / X[tr].std(0)).astype("float32")
    ym = y[tr].mean()
    shifts = np.linspace(0, 8, 17)
    res = {"shifts": shifts.tolist(), "device": str(tf.config.list_physical_devices("GPU")), "rates": {}}
    for rate in (0.05, 0.1, 0.2):
        nets = []
        for seed in range(5):
            tf.keras.utils.set_random_seed(seed)
            m = tf.keras.Sequential([tf.keras.Input((Z.shape[1],)), tf.keras.layers.Dense(32, activation="relu"),
                                     tf.keras.layers.Dropout(rate), tf.keras.layers.Dense(32, activation="relu"),
                                     tf.keras.layers.Dropout(rate), tf.keras.layers.Dense(1)])
            m.compile(tf.keras.optimizers.Adam(1e-2), "mse")
            m.fit(Z[tr], (y[tr] - ym).astype("float32"), epochs=40, batch_size=256, verbose=0)
            nets.append(m)
        Zt = Z[te][:400]
        ens, mc = [], []
        for d in shifts:
            Zs = Zt.copy(); Zs[:, [0, 3]] += d
            P = np.array([n(Zs, training=False).numpy()[:, 0] for n in nets])
            Q = np.array([nets[0](Zs, training=True).numpy()[:, 0] for _ in range(30)])
            ens.append(float(P.std(0).mean())); mc.append(float(Q.std(0).mean()))
        alea = float(np.std(y[te] - ym - np.mean([n(Z[te], training=False).numpy()[:, 0] for n in nets], 0)))
        res["rates"][str(rate)] = {"ens_sd": ens, "mc_sd": mc, "aleatoric": alea}
        print("dropout", rate, "ensemble sd", np.round(ens[::4], 3), "MC sd", np.round(mc[::4], 3))
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    (OUT / "assets" / "ensemble.json").write_text(json.dumps(res))
    print("wrote assets/ensemble.json")
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
    if "--no-assets" not in sys.argv:
        compute_assets()
if __name__ == "__main__":
    main()
