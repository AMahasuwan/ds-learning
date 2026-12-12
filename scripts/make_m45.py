"""Generate the m45 model selection notebooks (lesson, assignment, solution) with nbformat,
and the precomputed lot-grouped CV benchmark used by app/pages/45_model_selection.py.
Run: conda run -n ds_learning python scripts/make_m45.py            (notebooks + assets/cv_benchmark.json, ~1 min)
     conda run -n ds_learning python scripts/make_m45.py --no-assets (notebooks only)
Idempotent: overwrites the three notebooks and the asset in modules/b6_trustworthy/m45_model_selection/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py / make_m40.py.
Data: dslearn/data_m44_m45 (ws_ft_lots: 24 time-ordered lots, rare FT fail; trim_curve: 1-D curve for AIC/BIC).
"""
import json
import sys
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b6_trustworthy" / "m45_model_selection"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
# Shared by the lesson and compute_assets(): the four WS->FT screens and the lot-grouped CV with a cost threshold.
BENCH_CODE = r"""
def prep(df):
    X = df[FEATS].to_numpy(float).copy()
    X[:, 1] = np.log(X[:, 1])
    return X
def make_models(device):
    return {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "tree": lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=0),
        "boosting": lambda: xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                              device=device, tree_method="hist", random_state=0),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier((32, 16), alpha=1e-3, max_iter=300,
                                                                     random_state=0)),
    }
def best_threshold(p, y, c_esc=20.0):
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 120)))
    cost = [screen_cost(p, y, t, c_esc)["cost"] for t in grid]
    return float(grid[int(np.argmin(cost))])
def grouped_cv(X, y, lot, models, n_folds=6, c_esc=20.0):
    fold = lot % n_folds                               # lots 0, 6, 12, 18 -> fold 0, ...: every fold spans the time range
    oof = {k: np.zeros(len(y)) for k in models}
    dec = {k: np.zeros(len(y), bool) for k in models}
    rows = []
    for f in range(n_folds):
        te_, trn = fold == f, fold != f
        tr_lots = np.unique(lot[trn])
        thr_lots = tr_lots[-4:]                        # the 4 newest training lots choose the threshold
        fit_, thr_ = trn & ~np.isin(lot, thr_lots), np.isin(lot, thr_lots)
        for k, mk in models.items():
            m = mk().fit(X[fit_], y[fit_])
            t = best_threshold(m.predict_proba(X[thr_])[:, 1], y[thr_], c_esc)
            p = m.predict_proba(X[te_])[:, 1]
            oof[k][te_], dec[k][te_] = p, p >= t
            sc = screen_cost(p, y[te_], t, c_esc)
            rows.append({"fold": f, "model": k, "auc": roc_auc_score(y[te_], p), "threshold": t, **sc,
                         "n_test": int(te_.sum()), "n_train": int(trn.sum())})
    return pd.DataFrame(rows), oof, dec
"""
SETUP_LESSON = r"""
import warnings
warnings.filterwarnings("ignore", message=".*device.*")      # xgboost: CUDA model, NumPy input (harmless copy)
warnings.filterwarnings("ignore", category=UserWarning)
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingRandomSearchCV, GroupKFold, GridSearchCV, RandomizedSearchCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
from dslearn.data_m44_m45 import ws_ft_lots, trim_curve, trim_truth, screen_cost, FEATS
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m45_model_selection")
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
""" + BENCH_CODE
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m45 Model selection: lesson
**Question this module answers:** *"I have a logistic regression, a decision tree, gradient boosting and an MLP for my WS->FT screen, each with knobs to set. Which one do I deploy, with which settings, and is its advantage real or just luck of the lots I tested on?"*
Model selection is three decisions: **(1) how complex** (Occam, bias-variance, AIC/BIC, the one-standard-error rule), **(2) how to search the knobs** (grid, random, successive halving, Bayesian optimisation), **(3) is A really better than B** (corrected resampled t-test, McNemar, paired lot bootstrap), always judged by the **business cost** of the screen, not by AUC alone.
| Part | Content |
|---|---|
| 1 | How it thinks: Occam and the bias-variance trade-off, measured on 300 simulated datasets |
| 2 | The math: AIC derived from KL divergence (link to m04 likelihood), BIC from the Laplace approximation, the one-SE rule, why random search beats grid (Bergstra & Bengio), successive halving, Bayesian optimisation (GP + expected improvement, link to m27), the Nadeau-Bengio corrected t-test, McNemar, the paired cluster bootstrap |
| 3 | Build it from scratch: AIC/BIC vs statsmodels, grid vs random, the halving schedule vs sklearn, GP posterior vs sklearn, BO loop, one-SE rule, the three model tests vs scipy/statsmodels |
| 4 | Statistics behind it: the winner's curse (selection bias), nested evaluation, multiple comparisons |
| 5 | Data: what model selection needs |
| 6 | Library version: `GridSearchCV`, `RandomizedSearchCV`, `HalvingRandomSearchCV` with `GroupKFold` |
| 7 | Failure modes, each with a check |
| 8 | Electronics: pick among logistic, tree, boosting and MLP for a WS->FT screen with lot-grouped CV and a cost threshold, and fill in the model-selection report |
**Data:** `ws_ft_lots(seed=1, fail_rate=0.02)` (24 lots x 400 dies, 2 % FT fails, a nonlinear fail rule: $z_{vref}^2$, a leakage-offset interaction and an Idd limit, plus a lot effect) and `trim_curve` (a 1-D curve for degree selection).
**Reading:** *Practical Statistics for Data Scientists*, 2nd ed. › Chapter 4. Regression and Prediction › Model Selection and Stepwise Regression › p.175 (AIC $= 2P + n\log(\mathrm{RSS}/n)$, AICc, BIC, Mallows $C_p$) and p.177 (in-sample criteria can overfit; use cross-validation for flexible models). Akaike (1974); Schwarz (1978); Hastie, Tibshirani & Friedman *ESL* §7.10 (one-SE rule); Bergstra & Bengio (2012); Jamieson & Talwalkar (2016) successive halving; Nadeau & Bengio (2003); Dietterich (1998) McNemar for classifiers.
"""), code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks: Occam and the bias-variance trade-off
Fit polynomials of degree $d$ to 30 noisy points of a trim-error curve. A low degree cannot bend enough (**bias**); a high degree follows the noise of *this* sample (**variance**). For squared error at a point $x_0$, averaging over training samples:
$$\mathbb E\big[(y_0 - \hat f(x_0))^2\big] = \underbrace{\sigma^2}_{\text{noise}} + \underbrace{\big(\mathbb E\hat f(x_0) - f(x_0)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\hat f(x_0)}_{\text{variance}} .$$
Occam's razor in this form: among models that explain the data equally well, the simpler one has less variance and wins on new data. We measure the three terms on 300 simulated datasets.
"""), code(r"""
xg = np.linspace(-0.95, 0.95, 60)
degrees = np.arange(1, 13)
preds = {d: [] for d in degrees}
for s in range(300):
    x, y = trim_curve(n=30, noise_sd=6.0, seed=100 + s)
    for d in degrees:
        preds[d].append(np.polyval(np.polyfit(x, y, d), xg))
rows = []
for d in degrees:
    P = np.array(preds[d])
    bias2 = np.mean((P.mean(0) - trim_truth(xg)) ** 2)
    var = np.mean(P.var(0))
    rows.append({"degree": d, "bias^2": bias2, "variance": var, "test MSE": 36.0 + bias2 + var})
bv = pd.DataFrame(rows)
print(bv.round(2).to_string(index=False))
fig, ax = new_figure("Bias-variance trade-off (300 datasets of 30 dies)", "polynomial degree", "mean squared error")
ax.plot(bv.degree, bv["bias^2"], "o-", label="bias$^2$"); ax.plot(bv.degree, bv.variance, "o-", label="variance")
ax.plot(bv.degree, bv["test MSE"], "ko-", label="expected test MSE = noise + bias$^2$ + variance")
ax.axhline(36, color="grey", ls=":", label="noise $\\sigma^2$ = 36"); ax.set_yscale("log"); ax.legend(fontsize=8); plt.show()
d_best = int(bv.degree[bv["test MSE"].idxmin()])
print("degree with the lowest expected test error:", d_best)
check("bias falls with degree (1 vs 6)", bool(bv["bias^2"].iloc[0] > 10 * bv["bias^2"].iloc[5]), True)
check("variance rises with degree (3 vs 12)", bool(bv.variance.iloc[11] > 5 * bv.variance.iloc[2]), True)
check("the best degree is in the middle", bool(2 <= d_best <= 7), True)
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
### 2.1 AIC: an unbiased estimate of out-of-sample log-likelihood
In m04 we fitted $\hat\theta$ by maximising the log-likelihood $\ell(\theta) = \sum_i \log p(y_i\mid\theta)$. The quality we want is how well $p(\cdot\mid\hat\theta)$ predicts **new** data from the true distribution $g$: the expected log-likelihood $n\,\mathbb E_{g}[\log p(Y\mid\hat\theta)]$, which equals minus $n$ times the KL divergence $\mathrm{KL}(g\,\|\,p_{\hat\theta})$ up to a constant that is the same for all models. The in-sample $\ell(\hat\theta)$ over-estimates it, because $\hat\theta$ was tuned to these very data.
**How much?** Let $\theta_0$ be the best parameter (the KL minimiser), $k$ the number of parameters, $J = -\mathbb E\,\nabla^2\log p$ and $K = \operatorname{Var}\nabla\log p$ per observation. Expand to second order around $\theta_0$; $\hat\theta - \theta_0 \approx J^{-1}\frac1n\sum_i\nabla\log p(y_i\mid\theta_0)$ has covariance $\frac1n J^{-1}KJ^{-1}$. Then
$$\mathbb E\,\ell(\hat\theta) \approx \mathbb E\,\ell(\theta_0) + \tfrac12\operatorname{tr}(J^{-1}K),\qquad n\,\mathbb E_g\log p(Y\mid\hat\theta) \approx \mathbb E\,\ell(\theta_0) - \tfrac12\operatorname{tr}(J^{-1}K).$$
The optimism is $\operatorname{tr}(J^{-1}K)$, and if the model family contains the truth, $K = J$ (the information identity of m04), so the optimism is $\operatorname{tr}(I_k) = k$. Multiplying by $-2$:
$$\boxed{\mathrm{AIC} = -2\,\ell(\hat\theta) + 2k}\qquad\text{(smaller is better).}$$
For Gaussian regression with RSS, $\ell(\hat\theta) = -\frac n2\left[\log(2\pi\,\mathrm{RSS}/n) + 1\right]$, so $\mathrm{AIC} = n\log(\mathrm{RSS}/n) + 2k + \text{const}$, the form in *Practical Statistics* p.175. Small samples: $\mathrm{AICc} = \mathrm{AIC} + \frac{2k(k+1)}{n-k-1}$.
### 2.2 BIC: an approximation of the marginal likelihood
Bayesian model choice compares $p(D\mid M) = \int p(D\mid\theta)\,p(\theta)\,d\theta$ (m26). Laplace's approximation around $\hat\theta$: $\ell(\theta) \approx \ell(\hat\theta) - \frac n2(\theta - \hat\theta)^\top \bar J(\theta-\hat\theta)$, a Gaussian integral:
$$\log p(D\mid M) \approx \ell(\hat\theta) + \log p(\hat\theta) + \tfrac k2\log(2\pi) - \tfrac k2\log n - \tfrac12\log\lvert\bar J\rvert .$$
Only $\ell(\hat\theta)$ and $\frac k2\log n$ grow with $n$; keep them and multiply by $-2$: $\boxed{\mathrm{BIC} = -2\,\ell(\hat\theta) + k\log n}$. Its penalty $\log n > 2$ once $n \ge 8$: BIC picks smaller models than AIC and is **consistent** (it finds the true model as $n\to\infty$ if it is in the list), while AIC is **efficient** (best prediction).
### 2.3 Cross-validation and the one-standard-error rule
With $K$ folds, fold errors $e_1..e_K$, the CV estimate is $\bar e$ and its standard error $\mathrm{SE} = s_e/\sqrt K$. **One-SE rule** (ESL §7.10): among all settings whose $\bar e$ is within one SE of the best, take the **simplest**. The best $\bar e$ is itself noisy, so a slightly simpler model is statistically just as good and more robust. On test data the folds must be **lot-grouped** (m41), else the CV error is optimistic and the SE too small.
### 2.4 Grid vs random search (Bergstra & Bengio 2012)
Suppose the score depends strongly on one knob $a$ and hardly on $b$ (*low effective dimensionality*, typical: learning rate matters, `colsample` barely). A $3\times3$ grid spends 9 trials but tries only **3 distinct values** of $a$; 9 random trials try **9** values of $a$. With $N$ random trials, the chance that at least one lands in the best fraction $q$ of the important axis is $1-(1-q)^N$ (e.g. $q = 5\%$, $N = 60$: 95 %), whatever the number of unimportant knobs.
### 2.5 Successive halving
Give $n$ candidates a small resource $r_0$ (dies, trees, epochs), keep the best $1/\eta$, multiply the resource by $\eta$, repeat. Round $i$: $n_i = \lceil n/\eta^i\rceil$ candidates with $r_i = r_0\eta^i$; the total cost per round stays about $n\,r_0$, so many configurations are screened for the price of a few full fits. Risk: a candidate that starts slowly (needs much data) is killed early.
### 2.6 Bayesian optimisation (link to m27)
Model the score $f(\lambda)$ of a knob with a Gaussian process. After $t$ trials, the GP posterior (m27) at $\lambda$ is $\mu(\lambda) = k_*^\top(K + \sigma_n^2 I)^{-1}(f - m)+m$, $\sigma^2(\lambda) = k(\lambda,\lambda) - k_*^\top(K+\sigma_n^2I)^{-1}k_*$. For a loss to minimise with best value $f^+$, the **expected improvement** with $z = (f^+ - \mu)/\sigma$ is
$$\mathrm{EI}(\lambda) = \mathbb E\max(f^+ - F, 0) = (f^+ - \mu)\,\Phi(z) + \sigma\,\varphi(z),$$
large where the mean is low (exploit) or the uncertainty is high (explore). Evaluate the next trial at $\arg\max\mathrm{EI}$.
### 2.7 Is model A really better than model B?
**Corrected resampled t-test (Nadeau & Bengio 2003).** With $J$ train/test splits and per-split differences $d_j$, the naive paired t-test uses $\operatorname{Var}\bar d = s_d^2/J$, but the splits share training data, so the $d_j$ are positively correlated and the naive test rejects far too often. The correction:
$$t = \frac{\bar d}{\sqrt{\left(\frac1J + \frac{n_{\text{test}}}{n_{\text{train}}}\right)s_d^2}},\qquad \text{df} = J-1 .$$
**McNemar (Dietterich 1998).** On the same dies, count $b$ = dies A decides correctly and B wrongly, $c$ = the reverse. Under $H_0$ (equal error rates) $b \sim \mathrm{Bin}(b+c, \tfrac12)$: exact two-sided $p = \min\{1,\, 2\,P(\mathrm{Bin}(b+c,\tfrac12) \le \min(b,c))\}$; the large-sample version is $\chi^2 = \frac{(|b-c|-1)^2}{b+c}$ with 1 df. It conditions on one split and ignores training variability.
**Paired cluster bootstrap.** Resample **lots** with replacement and recompute the cost difference of A and B on the same resampled dies; the share of resamples with difference $\le 0$ and the percentile CI tell whether the advantage survives lot-to-lot variation.
### 2.8 Choose by business cost, not by AUC
AUC averages over all thresholds; a screen runs at **one** threshold. With cost $= 20\times\text{escapes} + \text{overkill}$ (an escape is a customer return, about 20x a scrapped good die), two models with similar AUC can differ in cost, and the AUC ranking can flip. Choose the threshold on training lots, report the cost on held-out lots.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch, checked against the library
### 3.1 AIC and BIC of polynomial fits, vs statsmodels
statsmodels counts $k$ = number of regression coefficients (it does not count $\sigma^2$; a constant shift that does not change the ranking). We compute $\ell(\hat\theta)$ from the RSS formula of 2.1.
"""), code(r"""
x, y = trim_curve(n=40, noise_sd=6.0, seed=0)
rows = []
for d in range(1, 11):
    V = np.vander(x, d + 1)
    beta = np.linalg.lstsq(V, y, rcond=None)[0]
    rss = np.sum((y - V @ beta) ** 2)
    n, k = len(y), d + 1
    ll = -n / 2 * (np.log(2 * np.pi * rss / n) + 1)
    r = sm.OLS(y, V).fit()
    rows.append({"degree": d, "loglik": ll, "AIC": -2 * ll + 2 * k, "BIC": -2 * ll + k * np.log(n),
                 "AICc": -2 * ll + 2 * k + 2 * k * (k + 1) / (n - k - 1), "sm_AIC": r.aic, "sm_BIC": r.bic})
ab = pd.DataFrame(rows)
print(ab.round(2).to_string(index=False))
check("AIC from scratch = statsmodels", np.abs(ab.AIC - ab.sm_AIC).max(), 0.0, tol=1e-8)
check("BIC from scratch = statsmodels", np.abs(ab.BIC - ab.sm_BIC).max(), 0.0, tol=1e-8)
d_aic, d_bic = int(ab.degree[ab.AIC.idxmin()]), int(ab.degree[ab.BIC.idxmin()])
print(f"AIC picks degree {d_aic}, BIC picks degree {d_bic}")
check("BIC never picks a larger model than AIC here", bool(d_bic <= d_aic), True)
"""), md(r"""
The same for a **logistic** WS->FT model: AIC from the Bernoulli log-likelihood $\ell = \sum_i y_i\log p_i + (1-y_i)\log(1-p_i)$, compared with `statsmodels.Logit`. Adding $z_{vref}^2$ (the true nonlinear term) should lower AIC and BIC; adding the two noise columns should raise BIC.
"""), code(r"""
df = ws_ft_lots(seed=1, fail_rate=0.02)
X = prep(df); yb = df.ft_fail.to_numpy(); lot = df.lot.to_numpy()
Zs = (X - X.mean(0)) / X.std(0)
designs = {"4 WS tests": Zs[:, :4], "4 WS + vref^2": np.c_[Zs[:, :4], Zs[:, 0] ** 2],
           "4 WS + vref^2 + 2 noise": np.c_[Zs, Zs[:, 0] ** 2]}
rows = []
for name, D in designs.items():
    Dc = sm.add_constant(D)
    r = sm.Logit(yb, Dc).fit(disp=0)
    p = r.predict(Dc)
    ll = np.sum(yb * np.log(p) + (1 - yb) * np.log(1 - p))
    k = Dc.shape[1]
    rows.append({"model": name, "k": k, "loglik": ll, "AIC": -2 * ll + 2 * k, "BIC": -2 * ll + k * np.log(len(yb)),
                 "sm_AIC": r.aic, "sm_BIC": r.bic})
al = pd.DataFrame(rows)
print(al.round(2).to_string(index=False))
check("logistic AIC = statsmodels", np.abs(al.AIC - al.sm_AIC).max(), 0.0, tol=1e-6)
check("vref^2 lowers the AIC", bool(al.AIC[1] < al.AIC[0]), True)
check("noise columns raise the BIC", bool(al.BIC[2] > al.BIC[1]), True)
"""), md(r"""
### 3.2 Grid vs random search: low effective dimensionality
A synthetic tuning surface: the loss depends sharply on knob $a$ (like a learning rate) and weakly on $b$. Budget 9 trials, 2000 repetitions with random optimum positions.
"""), code(r"""
rng = np.random.default_rng(0)
def loss(a, b, a0, b0):
    return (a - a0) ** 2 * 50 + 0.5 * (b - b0) ** 2
g = (np.arange(3) + 0.5) / 3
GA, GB = np.meshgrid(g, g)
best_grid, best_rand, n_distinct = [], [], []
for r in range(2000):
    a0, b0 = rng.uniform(0, 1, 2)
    best_grid.append(loss(GA, GB, a0, b0).min())
    a, b = rng.uniform(0, 1, 9), rng.uniform(0, 1, 9)
    best_rand.append(loss(a, b, a0, b0).min())
print(f"mean best loss after 9 trials: grid {np.mean(best_grid):.4f}, random {np.mean(best_rand):.4f}")
print(f"distinct values of the important knob: grid {len(np.unique(GA))}, random 9")
q, N = 0.05, 60
print(f"P(at least one of {N} random trials in the best {q:.0%} of a) = {1 - (1 - q) ** N:.3f}")
check("random search beats a 3x3 grid on average", bool(np.mean(best_rand) < np.mean(best_grid)), True)
check("1-(1-q)^N for q=0.05, N=60", 1 - (1 - q) ** N, 0.9539, tol=1e-3)
"""), md(r"""
### 3.3 Successive halving: the schedule from scratch vs `HalvingRandomSearchCV`
"""), code(r"""
def halving_schedule(n_cand, factor, r_min, r_max):
    n_required = 1 + int(np.floor(np.log(n_cand) / np.log(factor) + 1e-9))
    n_possible = 1 + int(np.floor(np.log(r_max / r_min) / np.log(factor) + 1e-9))
    n_it = min(n_required, n_possible)
    return [int(np.ceil(n_cand / factor ** i)) for i in range(n_it)], [int(r_min * factor ** i) for i in range(n_it)]
cands, res = halving_schedule(27, 3, 300, len(yb))
t0 = time.time()
hs = HalvingRandomSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                           {"logisticregression__C": stats.loguniform(1e-3, 1e2)}, n_candidates=27, factor=3,
                           min_resources=300, max_resources=len(yb), cv=GroupKFold(3), scoring="neg_log_loss",
                           random_state=0).fit(Xd := np.c_[Zs, Zs[:, 0] ** 2], yb, groups=lot)
print(f"from scratch: candidates {cands}, dies {res}; sklearn: {hs.n_candidates_}, {hs.n_resources_} ({time.time() - t0:.1f} s)")
print("cost in die-fits: halving", sum(c * r for c, r in zip(cands, res)), "vs 27 full fits", 27 * len(yb))
check("halving candidates = sklearn", str(cands), str(list(hs.n_candidates_)))
check("halving resources = sklearn", str(res), str(list(hs.n_resources_)))
"""), md(r"""
### 3.4 Bayesian optimisation of the regularisation $C$ (GP + expected improvement)
Objective: lot-grouped 3-fold CV log-loss of an L2 logistic model on the WS tests + $z_{vref}^2$, as a function of $\lambda = \log_{10}C\in[-4, 2]$. We use a GP with fixed RBF kernel (length 1.0, signal variance 1 on the standardised losses) and check its posterior against `GaussianProcessRegressor(optimizer=None)`.
"""), code(r"""
gkf = GroupKFold(3)
splits = list(gkf.split(Xd, yb, lot))
def cv_logloss(lam):
    out = []
    for a_, b_ in splits:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=10 ** lam, max_iter=2000)).fit(Xd[a_], yb[a_])
        out.append(log_loss(yb[b_], m.predict_proba(Xd[b_])[:, 1]))
    return float(np.mean(out))
def gp_post(Lt, ft, Lq, ell=1.0, sn2=1e-4):
    m, s = ft.mean(), ft.std() + 1e-12
    fz = (ft - m) / s
    k = lambda A, B: np.exp(-0.5 * (A[:, None] - B[None, :]) ** 2 / ell ** 2)
    Kt = k(Lt, Lt) + sn2 * np.eye(len(Lt))
    ks = k(Lt, Lq)
    alpha_ = np.linalg.solve(Kt, fz)
    mu = ks.T @ alpha_
    var = 1.0 - np.sum(ks * np.linalg.solve(Kt, ks), 0)
    return m + s * mu, s * np.sqrt(np.maximum(var, 1e-12))
def ei(mu, sd, fbest):
    z = (fbest - mu) / sd
    return (fbest - mu) * stats.norm.cdf(z) + sd * stats.norm.pdf(z)
grid = np.linspace(-4, 2, 241)
L = [-4.0, -1.0, 2.0]
F = [cv_logloss(l_) for l_ in L]
for it in range(7):
    mu, sd = gp_post(np.array(L), np.array(F), grid)
    nxt = float(grid[np.argmax(ei(mu, sd, min(F)))])
    L.append(nxt); F.append(cv_logloss(nxt))
print("BO trials (log10 C, CV log-loss):", [(round(a, 2), round(b, 5)) for a, b in zip(L, F)])
ft = np.array(F); fz = (ft - ft.mean()) / ft.std()
gpr = GaussianProcessRegressor(ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed"), alpha=1e-4, optimizer=None).fit(np.array(L)[:, None], fz)
m_sk, s_sk = gpr.predict(grid[:, None], return_std=True)
mu, sd = gp_post(np.array(L), ft, grid)
d_gp = max(np.abs(ft.mean() + ft.std() * m_sk - mu).max(), np.abs(ft.std() * s_sk - sd).max())
print(f"GP posterior from scratch vs sklearn: max |diff| = {d_gp:.2e}")
check("GP posterior = sklearn GaussianProcessRegressor", d_gp, 0.0, tol=1e-8)
grid10 = np.linspace(-4, 2, 10)
F10 = [cv_logloss(l_) for l_ in grid10]
print(f"best after 10 trials: BO {min(F):.5f} at log10 C = {L[int(np.argmin(F))]:.2f}; grid {min(F10):.5f}")
check("BO with 10 trials is at least as good as a 10-point grid (within 1e-4)", bool(min(F) <= min(F10) + 1e-4), True)
fig, ax = new_figure("Bayesian optimisation of log10 C (GP posterior after 10 trials)", "log10 C", "CV log-loss")
ax.plot(grid, mu, label="GP mean"); ax.fill_between(grid, mu - 2 * sd, mu + 2 * sd, alpha=0.25, label="+-2 sd")
ax.scatter(L, F, color="k", zorder=3, label="trials"); ax.legend(fontsize=8); plt.show()
"""), md(r"""
### 3.5 The one-standard-error rule on lot-grouped CV
Tune the depth of a decision tree with 6 lot-grouped folds, scoring the **cost** at the cost-optimal threshold of each fold's threshold lots (the `grouped_cv` helper of the setup cell: fit on the older training lots, choose the threshold on the 4 newest training lots, score the held-out lots).
"""), code(r"""
depth_rows = []
for dpt in range(1, 9):
    mk = {f"d{dpt}": (lambda dpt=dpt: DecisionTreeClassifier(max_depth=dpt, min_samples_leaf=30, random_state=0))}
    r, _, _ = grouped_cv(X, yb, lot, mk)
    depth_rows.append({"depth": dpt, "mean cost": r.cost.mean(), "SE": r.cost.std(ddof=1) / np.sqrt(len(r)), "auc": r.auc.mean()})
dep = pd.DataFrame(depth_rows)
i_best = int(dep["mean cost"].idxmin())
limit = dep["mean cost"][i_best] + dep.SE[i_best]
d_1se = int(dep.depth[dep["mean cost"] <= limit].min())
print(dep.round(2).to_string(index=False))
print(f"lowest mean cost at depth {int(dep.depth[i_best])}; one-SE limit {limit:.1f}; one-SE rule picks depth {d_1se}")
check("one-SE depth <= best depth", bool(d_1se <= int(dep.depth[i_best])), True)
"""), md(r"""
### 3.6 Comparing two models: corrected t-test, McNemar, paired lot bootstrap
Run the lot-grouped CV of the four screens once (6 folds); then compare boosting with the logistic regression three ways.
"""), code(r"""
t0 = time.time()
cv, oof, dec = grouped_cv(X, yb, lot, make_models(DEVICE))
print(f"lot-grouped CV of 4 models: {time.time() - t0:.1f} s")
summ = cv.groupby("model")[["auc", "capture", "overkill", "escapes", "cost"]].mean()
print(summ.round(3).to_string())
def corrected_t(d, n_test, n_train):
    J = len(d)
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), J - 1)
cA = cv[cv.model == "logistic"].sort_values("fold").cost.to_numpy()
cB = cv[cv.model == "boosting"].sort_values("fold").cost.to_numpy()
d = cA - cB
t_naive = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
p_naive = 2 * stats.t.sf(abs(t_naive), len(d) - 1)
tt = stats.ttest_rel(cA, cB)
n_te, n_tr = cv.n_test.mean(), cv.n_train.mean()
t_c, p_c = corrected_t(d, n_te, n_tr)
print(f"per-fold cost logistic - boosting: {d}")
print(f"naive paired t {t_naive:.3f} (p {p_naive:.4f}; scipy {tt.statistic:.3f}, p {tt.pvalue:.4f}); corrected t {t_c:.3f} (p {p_c:.4f})")
check("naive paired t = scipy ttest_rel", t_naive, tt.statistic, tol=1e-10)
check("the correction makes the test more conservative", bool(abs(t_c) < abs(t_naive)), True)
okA, okB = dec["logistic"] == (yb == 1), dec["boosting"] == (yb == 1)
b_, c_ = int(np.sum(okA & ~okB)), int(np.sum(~okA & okB))
p_exact = min(1.0, 2 * stats.binom.cdf(min(b_, c_), b_ + c_, 0.5))
chi2 = (abs(b_ - c_) - 1) ** 2 / (b_ + c_)
tab = [[int(np.sum(okA & okB)), b_], [c_, int(np.sum(~okA & ~okB))]]
sm_ex, sm_ch = mcnemar(tab, exact=True).pvalue, mcnemar(tab, exact=False, correction=True).pvalue
print(f"McNemar: b = {b_} (logistic right, boosting wrong), c = {c_}; exact p {p_exact:.3g} (statsmodels {sm_ex:.3g}); "
      f"chi2 {chi2:.2f}, p {stats.chi2.sf(chi2, 1):.3g} (statsmodels {sm_ch:.3g})")
check("McNemar exact p = statsmodels", p_exact, sm_ex, tol=1e-9)
check("McNemar chi2 p = statsmodels", stats.chi2.sf(chi2, 1), sm_ch, tol=1e-9)
rng = np.random.default_rng(0)
lots_u = np.unique(lot)
cost_lot = lambda D: np.array([20 * np.sum(~D[lot == L] & (yb[lot == L] == 1)) + np.sum(D[lot == L] & (yb[lot == L] == 0)) for L in lots_u])
cl_A, cl_B = cost_lot(dec["logistic"]), cost_lot(dec["boosting"])
boot = np.array([np.sum((cl_A - cl_B)[rng.integers(0, len(lots_u), len(lots_u))]) for _ in range(5000)])
print(f"paired lot bootstrap of total cost difference logistic - boosting: {np.sum(cl_A - cl_B):.0f}, "
      f"95 % CI {np.percentile(boot, [2.5, 97.5]).round(0)}, share <= 0: {np.mean(boot <= 0):.4f}")
check("boosting has a lower OOF cost than logistic", bool(np.sum(cl_A - cl_B) > 0), True)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it: the winner's curse
If you try many configurations and report the CV score of the best one, that score is **biased low** (for a loss): the winner is partly the configuration that got the luckiest folds. With $m$ configurations of equal true quality and CV noise $\sigma$, the minimum of $m$ noisy scores sits about $\sigma\sqrt{2\ln m}$ below the truth. Remedies: (1) **nested CV** (an inner loop chooses, an outer loop scores the *procedure*), (2) a final **untouched hold-out** of the newest lots, scored once, (3) the one-SE rule, which resists chasing noise. Comparing many models pairwise is a multiple-testing problem: with 6 pairwise tests at 5 %, use Holm or Bonferroni.
"""), code(r"""
rng = np.random.default_rng(0)
true_cost, sig = 300.0, 25.0
for m_ in (1, 5, 20, 100):
    best = np.array([np.min(true_cost + sig * rng.standard_normal(m_)) for _ in range(4000)])
    print(f"{m_:3d} equal configurations: reported best CV cost {best.mean():6.1f} (truth {true_cost}), "
          f"optimism {true_cost - best.mean():5.1f}, approx sigma*sqrt(2 ln m) = {sig * np.sqrt(2 * np.log(m_)) if m_ > 1 else 0:5.1f}")
best100 = np.mean([np.min(true_cost + sig * rng.standard_normal(100)) for _ in range(4000)])
check("the best of 100 equal configurations looks > 50 cost units better than it is", bool(true_cost - best100 > 50), True)
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what model selection needs
| Need | Why | On test data |
|---|---|---|
| Folds that mimic deployment | the CV error must estimate the error on *future* lots | group by lot (`GroupKFold`, or forward chaining by time, m41); never split dies of one lot across folds |
| Enough fails per fold | the cost is dominated by escapes; 10 fails per fold gives a noisy cost | 6 folds x 4 lots here gives about 35 fails per fold; report the SE |
| The same folds for every model | paired comparisons remove the fold-to-fold variation | store the fold ids; compare per fold |
| Preprocessing inside the fold | scaling or feature selection on all data leaks | wrap in a `Pipeline` so it is refitted per fold |
| A cost model | the business decision is a threshold | agree the escape : overkill ratio with quality (20 : 1 here) before looking at the results |
| An untouched final lot set | protects against the winner's curse | keep the newest lots for one final check |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: searches with lot-grouped folds
* `GridSearchCV(estimator, param_grid, scoring, cv, refit)`: tries every combination. `cv=GroupKFold(n_splits=4)` and `fit(X, y, groups=lot)` keep lots together (recommended always on test data). `scoring`: what to maximise; `"neg_log_loss"` judges probabilities, `"roc_auc"` the ranking. `refit=True` refits the best setting on all data.
* `RandomizedSearchCV(..., param_distributions, n_iter, random_state)`: samples `n_iter` settings; give **distributions** (`scipy.stats.loguniform(1e-3, 1)` for a learning rate, `randint(2, 8)` for a depth). Recommended `n_iter` 30-60 (Part 2.4).
* `HalvingRandomSearchCV(..., n_candidates, factor=3, resource="n_samples", min_resources)`: successive halving. `factor=3` is the usual choice (keep a third each round). `resource` can be `"n_samples"` (dies) or an estimator parameter such as `"n_estimators"`. Needs `from sklearn.experimental import enable_halving_search_cv`.
* Bayesian optimisation libraries (Optuna, scikit-optimize) implement Part 3.4 with better surrogates (TPE, GP with fitted kernels); not needed for 1-3 knobs.
Below: random search of XGBoost on the lot-grouped folds, scoring log-loss (fast; the cost is evaluated afterwards at the chosen threshold).
"""), code(r"""
t0 = time.time()
rs = RandomizedSearchCV(xgb.XGBClassifier(n_estimators=150, device=DEVICE, tree_method="hist", random_state=0),
                        {"max_depth": stats.randint(2, 7), "learning_rate": stats.loguniform(0.01, 0.3),
                         "subsample": stats.uniform(0.6, 0.4)},
                        n_iter=8, scoring="neg_log_loss", cv=GroupKFold(4), random_state=0, refit=False)
rs.fit(X, yb, groups=lot)
res_rs = pd.DataFrame(rs.cv_results_)[["param_max_depth", "param_learning_rate", "param_subsample", "mean_test_score", "std_test_score"]]
print(res_rs.sort_values("mean_test_score", ascending=False).head(5).round(4).to_string(index=False))
print(f"8 random settings x 4 lot-grouped folds in {time.time() - t0:.1f} s on {DEVICE}; best {rs.best_params_}")
from sklearn.model_selection import cross_val_score
base = -cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), X, yb, cv=GroupKFold(4),
                        groups=lot, scoring="neg_log_loss").mean()
print(f"linear logistic on the raw WS tests: CV log-loss {base:.4f}; tuned XGBoost {-rs.best_score_:.4f}; "
      f"logistic with the hand-made vref^2 term (3.4) {min(F):.4f}")
check("tuned boosting beats the linear logistic on the raw tests", bool(-rs.best_score_ < base), True)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check you can run)
1. **Random die folds on lot data.** Dies of a lot share its effect; random folds leak it and flatter flexible models. *Check:* CV cost with `KFold(shuffle=True)` vs `GroupKFold`.
2. **Choosing by AUC.** The AUC ranking and the cost ranking can differ (Part 8). *Check:* print both.
3. **Naive t-test on CV folds.** Overlapping training sets make it reject too often. *Check:* compare naive and corrected p-values (Part 3.6).
4. **Reporting the best search score as the expected performance.** Winner's curse (Part 4). *Check:* score the chosen setting once on untouched newest lots.
5. **AIC/BIC for models without a likelihood or with tuned penalties.** Trees, boosting and penalised fits have no clean $k$. *Check:* use CV for those; AIC/BIC only for likelihood models fitted by ML.
"""), code(r"""
from sklearn.model_selection import KFold
tree6 = DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, random_state=0)
auc_rand = cross_val_score(tree6, X, yb, cv=KFold(6, shuffle=True, random_state=0), scoring="roc_auc").mean()
auc_grp = cross_val_score(tree6, X, yb, cv=GroupKFold(6), groups=lot, scoring="roc_auc").mean()
print(f"1. depth-6 tree CV AUC: random die folds {auc_rand:.4f}, lot-grouped folds {auc_grp:.4f}")
print("2. AUC ranking :", list(summ.auc.sort_values(ascending=False).index))
print("   cost ranking:", list(summ.cost.sort_values().index))
print(f"3. p naive {p_naive:.4f} vs corrected {p_c:.4f}")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to electronics: pick the WS->FT screen
Four candidates on the same 6 lot-grouped folds (Part 3.6): **logistic** (linear, standardised), **tree** (depth 4), **boosting** (XGBoost, 300 trees, depth 3), **MLP** (32-16, sklearn). Each fold: fit on the older training lots, choose the cost-optimal threshold on the 4 newest training lots, score the held-out lots with cost $= 20\times$escapes $+$ overkill. Then compare the top two statistically and fill in the report.
"""), code(r"""
print(summ.round(3).to_string())
fig, ax = new_figure("Per-fold screen cost (6 lot-grouped folds)", "model", "cost = 20 x escapes + overkill")
names = list(summ.index)
for i, k_ in enumerate(names):
    v = cv[cv.model == k_].sort_values("fold").cost.to_numpy()
    ax.scatter(np.full(len(v), i) + np.linspace(-0.1, 0.1, len(v)), v, s=20)
    ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt="ks", capsize=6)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names); plt.show()
best2 = list(summ.cost.sort_values().index[:2])
c1 = cv[cv.model == best2[0]].sort_values("fold").cost.to_numpy()
c2 = cv[cv.model == best2[1]].sort_values("fold").cost.to_numpy()
t12, p12 = corrected_t(c2 - c1, n_te, n_tr)
cl1, cl2 = cost_lot(dec[best2[0]]), cost_lot(dec[best2[1]])
rng = np.random.default_rng(1)
boot12 = np.array([np.sum((cl2 - cl1)[rng.integers(0, len(lots_u), len(lots_u))]) for _ in range(5000)])
ci12 = np.percentile(boot12, [2.5, 97.5])
print(f"top two by cost: {best2}; corrected t {t12:.2f}, p = {p12:.3f}; lot-bootstrap CI of the total cost "
      f"difference {ci12.round(0)}")
same = bool(ci12[0] <= 0 <= ci12[1])
print("the two are statistically indistinguishable on these lots" if same else f"{best2[0]} is clearly cheaper")
check("logistic is the most expensive screen (nonlinear fail rule)", summ.cost.idxmax(), "logistic")
"""), md(r"""
### The model-selection report (template, filled in by the code below)
Every selection decision should leave this record, so that someone can re-run it and challenge it.
"""), code(r"""
win = best2[0]
report = f'''
# Model-selection report: WS->FT reject screen
1. Decision: deploy **{win}** (threshold chosen on the newest training lots).
2. Data: ws_ft_lots(seed=1), {len(yb)} dies, {len(lots_u)} lots, {yb.sum()} FT fails ({yb.mean():.2%}).
3. Validation: 6 lot-grouped folds (lot mod 6); threshold on the 4 newest training lots; cost = 20 x escapes + overkill.
4. Candidates and mean held-out cost per fold (+- SE):
''' + "\n".join(f"   - {k_}: cost {cv[cv.model == k_].cost.mean():.0f} +- {cv[cv.model == k_].cost.std(ddof=1) / np.sqrt(6):.0f}, "
                  f"AUC {cv[cv.model == k_].auc.mean():.3f}" for k_ in summ.cost.sort_values().index) + f'''
5. Statistical comparison of the top two ({best2[0]} vs {best2[1]}): corrected resampled t p = {p12:.3f};
   paired lot-bootstrap 95 % CI of the cost difference {ci12.round(0)}.
6. Tie-break rule (if not significant): prefer the simpler / cheaper-to-maintain model (one-SE spirit).
7. Risks: few lots per fold; lot effect; re-check on the next 4 untouched lots before release.
8. Re-run: scripts/make_m45.py (seeded).
'''
print(report)
check("report names the winner", bool(win in report), True)
"""), md(r"""
**Take-aways.** (1) Simpler models win when the data cannot support complexity: measure it (bias-variance, AIC/BIC for likelihood models, CV with the one-SE rule for the rest). (2) Search with random or successive halving; use BO for a few expensive knobs. (3) Never claim "A beats B" from one split or a naive t-test; use the corrected t-test, McNemar and a lot bootstrap. (4) Decide by the cost of the screen at its threshold, on lot-grouped folds, and write the report.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dslearn.data_m44_m45 import ws_ft_lots, trim_curve, screen_cost, FEATS
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m45_model_selection")
x, y = trim_curve(n=50, noise_sd=6.0, seed=3)
df = ws_ft_lots(seed=2, fail_rate=0.02)
X = df[FEATS].to_numpy(float).copy(); X[:, 1] = np.log(X[:, 1])
yb = df.ft_fail.to_numpy(); lot = df.lot.to_numpy()
fit_, thr_, te_ = lot < 12, (lot >= 12) & (lot < 16), lot >= 16
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X[fit_], yb[fit_])
dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=0).fit(X[fit_], yb[fit_])
pA_thr, pA_te = lr.predict_proba(X[thr_])[:, 1], lr.predict_proba(X[te_])[:, 1]
pB_thr, pB_te = dt.predict_proba(X[thr_])[:, 1], dt.predict_proba(X[te_])[:, 1]
# per-fold costs of two screens from a 6-fold lot-grouped CV (n_test = 1600, n_train = 8000 dies per fold)
cost_A = np.array([612.0, 540.0, 701.0, 655.0, 590.0, 630.0])
cost_B = np.array([570.0, 552.0, 640.0, 610.0, 575.0, 601.0])
print(f"{len(df)} dies, {yb.sum()} fails; trim points {len(x)}")
"""
TASKS = [
    (r"""**Task 1 (Gaussian AIC).** Write `aic_gauss(rss, n, k)` $= -2\ell + 2k$ with $\ell = -\frac n2[\log(2\pi\,\mathrm{RSS}/n) + 1]$, and `bic_gauss(rss, n, k)` $= -2\ell + k\log n$.""",
     "def aic_gauss(rss, n, k):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef bic_gauss(rss, n, k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def _ll(rss, n):\n    return -n / 2 * (np.log(2 * np.pi * rss / n) + 1)\n\n\ndef aic_gauss(rss, n, k):\n    return -2 * _ll(rss, n) + 2 * k\n\n\ndef bic_gauss(rss, n, k):\n    return -2 * _ll(rss, n) + k * np.log(n)",
     r"""_V = np.vander(x, 4); _r = sm.OLS(y, _V).fit()
check("T1 aic_gauss = statsmodels", aic_gauss(np.sum(_r.resid ** 2), len(y), 4), _r.aic, tol=1e-9)
check("T1 bic_gauss = statsmodels", bic_gauss(np.sum(_r.resid ** 2), len(y), 4), _r.bic, tol=1e-9)"""),
    (r"""**Task 2 (degree choice).** For degrees 1..10 fit `np.polyfit(x, y, d)` ($k = d+1$) and store `d_aic` and `d_bic`, the degrees with the lowest AIC and BIC.""",
     "d_aic = d_bic = None  # YOUR CODE HERE",
     "_a, _b = [], []\nfor d in range(1, 11):\n    rss = np.sum((y - np.polyval(np.polyfit(x, y, d), x)) ** 2)\n    _a.append(aic_gauss(rss, len(y), d + 1)); _b.append(bic_gauss(rss, len(y), d + 1))\nd_aic, d_bic = int(np.argmin(_a)) + 1, int(np.argmin(_b)) + 1",
     r"""_A = [sm.OLS(y, np.vander(x, d + 1)).fit() for d in range(1, 11)]
check("T2 d_aic", d_aic, int(np.argmin([r.aic for r in _A])) + 1)
check("T2 d_bic", d_bic, int(np.argmin([r.bic for r in _A])) + 1)"""),
    (r"""**Task 3 (one-SE rule).** Write `one_se(means, ses)`: the index of the **first** (simplest) setting whose mean loss is $\le$ the minimum mean plus the SE of that minimum.""",
     "def one_se(means, ses):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def one_se(means, ses):\n    means, ses = np.asarray(means), np.asarray(ses)\n    i = int(np.argmin(means))\n    return int(np.flatnonzero(means <= means[i] + ses[i])[0])",
     r"""check_function("T3 one_se", one_se, [(([10.0, 6.0, 5.0, 5.2], [1.0, 1.0, 1.5, 1.0]), 1), (([3.0, 2.0, 1.0], [0.1, 0.1, 0.1]), 2),
                                    (([4.0, 4.5, 3.9], [0.5, 0.5, 0.2]), 0)])"""),
    (r"""**Task 4 (corrected resampled t-test).** Write `corrected_t(d, n_test, n_train)` returning `(t, p)` with $t = \bar d/\sqrt{(1/J + n_{test}/n_{train})s_d^2}$ and the two-sided $p$ from a $t_{J-1}$. Then store `t_c, p_c = corrected_t(cost_A - cost_B, 1600, 8000)` and `p_naive` = the p-value of `scipy.stats.ttest_rel(cost_A, cost_B)`.""",
     "def corrected_t(d, n_test, n_train):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nt_c = p_c = p_naive = None",
     "def corrected_t(d, n_test, n_train):\n    d = np.asarray(d, float); J = len(d)\n    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))\n    return t, 2 * stats.t.sf(abs(t), J - 1)\n\n\nt_c, p_c = corrected_t(cost_A - cost_B, 1600, 8000)\np_naive = stats.ttest_rel(cost_A, cost_B).pvalue",
     r"""_d = cost_A - cost_B; _t = _d.mean() / np.sqrt((1 / 6 + 0.2) * _d.var(ddof=1))
check("T4 t_c", t_c, _t, tol=1e-9)
check("T4 p_c", p_c, 2 * stats.t.sf(abs(_t), 5), tol=1e-9)
check("T4 p_naive", p_naive, stats.ttest_rel(cost_A, cost_B).pvalue, tol=1e-12)
check("T4 the corrected p is larger", bool(p_c > p_naive), True)"""),
    (r"""**Task 5 (McNemar).** Write `mcnemar_exact(b, c)` = $\min\{1, 2\,P(\mathrm{Bin}(b+c, 1/2) \le \min(b,c))\}$.""",
     "def mcnemar_exact(b, c):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def mcnemar_exact(b, c):\n    return min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5))",
     r"""check_function("T5 mcnemar_exact", mcnemar_exact, [((b, c), mcnemar([[50, b], [c, 900]], exact=True).pvalue) for b, c in [(5, 12), (30, 31), (0, 9), (40, 18)]], tol=1e-9)"""),
    (r"""**Task 6 (successive halving schedule).** Write `halving_schedule(n_cand, factor, r_min, r_max)` returning `(candidates, resources)` lists as in Part 3.3 (number of rounds = min(required, possible)).""",
     "def halving_schedule(n_cand, factor, r_min, r_max):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def halving_schedule(n_cand, factor, r_min, r_max):\n    n_req = 1 + int(np.floor(np.log(n_cand) / np.log(factor) + 1e-9))\n    n_pos = 1 + int(np.floor(np.log(r_max / r_min) / np.log(factor) + 1e-9))\n    n_it = min(n_req, n_pos)\n    return [int(np.ceil(n_cand / factor ** i)) for i in range(n_it)], [int(r_min * factor ** i) for i in range(n_it)]",
     r"""check("T6 27 candidates, factor 3", str(halving_schedule(27, 3, 300, 9600)), str(([27, 9, 3, 1], [300, 900, 2700, 8100])))
check("T6 limited by resources", str(halving_schedule(50, 2, 1000, 5000)), str(([50, 25, 13], [1000, 2000, 4000])))"""),
    (r"""**Task 7 (expected improvement).** Write `expected_improvement(mu, sd, f_best)` for a loss to **minimise**: $(f^+-\mu)\Phi(z) + \sigma\varphi(z)$, $z = (f^+-\mu)/\sigma$ (vectorised).""",
     "def expected_improvement(mu, sd, f_best):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def expected_improvement(mu, sd, f_best):\n    mu, sd = np.asarray(mu, float), np.asarray(sd, float)\n    z = (f_best - mu) / sd\n    return (f_best - mu) * stats.norm.cdf(z) + sd * stats.norm.pdf(z)",
     r"""_rng = np.random.default_rng(0); _mu, _sd = 1.0, 0.5
_mc = np.mean(np.maximum(0.8 - _rng.normal(_mu, _sd, 2_000_000), 0))
check("T7 EI matches Monte Carlo E max(f+ - F, 0)", float(expected_improvement(_mu, _sd, 0.8)), _mc, tol=2e-3)
check_function("T7 EI vectorised", expected_improvement, [((np.array([0.0, 1.0]), np.array([1.0, 1.0]), 0.0), np.array([stats.norm.pdf(0), -stats.norm.cdf(-1) + stats.norm.pdf(1)]))], tol=1e-12)"""),
    (r"""**Task 8 (cost-based threshold).** For each screen choose the threshold on the threshold lots: candidates `np.unique(np.quantile(p_thr, np.linspace(0.5, 0.999, 120)))`, minimise `screen_cost(p_thr, yb[thr_], t)["cost"]` (first minimum). Store `t_A`, `t_B` and the test-lot costs `costA_te`, `costB_te` at those thresholds.""",
     "t_A = t_B = costA_te = costB_te = None  # YOUR CODE HERE",
     "def _best_t(p, y_):\n    g = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 120)))\n    return float(g[int(np.argmin([screen_cost(p, y_, t)['cost'] for t in g]))])\nt_A, t_B = _best_t(pA_thr, yb[thr_]), _best_t(pB_thr, yb[thr_])\ncostA_te = screen_cost(pA_te, yb[te_], t_A)['cost']\ncostB_te = screen_cost(pB_te, yb[te_], t_B)['cost']",
     r"""def _bt(p, y_):
    g = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 120)))
    c = [20 * np.sum((p < t) & (y_ == 1)) + np.sum((p >= t) & (y_ == 0)) for t in g]
    return float(g[int(np.argmin(c))])
_tA, _tB = _bt(pA_thr, yb[thr_]), _bt(pB_thr, yb[thr_])
check("T8 t_A", t_A, _tA, tol=1e-12); check("T8 t_B", t_B, _tB, tol=1e-12)
_y = yb[te_]
check("T8 costA_te", costA_te, 20 * np.sum((pA_te < _tA) & (_y == 1)) + np.sum((pA_te >= _tA) & (_y == 0)))
check("T8 costB_te", costB_te, 20 * np.sum((pB_te < _tB) & (_y == 1)) + np.sum((pB_te >= _tB) & (_y == 0)))"""),
    (r"""**Task 9 (paired lot bootstrap).** Using the decisions at `t_A`, `t_B` on the test lots, compute the per-lot cost of each screen (`lots_u = np.unique(lot[te_])`), then `rng = np.random.default_rng(0)` and 2000 resamples of lot **indices** `rng.integers(0, len(lots_u), len(lots_u))`; store `ci_diff` = the 2.5/97.5 percentiles of the summed per-lot difference (A minus B).""",
     "lots_u = np.unique(lot[te_])\nci_diff = None  # YOUR CODE HERE",
     "lots_u = np.unique(lot[te_])\n_l, _y = lot[te_], yb[te_]\ncl = lambda p, t: np.array([20 * np.sum((p[_l == L] < t) & (_y[_l == L] == 1)) + np.sum((p[_l == L] >= t) & (_y[_l == L] == 0)) for L in lots_u])\ndiff = cl(pA_te, t_A) - cl(pB_te, t_B)\nrng = np.random.default_rng(0)\nci_diff = np.percentile([diff[rng.integers(0, len(lots_u), len(lots_u))].sum() for _ in range(2000)], [2.5, 97.5])",
     r"""_l, _y = lot[te_], yb[te_]; _u = np.unique(_l)
_c = lambda p, t: np.array([20 * np.sum((p[_l == L] < t) & (_y[_l == L] == 1)) + np.sum((p[_l == L] >= t) & (_y[_l == L] == 0)) for L in _u])
_dd = _c(pA_te, _tA) - _c(pB_te, _tB); _rng = np.random.default_rng(0)
check_array("T9 ci_diff", ci_diff, np.percentile([_dd[_rng.integers(0, 8, 8)].sum() for _ in range(2000)], [2.5, 97.5]), tol=1e-9)"""),
    (r"""**Task 10 (winner's curse).** With `rng = np.random.default_rng(1)`, simulate 3000 times the best (minimum) of `m = 50` CV costs drawn as `300 + 25 * rng.standard_normal(50)`. Store `optimism` = 300 minus the mean of the minima.""",
     "optimism = None  # YOUR CODE HERE",
     "rng = np.random.default_rng(1)\noptimism = 300 - np.mean([np.min(300 + 25 * rng.standard_normal(50)) for _ in range(3000)])",
     r"""_rng = np.random.default_rng(1)
check("T10 optimism", optimism, 300 - np.mean([np.min(300 + 25 * _rng.standard_normal(50)) for _ in range(3000)]), tol=1e-9)
check("T10 optimism is large (> 40)", bool(optimism > 40), True)"""),
    (r"""**Task 11 (interpretation).** Answer `True` / `False`:
- `bic_penalty_larger`: for $n \ge 8$, is the BIC penalty per parameter larger than the AIC penalty?
- `grid_beats_random_low_dim`: when only one of several knobs matters, does a grid usually beat random search with the same budget?
- `naive_t_ok_for_cv`: is the plain paired t-test on CV fold scores a valid test?
- `choose_by_auc`: should a reject screen be chosen by AUC alone?""",
     "bic_penalty_larger = None  # YOUR CODE HERE\ngrid_beats_random_low_dim = None\nnaive_t_ok_for_cv = None\nchoose_by_auc = None",
     "bic_penalty_larger = True\ngrid_beats_random_low_dim = False\nnaive_t_ok_for_cv = False\nchoose_by_auc = False",
     r"""check("T11 bic_penalty_larger", bic_penalty_larger, True)
check("T11 grid_beats_random_low_dim", grid_beats_random_low_dim, False)
check("T11 naive_t_ok_for_cv", naive_t_ok_for_cv, False)
check("T11 choose_by_auc", choose_by_auc, False)"""),
]
def build(kind: str):
    head = (f"# m45 Model selection: {kind}\n\n"
            "Data: `trim_curve(n=50, seed=3)` for degree selection, and `ws_ft_lots(seed=2, fail_rate=0.02)` with a "
            "logistic screen A and a depth-4 tree B (fit on lots 0-11, threshold lots 12-15, test lots 16-23). "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def compute_assets() -> None:
    """Run the lot-grouped CV of the four screens once and save out-of-fold scores for the Streamlit page."""
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    from dslearn.data_m44_m45 import ws_ft_lots, screen_cost, FEATS
    ns = dict(np=np, pd=pd, xgb=xgb, LogisticRegression=LogisticRegression, DecisionTreeClassifier=DecisionTreeClassifier,
              MLPClassifier=MLPClassifier, make_pipeline=make_pipeline, StandardScaler=StandardScaler,
              roc_auc_score=roc_auc_score, screen_cost=screen_cost, FEATS=FEATS)
    exec(BENCH_CODE, ns)
    device = "cuda"
    try:
        xgb.XGBClassifier(n_estimators=2, device="cuda").fit(np.random.rand(50, 2), np.arange(50) % 2)
    except Exception:
        device = "cpu"
    df = ws_ft_lots(seed=1, fail_rate=0.02)
    X, y, lot = ns["prep"](df), df.ft_fail.to_numpy(), df.lot.to_numpy()
    cv, oof, _ = ns["grouped_cv"](X, y, lot, ns["make_models"](device))
    out = {"y": y.tolist(), "lot": lot.tolist(), "device": device,
           "oof": {k: np.round(v, 6).tolist() for k, v in oof.items()},
           "folds": cv.to_dict(orient="list")}
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    (OUT / "assets" / "cv_benchmark.json").write_text(json.dumps(out))
    print("xgboost device:", device)
    print(cv.groupby("model")[["auc", "cost"]].mean().round(3))
    print("wrote assets/cv_benchmark.json")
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
