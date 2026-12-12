"""Generate the m41 validation & leakage notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m41.py
Idempotent: overwrites the three notebooks in modules/b6_trustworthy/m41_validation_leakage/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py / make_m40.py.
Data: dslearn/data_m41_m42.py (ws_ft_lots: lots in time order, wafers, rare FT fails, lot shift, drift, retests,
an FT-derived leakage column; noise_table; bias_variance_sim).
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b6_trustworthy" / "m41_validation_leakage"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import (KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit, LeaveOneGroupOut,
                                     cross_val_score, GridSearchCV)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from dslearn.data_m41_m42 import ws_ft_lots, noise_table, true_curve, bias_variance_sim
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m41_validation_leakage")
use_style()
warnings.filterwarnings("ignore", message=".*groups parameter is ignored.*")
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
def xgb_device():
    # GPU first: use CUDA when this xgboost build and the machine have it, else say so loudly.
    try:
        m = xgb.XGBClassifier(n_estimators=2, device="cuda", n_jobs=4).fit(np.random.rand(64, 2), np.arange(64) % 2)
        return json.loads(m.get_booster().save_config())["learner"]["generic_param"]["device"]
    except Exception:
        return "cpu"
DEVICE = xgb_device()
print("xgboost", xgb.__version__, "| device used for every tree model in this notebook:", DEVICE)
if not DEVICE.startswith("cuda"):
    print("WARNING: NO GPU for xgboost - running on the CPU (same results, only slower).")
def make_xgb(depth=3, n_est=150, lr=0.1):
    return xgb.XGBClassifier(n_estimators=n_est, max_depth=depth, learning_rate=lr, subsample=1.0,
                             tree_method="hist", device=DEVICE, n_jobs=4, random_state=0)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m41 Validation & leakage: lesson
**Question this module answers:** *"My WS->FT screen shows AUC 0.95 in cross-validation. Will it still be that good on next month's lots, or did my validation lie to me?"*
Every model in this course was judged on held-out data. This module asks **which** held-out data. On test data the honest answer is almost never "a random 20 % of the dies": dies come in **wafers and lots** that share a process history, lots arrive **in time order** and drift, the same die can appear **twice** (retests), and some columns are only known **after** final test. Each of these silently inflates a random cross-validation score. This module measures every inflation live and ends with a leakage checklist.
| Part | Content |
|---|---|
| 1 | How it thinks: the generalisation error is about *future lots*; a picture of random vs grouped folds |
| 2 | The math: bias-variance decomposition derived, the k-fold estimator, its bias and variance (correlated fold means), grouped and time-ordered targets, the selection bias that nested CV removes |
| 3 | Build it from scratch (NumPy): k-fold, group k-fold and forward-chaining splitters matched index-for-index to sklearn; cross-validation loop matched to `cross_val_score`; the bias-variance identity checked numerically |
| 4 | Statistics: the variance of the CV estimate and why the naive standard error is wrong; random vs GroupKFold by lot against the true new-lot score; time-ordered splits under drift; nested CV |
| 5 | Data: choosing the splitting unit (die, retest, wafer, lot, time) |
| 6 | Library version: every sklearn splitter, `Pipeline`, `GridSearchCV` with groups, every parameter explained |
| 7 | Failure modes = leakage, each live: target leakage (an FT-derived column), preprocessing fitted on all data, retests across folds, feature selection outside CV, the same lot in train and test |
| 8 | Apply to test data: an honest leave-one-lot-out screening estimate (capture, overkill, escapes, cost) and the leakage checklist; graded assignment |
**Prerequisites:** m04 (estimation, standard error), m09 (logistic regression, overkill / escapes), m15-m17 (trees, boosting, the lot split), m40 (honest benchmark protocol).
**Screening vocabulary (m17 / m40):** a screen rejects dies whose predicted FT-fail probability is at or above a threshold. *Capture* = share of FT fails rejected; *overkill* = good dies rejected; *escapes* = FT fails shipped; cost $= 20\,n_{\text{esc}} + n_{\text{ovk}}$.
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck) › Chapter 6. Statistical Machine Learning › Boosting / Hyperparameters and Cross-Validation › p.297 (k folds; each model is trained on the data not in the fold and evaluated on the fold; the hyperparameters with the lowest error averaged over the folds are chosen).
- Not in the course library, cited from the original sources: Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, 2nd ed., sections 7.3 (bias-variance), 7.10 (cross-validation, 7.10.2 "the wrong and right way"); Bengio & Grandvalet, *No unbiased estimator of the variance of k-fold cross-validation* (JMLR 2004); Varma & Simon, *Bias in error estimation when using cross-validation for model selection* (BMC Bioinformatics 2006); Kaufman, Rosset & Perlich, *Leakage in data mining* (ACM TKDD 2012); Roberts et al., *Cross-validation strategies for data with temporal, spatial, hierarchical structure* (Ecography 2017).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks: validation must imitate deployment
A screening model is trained on lots that are already tested and then used on **lots that do not exist yet**. The number we want is the **generalisation error on new lots**. Cross-validation estimates it by hiding some data, training on the rest and scoring the hidden part. It only works if the hidden part is *as new to the model* as a future lot will be.
The data of this module, `ws_ft_lots`: 12 lots in time order, 4 wafers each, 120 dies per wafer (5760 dies), about 3 % FT fails. Every lot has a hidden fail effect (log-odds sd 1.5) and a fingerprint (a chuck temperature and small vref / Idd offsets). The picture shows which lot each die of each test fold comes from, for a random 5-fold split and for GroupKFold by lot.
"""),
code(r"""
df = ws_ft_lots(lot_sd=1.5, seed=0)
FEATS = df.attrs["features"]
X, y, lots = df[FEATS].to_numpy(), df["ft_fail"].to_numpy(), df["lot"].to_numpy()
print(f"{len(df)} dies, {df['lot'].nunique()} lots, {df['wafer'].nunique()} wafers, FT fail rate {y.mean():.2%}")
print("fail rate per lot:", df.groupby("lot")["ft_fail"].mean().round(3).to_dict())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, (name, cv) in zip(axes, [("random StratifiedKFold(5)", StratifiedKFold(5, shuffle=True, random_state=0)),
                                 ("GroupKFold(6) by lot", GroupKFold(6))]):
    M = np.zeros((cv.get_n_splits(), 12))
    for k, (_, te) in enumerate(cv.split(X, y, lots)):
        for l in np.unique(df["lot_seq"].to_numpy()[te]):
            M[k, l] = np.mean(df["lot_seq"].to_numpy()[te] == l)
    ax.imshow(M > 0, cmap="Blues", aspect="auto")
    ax.set(title=name, xlabel="lot (time order)", ylabel="test fold", xticks=range(12), xticklabels=range(1, 13))
plt.tight_layout()
plt.show()
n_lots_per_fold = [len(np.unique(lots[te])) for _, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)]
check("a random fold contains dies of every lot", bool(min(n_lots_per_fold) == 12), True)
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
**Reading the picture.** In the random split every test fold touches all 12 lots: for each test die, 80 % of its lot mates are in the training set, so the model has *seen its lot*. In GroupKFold every lot is entirely in one test fold: the model is scored on lots it has never seen, which is the deployment situation.
## Part 2. The math, step by step
### 2.1 Generalisation error and the bias-variance decomposition
Data $y = f(x) + \varepsilon$, $E[\varepsilon] = 0$, $\operatorname{Var}\varepsilon = \sigma^2$. A training set $\mathcal T$ gives a fitted $\hat f_{\mathcal T}$. At a fixed point $x_0$ with a new noise draw, the expected squared error over training sets and noise is
$$\operatorname{Err}(x_0) = E\big[(y_0 - \hat f(x_0))^2\big],\qquad y_0 = f(x_0) + \varepsilon_0.$$
Write $\bar f(x_0) = E_{\mathcal T}[\hat f(x_0)]$ and add and subtract: $y_0 - \hat f = \varepsilon_0 + (f - \bar f) + (\bar f - \hat f)$. Square and take expectations. The cross terms vanish: $\varepsilon_0$ is independent of $\mathcal T$ with mean 0, $f - \bar f$ is a constant, and $E[\bar f - \hat f] = 0$. So
$$\operatorname{Err}(x_0) = \underbrace{\sigma^2}_{\text{irreducible}} + \underbrace{\big(f(x_0) - \bar f(x_0)\big)^2}_{\text{bias}^2} + \underbrace{E\big[(\hat f(x_0) - \bar f(x_0))^2\big]}_{\text{variance}}.$$
A flexible model (high polynomial degree, deep tree, small $k$ in kNN) has small bias and large variance; a rigid one the reverse. Validation is how we find the sweet spot, so validation has to estimate $\operatorname{Err}$ honestly.
### 2.2 Training error is optimistic
The training error reuses the data that chose $\hat f$. For a linear smoother with $d$ effective parameters and squared loss, $E[\text{Err}_{\text{in}}] - E[\overline{\text{err}}] = \frac{2d}{n}\sigma^2$ (ESL 7.4): the optimism grows with flexibility and shrinks with $n$. We therefore need data the model did not see.
### 2.3 The k-fold cross-validation estimator
Partition the $n$ rows into $K$ folds $F_1..F_K$. $\hat f^{-k}$ is fitted without fold $k$. The CV estimate is
$$\widehat{\operatorname{Err}}_{CV} = \frac1n\sum_{k=1}^K\sum_{i\in F_k} L\big(y_i, \hat f^{-k}(x_i)\big) = \sum_k \frac{n_k}{n}\,e_k,\qquad e_k = \frac1{n_k}\sum_{i\in F_k} L(y_i, \hat f^{-k}(x_i)).$$
**Bias.** Each $\hat f^{-k}$ is trained on $\frac{K-1}{K}n$ rows, so CV estimates the error of a slightly *smaller* training set: a small pessimistic bias (largest for $K = 2$, almost none for leave-one-out).
**Variance.** With equal folds, $\widehat{\operatorname{Err}}_{CV} = \frac1K\sum_k e_k$ and
$$\operatorname{Var}\big(\widehat{\operatorname{Err}}_{CV}\big) = \frac1{K^2}\Big(\sum_k \operatorname{Var} e_k + \sum_{j\neq k}\operatorname{Cov}(e_j, e_k)\Big) = \frac{\sigma_e^2}{K} + \frac{K-1}{K}\,\rho\,\sigma_e^2$$
if every fold has variance $\sigma_e^2$ and every pair correlation $\rho$. The **fold errors are correlated** ($\rho \ne 0$): any two training sets share a fraction $\frac{K-2}{K-1}$ of their rows, and all folds come from the *same* sample, so an unusual sample shifts all $e_k$ together. The usual "standard error" $s_e/\sqrt K$ ignores the second term: it is wrong whenever $\rho \neq 0$, and Bengio & Grandvalet (2004) proved that no unbiased estimator of $\operatorname{Var}(\widehat{\operatorname{Err}}_{CV})$ exists from one sample. As $K$ grows, the first term shrinks but the second does not: the variance cannot go below $\rho\,\sigma_e^2$.
### 2.4 Grouped data: which error does CV estimate?
Let die $i$ of lot $l$ have fail log-odds $\eta_i = g(x_i) + u_l$ with a hidden lot effect $u_l \sim N(0, \tau^2)$. A flexible model trained with random folds sees most of lot $l$ and can learn $u_l$ through the lot fingerprint (chuck temperature, vref offset). Random CV then estimates
$$\operatorname{Err}_{\text{seen lot}} = E\big[L(y, \hat f(x)) \mid \text{lot of } x \text{ in training}\big],$$
but deployment needs $\operatorname{Err}_{\text{new lot}}$, where $u_l$ is unknown. When $\tau^2 > 0$, $\operatorname{Err}_{\text{seen lot}} < \operatorname{Err}_{\text{new lot}}$: random CV is **optimistic**. **GroupKFold** keeps every group (lot) in exactly one fold, so each test fold is a set of unseen lots and the estimate targets $\operatorname{Err}_{\text{new lot}}$. The effective sample size for this question is the number of lots, not dies: 12 lots give a noisy estimate however many dies they hold.
### 2.5 Time order: forward chaining
If the process drifts, future lots differ from all past lots. **Forward chaining** (sklearn `TimeSeriesSplit`) trains on lots $1..m$ and tests on lot $m+1$ (or a block after an optional gap), for $m = m_0, .., L-1$. It never lets the model see the future, so it estimates the error one step ahead. Random folds interpolate between past and future lots and are optimistic under drift.
### 2.6 Model selection bias and nested cross-validation
Tuning tries $M$ settings and keeps the best CV score $\max_j \widehat{\operatorname{Err}}_j$ (for AUC, the max; for error, the min). Each $\widehat{\operatorname{Err}}_j = \operatorname{Err}_j + \delta_j$ with noise $\delta_j$. Because the maximum is convex, Jensen's inequality gives
$$E\big[\max_j(\operatorname{Err}_j + \delta_j)\big] \;\ge\; \max_j \operatorname{Err}_j,$$
and for $M$ equally good settings with independent $\delta_j \sim N(0, s^2)$ the bias is about $s\sqrt{2\ln M}$. The selected score is optimistic. **Nested CV** puts the whole tuning procedure inside an outer loop: for each outer fold, tune by inner CV on the outer-training part only, refit, and score once on the outer test fold. The outer score estimates the error of *the procedure "tune, then fit"*, which is what you deploy.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
### 3.1 Three splitters, matched to sklearn index for index
- **k-fold (no shuffle):** consecutive blocks; the first $n \bmod K$ folds get one extra row.
- **Group k-fold:** sort groups by size (largest first) and put each into the currently lightest fold (balanced, groups never split).
- **Forward chaining on lots:** train on all lots before the test lot.
"""),
code(r"""
def kfold_test_indices(n, k):
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    stops = np.cumsum(sizes)
    return [np.arange(s - z, s) for s, z in zip(stops, sizes)]
def group_kfold_fold_of(groups, k):
    uniq, gidx = np.unique(groups, return_inverse=True)
    counts = np.bincount(gidx)
    order = np.argsort(counts, kind="stable")[::-1]          # largest group first
    load, fold_of_group = np.zeros(k), np.zeros(len(uniq), int)
    for g in order:
        f = int(np.argmin(load))                              # lightest fold so far
        load[f] += counts[g]
        fold_of_group[g] = f
    return fold_of_group[gidx]
def forward_chain_lots(lot_seq, n_test_lots):
    L = int(lot_seq.max()) + 1
    return [(np.where(lot_seq < m)[0], np.where(lot_seq == m)[0]) for m in range(L - n_test_lots, L)]
ours = kfold_test_indices(103, 5)
theirs = [te for _, te in KFold(5).split(np.zeros(103))]
check("k-fold test indices = sklearn KFold", all(np.array_equal(a, b) for a, b in zip(ours, theirs)), True)
groups_w = df["wafer"].to_numpy()
fold_w = group_kfold_fold_of(groups_w, 5)
sk = [np.sort(te) for _, te in GroupKFold(5).split(X, y, groups_w)]
mine = [np.where(fold_w == f)[0] for f in range(5)]
check("group k-fold test sets = sklearn GroupKFold (wafers)", sorted(map(tuple, sk)) == sorted(map(tuple, mine)), True)
seq = df["lot_seq"].to_numpy()
fc = forward_chain_lots(seq, 4)
tss = list(TimeSeriesSplit(n_splits=4, test_size=1).split(np.arange(12)))   # on the 12 lots
same = all(np.array_equal(np.unique(seq[tr]), a) and np.array_equal(np.unique(seq[te]), b) for (tr, te), (a, b) in zip(fc, tss))
check("forward chaining on lots = sklearn TimeSeriesSplit on the lot sequence", same, True)
print("fold sizes (wafer groups):", np.bincount(fold_w), "| forward-chain train sizes:", [len(tr) for tr, _ in fc])
"""),
md(r"""
### 3.2 The cross-validation loop, matched to `cross_val_score`
Logistic regression on the standardised WS features, AUC per fold, GroupKFold(6) by lot. The scaler is fitted **inside** each training fold (Part 7.2 shows why).
"""),
code(r"""
def cv_scores(make_model, X_, y_, splits):
    out = []
    for tr, te in splits:
        mu, sd = X_[tr].mean(0), X_[tr].std(0)
        m = make_model().fit((X_[tr] - mu) / sd, y_[tr])
        out.append(roc_auc_score(y_[te], m.predict_proba((X_[te] - mu) / sd)[:, 1]))
    return np.array(out)
splits_lot = list(GroupKFold(6).split(X, y, lots))
ours = cv_scores(lambda: LogisticRegression(max_iter=2000), X, y, splits_lot)
sk = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y, groups=lots,
                     cv=GroupKFold(6), scoring="roc_auc")
check_array("from-scratch CV fold AUCs = cross_val_score(Pipeline)", ours, sk, tol=1e-8)
print("fold AUCs:", ours.round(4), "| max |diff| vs sklearn:", float(np.abs(ours - sk).max()))
"""),
md(r"""
### 3.3 The bias-variance identity, numerically
200 training sets of 40 points from a known curve (`true_curve`, an INL-like bow), noise sd 0.3. For polynomial degrees 1..10 fit every set, evaluate on a grid, and compute $\text{bias}^2$ and variance averaged over the grid. The identity $\overline{(\hat f - f)^2} = \text{bias}^2 + \text{variance}$ must hold exactly; adding fresh noise to the targets must add $\sigma^2$.
"""),
code(r"""
xs, ys = bias_variance_sim(n=40, noise_sd=0.3, n_sets=200, seed=0)
x0 = np.linspace(-1.9, 1.9, 120)
f0 = true_curve(x0)
rng = np.random.default_rng(5)
rows = []
for d in range(1, 11):
    P = np.array([np.polyval(np.polyfit(xs[s], ys[s], d), x0) for s in range(len(xs))])   # (sets, grid)
    fbar = P.mean(0)
    bias2, var = np.mean((fbar - f0) ** 2), np.mean(P.var(0))
    mse_f = np.mean((P - f0) ** 2)
    y0 = f0 + rng.normal(0, 0.3, P.shape)                                                     # fresh noisy targets
    rows.append({"degree": d, "bias2": bias2, "variance": var, "bias2+var": bias2 + var, "E(fhat-f)^2": mse_f,
                 "test MSE": np.mean((y0 - P) ** 2)})
bv = pd.DataFrame(rows).set_index("degree")
display(bv.round(4))
check_array("E[(fhat - f)^2] = bias^2 + variance (exact identity)", bv["E(fhat-f)^2"], bv["bias2+var"], tol=1e-10)
check_array("test MSE = sigma^2 + bias^2 + variance (Monte Carlo)", bv["test MSE"], 0.09 + bv["bias2+var"], tol=0.01)
fig, ax = new_figure("Bias-variance trade-off (polynomial fits, n = 40)", "polynomial degree", "error")
ax.plot(bv.index, bv["bias2"], "o-", label="bias^2")
ax.plot(bv.index, bv["variance"], "o-", label="variance")
ax.plot(bv.index, bv["test MSE"], "o-", label="test MSE = sigma^2 + bias^2 + variance")
ax.axhline(0.09, color="grey", ls=":", label="sigma^2 (irreducible)")
ax.set_ylim(0, 0.6)
ax.legend()
plt.show()
best_d = int(bv["test MSE"].idxmin())
print("degree with the lowest test MSE:", best_d)
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 How noisy is a CV estimate, and why the naive standard error is wrong
Same 200 training sets, a degree-3 polynomial, 5-fold CV on each set. For every set we know the **true** error of the model fitted on all 40 points ($\sigma^2$ + its squared distance to the true curve), so we can see how well CV tracks it.
"""),
code(r"""
K, deg = 5, 3
E_fold, cv_est, err_true, naive_se = [], [], [], []
folds = kfold_test_indices(40, K)
for s in range(len(xs)):
    e = []
    for te in folds:
        tr = np.setdiff1d(np.arange(40), te)
        c = np.polyfit(xs[s, tr], ys[s, tr], deg)
        e.append(np.mean((ys[s, te] - np.polyval(c, xs[s, te])) ** 2))
    e = np.array(e)
    E_fold.append(e)
    cv_est.append(e.mean())
    naive_se.append(e.std(ddof=1) / np.sqrt(K))
    err_true.append(0.09 + np.mean((np.polyval(np.polyfit(xs[s], ys[s], deg), x0) - f0) ** 2))
E_fold, cv_est, err_true = np.array(E_fold), np.array(cv_est), np.array(err_true)
C = np.cov(E_fold.T)                       # 5 x 5 covariance of the fold errors over the 200 samples
sig2 = np.mean(np.diag(C))
rho = (C.sum() - np.trace(C)) / (K * (K - 1)) / sig2
check("Var(CV) = mean of the fold covariance matrix (exact for equal folds)", float(np.var(cv_est, ddof=1)), float(C.mean()), tol=1e-10)
formula = sig2 / K + (K - 1) / K * rho * sig2
print(f"sigma_e^2 = {sig2:.5f}, average fold correlation rho = {rho:.3f}")
print(f"sd of the CV estimate over samples: {np.std(cv_est, ddof=1):.4f}; formula sqrt(s2/K + (K-1)/K rho s2) = {np.sqrt(formula):.4f}")
print(f"average naive SE s_e/sqrt(K) = {np.mean(naive_se):.4f}")
print(f"mean CV estimate {cv_est.mean():.4f} vs mean true error {err_true.mean():.4f} (CV trains on 32 of 40 points: pessimistic)")
print(f"correlation between CV estimate and true error over the samples: {np.corrcoef(cv_est, err_true)[0, 1]:.2f}")
check("CV is pessimistic on average (smaller training sets)", bool(cv_est.mean() > err_true.mean()), True)
fig, ax = new_figure("One CV estimate per training set (degree 3, K = 5)", "true error of the full-data fit", "5-fold CV estimate")
ax.scatter(err_true, cv_est, s=12)
lim = [0.05, max(cv_est.max(), err_true.max())]
ax.plot(lim, lim, "k:", lw=1)
plt.show()
"""),
md(r"""
**Reading the result.** The fold errors of one sample are correlated (the printed $\rho$), so the naive standard error $s_e/\sqrt K$ does not describe the sample-to-sample spread of the CV estimate; the formula with $\rho$ does (exactly, because it is the same covariance matrix). The scatter shows the famous weakness of CV (ESL 7.12): the CV estimate tracks the *average* error of the procedure well but is only weakly correlated with the true error of the particular fitted model. Treat a CV score as an estimate with a wide error bar, and on test data compare models on the **same folds** (paired differences cancel much of the shared noise).
### 4.2 Random KFold vs GroupKFold by lot, against the truth
The truth is available here: fit on all 12 lots and score 12 **new** lots generated with another seed (new lot effects, new fingerprints). Model: gradient boosting (m17 settings, depth 3), the kind of flexible model that can learn a lot fingerprint.
"""),
code(r"""
def cv_auc(model_fn, X_, y_, splits):
    return np.array([roc_auc_score(y_[te], model_fn().fit(X_[tr], y_[tr]).predict_proba(X_[te])[:, 1]) for tr, te in splits])
t0 = time.time()
auc_rand = cv_auc(make_xgb, X, y, StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
auc_grp = cv_auc(make_xgb, X, y, GroupKFold(6).split(X, y, lots))
df_new = ws_ft_lots(lot_sd=1.5, seed=1)
auc_new = roc_auc_score(df_new["ft_fail"], make_xgb().fit(X, y).predict_proba(df_new[FEATS].to_numpy())[:, 1])
gap_tab = pd.DataFrame({"mean AUC": [auc_rand.mean(), auc_grp.mean(), auc_new],
                        "sd over folds": [auc_rand.std(ddof=1), auc_grp.std(ddof=1), np.nan]},
                       index=["random StratifiedKFold(5)", "GroupKFold(6) by lot", "truth: 12 new lots"])
display(gap_tab.round(3))
print(f"optimistic gap random - grouped = {auc_rand.mean() - auc_grp.mean():.3f}; {time.time() - t0:.0f} s on {DEVICE}")
check("random KFold is more optimistic than GroupKFold", bool(auc_rand.mean() > auc_grp.mean() + 0.01), True)
check("GroupKFold is closer to the new-lot truth than random KFold",
      bool(abs(auc_grp.mean() - auc_new) < abs(auc_rand.mean() - auc_new)), True)
"""),
md(r"""
The grouped folds also vary much more from fold to fold: a fold is a set of two whole lots, and lots differ. That spread is real information (how much the screen varies from lot to lot), which random folds hide.
### 4.3 Time-ordered splits under process drift
`ws_ft_lots(drift=1.0)`: the leakage test drifts up over the 12 lots and loses part of its predictive weight (concept drift). Pretend it is the end of lot 8: we may use lots 1-8 to estimate how good the model will be on lots 9-12, which we then reveal as the truth.
"""),
code(r"""
dd = ws_ft_lots(lot_sd=0.5, drift=1.0, seed=0)
Xd, yd, sd_ = dd[FEATS].to_numpy(), dd["ft_fail"].to_numpy(), dd["lot_seq"].to_numpy()
past, future = sd_ < 8, sd_ >= 8
Xp, yp, sp = Xd[past], yd[past], sd_[past]
est = {"random StratifiedKFold(5)": cv_auc(make_xgb, Xp, yp, StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, yp)).mean(),
       "GroupKFold(4) by lot": cv_auc(make_xgb, Xp, yp, GroupKFold(4).split(Xp, yp, sp)).mean(),
       "forward chaining (train 1..m, test m+1)": cv_auc(make_xgb, Xp, yp, forward_chain_lots(sp, 4)).mean()}
truth_future = roc_auc_score(yd[future], make_xgb().fit(Xp, yp).predict_proba(Xd[future])[:, 1])
time_tab = pd.Series(est | {"truth: lots 9-12": truth_future}, name="AUC")
display(time_tab.round(3).to_frame())
check("forward chaining is the least optimistic estimate under drift", bool(est["forward chaining (train 1..m, test m+1)"] == min(est.values())), True)
check("random KFold overestimates the future", bool(est["random StratifiedKFold(5)"] > truth_future), True)
"""),
md(r"""
### 4.4 Model selection bias and nested CV
**A clean demonstration on pure noise.** `noise_table`: 120 dies, 300 noise features, random labels, so every model's true AUC is 0.5. Candidates: 40 logistic models, each on a different random set of 10 features. Pick the best by 5-fold CV: its score is optimistic. Nested CV (outer 5 folds, the same selection repeated on each outer-training part) scores the whole procedure.
"""),
code(r"""
Xn, yn = noise_table(n=120, p=300, seed=0)
cand = [np.random.default_rng(j).choice(300, 10, replace=False) for j in range(40)]
def cv_auc_cols(cols, Xa, ya, n_splits=5, seed=0):
    s = []
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(Xa, ya):
        m = LogisticRegression(max_iter=1000).fit(Xa[tr][:, cols], ya[tr])
        s.append(roc_auc_score(ya[te], m.predict_proba(Xa[te][:, cols])[:, 1]))
    return float(np.mean(s))
inner = np.array([cv_auc_cols(c, Xn, yn) for c in cand])
best_flat = inner.max()
outer = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(Xn, yn):
    sc = [cv_auc_cols(c, Xn[tr], yn[tr]) for c in cand]
    cb = cand[int(np.argmax(sc))]
    m = LogisticRegression(max_iter=1000).fit(Xn[tr][:, cb], yn[tr])
    outer.append(roc_auc_score(yn[te], m.predict_proba(Xn[te][:, cb])[:, 1]))
print(f"best of 40 candidates by CV (non-nested): AUC {best_flat:.3f}  (true AUC of every candidate = 0.5)")
print(f"nested CV of 'pick the best of 40': AUC {np.mean(outer):.3f} +- {np.std(outer, ddof=1):.3f}")
print(f"spread of candidate CV scores s = {inner.std(ddof=1):.3f}; s*sqrt(2 ln 40) = {inner.std(ddof=1) * np.sqrt(2 * np.log(40)):.3f}")
check("the selected (non-nested) score is optimistic on noise", bool(best_flat > 0.6), True)
check("nested CV is close to the truth 0.5", bool(abs(np.mean(outer) - 0.5) < 0.1), True)
"""),
md(r"""
**On the lot data, matched to sklearn.** Tune $k$ of a kNN screen with GroupKFold(4) by lot. The from-scratch inner loop must give exactly `GridSearchCV(...).cv_results_["mean_test_score"]` (same folds, same scaler-in-pipeline); the nested loop uses LeaveOneGroupOut-style outer folds of 3 lots each.
"""),
code(r"""
ks = [5, 15, 41, 101, 201]
def knn_pipe(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
def inner_scores(Xa, ya, ga):
    sp_ = list(GroupKFold(4).split(Xa, ya, ga))
    return np.array([np.mean([roc_auc_score(ya[te], knn_pipe(k).fit(Xa[tr], ya[tr]).predict_proba(Xa[te])[:, 1])
                              for tr, te in sp_]) for k in ks])
ours_inner = inner_scores(X, y, lots)
gs = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": ks},
                  cv=GroupKFold(4), scoring="roc_auc").fit(X, y, groups=lots)
check_array("from-scratch inner CV = GridSearchCV mean_test_score", ours_inner, gs.cv_results_["mean_test_score"], tol=1e-10)
nested = []
for tr, te in GroupKFold(4).split(X, y, lots):
    k_best = ks[int(np.argmax(inner_scores(X[tr], y[tr], lots[tr])))]
    nested.append(roc_auc_score(y[te], knn_pipe(k_best).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]))
print("inner CV AUC per k:", dict(zip(ks, ours_inner.round(4))), "| best_params_:", gs.best_params_)
print(f"non-nested best score {gs.best_score_:.4f} vs nested estimate {np.mean(nested):.4f}")
check("nested estimate is not above the non-nested best score", bool(np.mean(nested) <= gs.best_score_ + 1e-9), True)
"""),
md(r"""
Here the best $k$ is the largest one tried: when the optimum sits at the edge of the grid, extend the grid before trusting it. With only 5 candidates and a large table the selection bias is small (the noise demo had 40 candidates and 120 rows); the bias grows with the number of settings tried and with the noise of each CV score. Report the nested number, or tune on lots 1-8 and report once on untouched lots.
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: choose the splitting unit before anything else
Ask: *"When the model is used, what will be new?"* The split must make exactly that new in every test fold.
| Structure in the data | What leaks if ignored | Split on | sklearn |
|---|---|---|---|
| Retests / re-probes of the same die | the same die (same truth, almost the same readings) in train and test | `die_id` (or wafer + x + y) | `GroupKFold(groups=die_id)` |
| Dies of one wafer share a defect field | wafer-level patterns learned from wafer mates | `wafer` | `GroupKFold(groups=wafer)` |
| Lots share process history, equipment, time | the lot effect and the lot fingerprint | `lot` (the usual default for screens) | `GroupKFold`, `LeaveOneGroupOut`, `StratifiedGroupKFold` |
| Lots arrive in time order, the process drifts | the future | time (lot start date) | `TimeSeriesSplit` on lots, with a `gap` for lots in flight |
| Several products / test programs | product-specific behaviour | product | grouped, or one model per product |
| Columns measured after the decision point (FT readings, bin, retest flag, rework) | the outcome itself | remove the column | (no split fixes target leakage) |
Rules of thumb:
- Group at the **coarsest level that will be new at deployment**: for a WS screen applied to new lots, the lot.
- Rare fails and few lots: use `StratifiedGroupKFold` so every fold still has fails, or leave-one-lot-out and report the spread over lots.
- Keep a final **untouched** block of the latest lots for one report at the very end.
- Every data-dependent step (scaling, imputation, encoding, feature selection, resampling of m42, threshold choice) goes **inside** the training fold: a `Pipeline`.
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: the sklearn splitters and tuning, every parameter explained
| Object / parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `KFold(n_splits, shuffle, random_state)` | K folds of consecutive rows (shuffled if asked) | 5, `shuffle=True` with a fixed seed | only when rows are independent (rarely true for dies) |
| `StratifiedKFold` | as KFold, but every fold keeps the class ratio | for rare fails | a fold with 0 fails has no AUC |
| `GroupKFold(n_splits)` | groups (lots) never split; balanced fold sizes | K = 4-6 for 8-20 lots | estimates the new-lot error (4.2) |
| `StratifiedGroupKFold(n_splits, shuffle, random_state)` | groups kept whole, class ratio balanced as far as possible | for rare fails with lots | combines both needs |
| `LeaveOneGroupOut()` | one fold per lot | when lots are few (< 10) | maximum training data, per-lot spread |
| `TimeSeriesSplit(n_splits, test_size, gap)` | train on the past, test on the next block; `gap` rows skipped between | apply to the **lot sequence**, `test_size=1` lot, `gap` = lots still in production | never trains on the future (4.3) |
| `cross_val_score(est, X, y, groups=, cv=, scoring=)` | runs the loop and returns one score per fold | `scoring="roc_auc"` or `"average_precision"` (m42) | pass `groups` or the grouped splitter does not work |
| `cross_validate(..., return_train_score=True)` | also the training scores and fit times | use it to see over-fitting | train >> test score = variance |
| `Pipeline` / `make_pipeline(scaler, model)` | the preprocessing is refitted inside every training fold | always | removes preprocessing leakage (7.2) |
| `GridSearchCV(est, grid, cv=GroupKFold(4), scoring=, refit=True)` + `.fit(X, y, groups=lots)` | tries every setting with inner CV, refits the best on all data | keep the grid small | `best_score_` is optimistic (4.4) |
| `cross_val_score(GridSearchCV(...), X, y, cv=outer)` | nested CV | outer grouped too | needs groups routed to the inner splitter (sklearn metadata routing) or the explicit loop of 4.4 |
"""),
code(r"""
from sklearn.model_selection import StratifiedGroupKFold
sgk = StratifiedGroupKFold(5, shuffle=True, random_state=0)
fails_per_fold = [int(y[te].sum()) for _, te in sgk.split(X, y, lots)]
gk_fails = [int(y[te].sum()) for _, te in GroupKFold(5).split(X, y, lots)]
print("FT fails per test fold, StratifiedGroupKFold:", fails_per_fold, "| GroupKFold:", gk_fails)
logo = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X, y, groups=lots,
                       cv=LeaveOneGroupOut(), scoring="roc_auc")
print("leave-one-lot-out AUC per lot:", logo.round(3), f"mean {np.nanmean(logo):.3f}, sd {np.nanstd(logo, ddof=1):.3f}")
print("lots without any FT fail have no AUC (nan):", [l for l, a in zip(sorted(set(lots)), logo) if np.isnan(a)], "-> a reason for StratifiedGroupKFold or pooled out-of-fold scoring")
check("leave-one-lot-out gives one score per lot", len(logo), 12)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes: leakage, each demonstrated live
Leakage = information in the training or evaluation pipeline that will not exist when the model is used. It always makes the validation score **better** than reality, so it is never caught by "the score looks fine".
### 7.1 Target leakage: an FT-derived column
`ft_idd_ma` is the supply current measured **at final test**. FT fails are partly *defined* by it, so it predicts the FT result almost perfectly, but it does not exist at wafer sort when the screen decides.
"""),
code(r"""
Xleak = np.c_[X, df["ft_idd_ma"].to_numpy()]
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
auc_ok = cross_val_score(pipe, X, y, groups=lots, cv=GroupKFold(6), scoring="roc_auc").mean()
auc_leak = cross_val_score(pipe, Xleak, y, groups=lots, cv=GroupKFold(6), scoring="roc_auc").mean()
single = {c: max(roc_auc_score(y, df[c]), 1 - roc_auc_score(y, df[c])) for c in FEATS + ["ft_idd_ma"]}
print(f"GroupKFold AUC: WS features only {auc_ok:.3f}, with ft_idd_ma {auc_leak:.3f}")
print("single-column AUC scan:", {k: round(v, 3) for k, v in single.items()})
suspects = [c for c, a in single.items() if a > 0.95]
check("the leakage scan flags exactly ft_idd_ma", suspects, ["ft_idd_ma"])
check("the leaky column inflates the AUC", bool(auc_leak > auc_ok + 0.05), True)
"""),
md(r"""
**Check you can run:** a single-column AUC scan; any column above about 0.95 alone is suspect. Then ask of every column: *is it measured before the decision point?* Usual suspects in test data: FT readings, bin or soft-bin, retest flag, rework / skip flags, "date tested at FT", fields filled in after disposition.
### 7.2 Preprocessing fitted on all data
Two cases. (a) Standardising on all dies before CV: the mean and sd move very little, so the leak is small. (b) **Target encoding** of the reticle field (wafer + a 2 x 2 block of dies, about 4 dies per key; replace the key by its FT fail rate) computed on all dies: the test die's own label is a quarter of its own feature.
"""),
code(r"""
Zall = (X - X.mean(0)) / X.std(0)                       # scaler fitted on all dies (leaky)
auc_scale_leak = cross_val_score(LogisticRegression(max_iter=2000), Zall, y, groups=lots, cv=GroupKFold(6), scoring="roc_auc").mean()
print(f"(a) scaler on all data {auc_scale_leak:.4f} vs scaler in the pipeline {auc_ok:.4f} (difference {auc_scale_leak - auc_ok:+.4f})")
wafer = (df["wafer"] + "_" + (df["x"] // 2).astype(str) + "_" + (df["y"] // 2).astype(str)).to_numpy()   # reticle-field key
def target_encode(keys_tr, y_tr, keys_te, prior):
    s = pd.Series(y_tr).groupby(keys_tr).mean()
    return pd.Series(keys_te).map(s).fillna(prior).to_numpy()
te_all = target_encode(wafer, y, wafer, y.mean())          # leaky: uses every label, including the test dies
leaky, honest = [], []
for tr, te in GroupKFold(6).split(X, y, lots):
    mu, sd = X[tr].mean(0), X[tr].std(0)
    A = lambda idx, enc: np.c_[(X[idx] - mu) / sd, enc]
    m = LogisticRegression(max_iter=2000).fit(A(tr, te_all[tr]), y[tr])
    leaky.append(roc_auc_score(y[te], m.predict_proba(A(te, te_all[te]))[:, 1]))
    enc_tr = target_encode(wafer[tr], y[tr], wafer[tr], y[tr].mean())
    enc_te = target_encode(wafer[tr], y[tr], wafer[te], y[tr].mean())   # test wafers unseen -> prior
    m = LogisticRegression(max_iter=2000).fit(A(tr, enc_tr), y[tr])
    honest.append(roc_auc_score(y[te], m.predict_proba(A(te, enc_te))[:, 1]))
print(f"(b) reticle-field target encoding on all data {np.mean(leaky):.3f} vs fitted inside the fold {np.mean(honest):.3f}")
check("scaling on all data leaks only a little (|diff| < 0.01)", bool(abs(auc_scale_leak - auc_ok) < 0.01), True)
check("target encoding on all data leaks a lot", bool(np.mean(leaky) > np.mean(honest) + 0.03), True)
"""),
md(r"""
Even the honest in-fold version above still has a subtle leak *inside the training fold*: each training die's own label is part of its key's encoding, so the model over-trusts the encoding. The fix is out-of-fold encoding within the training part (m40 Part 5). The rule: anything computed from data is part of the model and must be fitted on training rows only.
### 7.3 Duplicate dies and retests across folds
`ws_ft_lots(retest_frac=0.3)`: 30 % of the dies appear twice (a retest: same die, same FT truth, readings re-measured with 10 % of the noise). A random forest with leaves of 1 die memorises the training dies; in a random split the retest copy of a test die is often in training.
"""),
code(r"""
dr = ws_ft_lots(lot_sd=1.5, retest_frac=0.3, seed=0)
Xr, yr, die = dr[FEATS].to_numpy(), dr["ft_fail"].to_numpy(), dr["die_id"].to_numpy()
rf = lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=1, n_jobs=4, random_state=0)
auc_r_rand = cv_auc(rf, Xr, yr, StratifiedKFold(5, shuffle=True, random_state=0).split(Xr, yr)).mean()
auc_r_die = cv_auc(rf, Xr, yr, GroupKFold(5).split(Xr, yr, die)).mean()
auc_r_lot = cv_auc(rf, Xr, yr, GroupKFold(6).split(Xr, yr, dr["lot"].to_numpy())).mean()
print(f"{int(dr['retest'].sum())} retest rows. Random forest AUC: random folds {auc_r_rand:.3f}, grouped by die {auc_r_die:.3f}, grouped by lot {auc_r_lot:.3f}")
check("retests across folds inflate the random-split AUC", bool(auc_r_rand > auc_r_die + 0.02), True)
"""),
md(r"""
**Check you can run:** count duplicated `die_id` (or wafer + x + y) before splitting; group by it. Grouping by lot removes the duplicates *and* the lot leak, which is why lot grouping is the safe default.
### 7.4 Feature selection outside the cross-validation (ESL 7.10.2)
200 dies, 2000 pure-noise columns, random labels. Selecting the 20 columns most correlated with the label on **all** dies and then cross-validating gives an excellent AUC for a model that knows nothing.
"""),
code(r"""
Xs, ys2 = noise_table(n=200, p=2000, seed=1)
r_all = np.abs(((Xs - Xs.mean(0)) * (ys2 - ys2.mean())[:, None]).mean(0) / (Xs.std(0) * ys2.std()))
top_all = np.sort(np.argsort(r_all)[::-1][:20])
skb = np.sort(SelectKBest(f_classif, k=20).fit(Xs, ys2).get_support(indices=True))
check("top-20 by |correlation| = SelectKBest(f_classif) (F is monotone in r^2 for two classes)", np.array_equal(top_all, skb), True)
cvs = StratifiedKFold(5, shuffle=True, random_state=0)
auc_outside = cross_val_score(LogisticRegression(max_iter=1000), Xs[:, top_all], ys2, cv=cvs, scoring="roc_auc").mean()
auc_inside = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)),
                             Xs, ys2, cv=cvs, scoring="roc_auc").mean()
print(f"selection outside CV: AUC {auc_outside:.3f};  selection inside the pipeline: AUC {auc_inside:.3f}  (truth 0.5)")
check("selection outside CV is wildly optimistic", bool(auc_outside > 0.8), True)
check("selection inside CV is near 0.5", bool(abs(auc_inside - 0.5) < 0.12), True)
"""),
md(r"""
The same trap in test work: picking the "top 10 WS tests correlated with FT fails" on the whole dataset (or from a feature-importance run on all lots, as in a quick RF screen) and then reporting CV on those tests. Any selection that looked at the labels must be repeated inside each training fold.
### 7.5 The same lot in train and test
Part 4.2 measured it: random folds put every lot in both training and test and are optimistic by a few hundredths of AUC for gradient boosting, more for models that memorise (7.3). The number that matters is always the grouped one. The table collects every leak of this part.
"""),
code(r"""
leak_tab = pd.DataFrame([
    ("target leakage (ft_idd_ma)", auc_leak, auc_ok),
    ("scaler fitted on all data", auc_scale_leak, auc_ok),
    ("reticle target encoding on all data", np.mean(leaky), np.mean(honest)),
    ("retests across folds (RF)", auc_r_rand, auc_r_die),
    ("feature selection outside CV (noise)", auc_outside, auc_inside),
    ("same lot in train and test (XGBoost)", auc_rand.mean(), auc_grp.mean()),
], columns=["leak", "leaky AUC", "honest AUC"]).set_index("leak")
leak_tab["inflation"] = leak_tab["leaky AUC"] - leak_tab["honest AUC"]
display(leak_tab.round(3))
check("every leak inflates (or at best does not change) the score", bool((leak_tab["inflation"] > -0.005).all()), True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: an honest leave-one-lot-out screening estimate
**Protocol.** For each of the 12 lots in turn: train on the other 11 lots; choose the threshold on the **training lots only**, from their out-of-fold predictions (an inner GroupKFold(3)), minimising $20\,n_{\text{esc}} + n_{\text{ovk}}$; then apply model and threshold once to the held-out lot. Compare with the leaky habit of choosing each lot's threshold on that lot itself.
"""),
code(r"""
grid_t = np.linspace(0.005, 0.5, 100)
def cost_at(p, y_, t):
    return 20 * int(np.sum((p < t) & (y_ == 1))) + int(np.sum((p >= t) & (y_ == 0)))
rows, t0 = [], time.time()
for tr, te in LeaveOneGroupOut().split(X, y, lots):
    oof = np.zeros(len(tr))
    for itr, ite in GroupKFold(3).split(X[tr], y[tr], lots[tr]):
        oof[ite] = make_xgb().fit(X[tr][itr], y[tr][itr]).predict_proba(X[tr][ite])[:, 1]
    t_star = grid_t[int(np.argmin([cost_at(oof, y[tr], t) for t in grid_t]))]
    p = make_xgb().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    t_cheat = grid_t[int(np.argmin([cost_at(p, y[te], t) for t in grid_t]))]
    rej = p >= t_star
    rows.append({"lot": lots[te][0], "dies": len(te), "FT fails": int(y[te].sum()), "threshold": t_star,
                 "capture": rej[y[te] == 1].mean() if y[te].sum() else np.nan,
                 "overkill": int((rej & (y[te] == 0)).sum()), "escapes": int((~rej & (y[te] == 1)).sum()),
                 "cost": cost_at(p, y[te], t_star), "cost, threshold tuned on this lot (leaky)": cost_at(p, y[te], t_cheat),
                 "cost, reject nothing": 20 * int(y[te].sum())})
lolo = pd.DataFrame(rows).set_index("lot")
display(lolo.round(3))
print(f"{time.time() - t0:.0f} s on {DEVICE}. Total cost honest {lolo['cost'].sum()}, leaky {lolo['cost, threshold tuned on this lot (leaky)'].sum()}, "
      f"reject nothing {lolo['cost, reject nothing'].sum()}")
print(f"cost per lot: mean {lolo['cost'].mean():.1f}, sd {lolo['cost'].std():.1f} (lot-to-lot spread)")
check("the honest cost is never below the leaky per-lot optimum", bool((lolo["cost"] >= lolo["cost, threshold tuned on this lot (leaky)"]).all()), True)
check("the screen still beats rejecting nothing", bool(lolo["cost"].sum() < lolo["cost, reject nothing"].sum()), True)
"""),
md(r"""
**Reading the result.** The honest per-lot costs vary a lot from lot to lot, because lots differ in their hidden fail effect: report the spread, not only the total. The leaky column looks better on every lot, by construction. This leave-one-lot-out table is the number to put in a screen proposal.
### The leakage checklist for test-data projects
| # | Question | If yes |
|---|---|---|
| 1 | Is every feature measured **before** the decision point (WS for a WS screen)? FT readings, bins, retest / rework flags, disposition dates? | drop it (7.1); run the single-column AUC scan |
| 2 | Can the same die appear twice (retest, re-probe, merged datalogs)? | de-duplicate or group by die (7.3) |
| 3 | Will the model be used on **new lots**? | GroupKFold / leave-one-lot-out by lot (4.2) |
| 4 | Does the process drift, or is the deployment in the future? | forward chaining on the lot sequence; keep the latest lots untouched (4.3) |
| 5 | Is any preprocessing (scaling, imputation, encoding, PCA, resampling) fitted outside the training fold? | put it in a `Pipeline` (7.2) |
| 6 | Were features selected (correlation, importance, univariate tests) on all the data? | repeat the selection inside each fold (7.4) |
| 7 | Were hyperparameters or the threshold tuned on the same folds that are reported? | nested CV, or tune on early lots and report once on late lots (4.4, Part 8) |
| 8 | Are there columns that identify the lot (chuck temperature, tester, date, lot-level offsets)? | expect lot memorisation; validate by lot, consider dropping them |
| 9 | Does every test fold contain fails? | `StratifiedGroupKFold`, or pool out-of-fold predictions before scoring |
| 10 | Is the reported score a single number from one split? | report mean and spread over lots, compare models on the same folds |
### Summary
- $\operatorname{Err} = \sigma^2 + \text{bias}^2 + \text{variance}$; validation chooses the flexibility, so it must estimate the error of **deployment**.
- k-fold CV is slightly pessimistic and noisy; its fold errors are correlated, so $\operatorname{Var} = \sigma_e^2/K + \frac{K-1}{K}\rho\sigma_e^2$ and the naive standard error is wrong.
- Split by the unit that will be new: lot (GroupKFold), time (forward chaining), die (retests). Random folds on test data are optimistic.
- Tuning on the reported folds is optimistic: nested CV.
- Leakage only ever makes the score look better: scan columns, pipeline every fitted step, select features inside the fold.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit, GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from dslearn.data_m41_m42 import ws_ft_lots, noise_table
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m41_validation_leakage")
warnings.filterwarnings("ignore", message=".*groups parameter is ignored.*")
df = ws_ft_lots(n_lots=10, wafers_per_lot=3, dies_per_wafer=120, lot_sd=1.5, seed=7)
FEATS = df.attrs["features"]
X, y, lots = df[FEATS].to_numpy(), df["ft_fail"].to_numpy(), df["lot"].to_numpy()
print(df.shape, "FT fail rate", round(y.mean(), 4), "lots", df["lot"].nunique())
"""
TASKS = [
    (r"""**Task 1 (k-fold from scratch).** Write `kfold_test_indices(n, k)` returning a list of `k` NumPy arrays with the test indices of each fold, without shuffling: consecutive blocks, the first `n % k` folds one row longer (exactly like `KFold(k)`).""",
     "def kfold_test_indices(n, k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def kfold_test_indices(n, k):\n    sizes = np.full(k, n // k)\n    sizes[: n % k] += 1\n    stops = np.cumsum(sizes)\n    return [np.arange(s - z, s) for s, z in zip(stops, sizes)]",
     r"""for _n, _k in [(10, 3), (103, 5), (7, 7)]:
    _sk = [te for _, te in KFold(_k).split(np.zeros(_n))]
    _me = kfold_test_indices(_n, _k)
    check(f"T1 KFold({_k}) on {_n} rows", len(_me) == _k and all(np.array_equal(a, b) for a, b in zip(_me, _sk)), True)"""),
    (r"""**Task 2 (group k-fold from scratch).** Write `group_kfold_fold_of(groups, k)` returning, for every row, the fold number of its group: sort groups by size, largest first (use `np.argsort(counts, kind="stable")[::-1]` on the counts of `np.unique(groups, return_inverse=True)`), and put each group into the fold with the smallest number of rows so far (`np.argmin`).""",
     "def group_kfold_fold_of(groups, k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def group_kfold_fold_of(groups, k):\n    uniq, gidx = np.unique(groups, return_inverse=True)\n    counts = np.bincount(gidx)\n    order = np.argsort(counts, kind='stable')[::-1]\n    load, fog = np.zeros(k), np.zeros(len(uniq), int)\n    for g in order:\n        f = int(np.argmin(load))\n        load[f] += counts[g]\n        fog[g] = f\n    return fog[gidx]",
     r"""_g = df["wafer"].to_numpy()
_f = group_kfold_fold_of(_g, 4)
_sk = sorted(tuple(np.sort(te)) for _, te in GroupKFold(4).split(X, y, _g))
_me = sorted(tuple(np.where(_f == j)[0]) for j in range(4))
check("T2 same test sets as GroupKFold(4) on wafers", _sk == _me, True)
check("T2 no wafer is split across folds", bool(pd.Series(_f).groupby(_g).nunique().max() == 1), True)"""),
    (r"""**Task 3 (forward chaining on lots).** Write `forward_chain_lots(lot_seq, n_test_lots)` returning a list of `(train_idx, test_idx)` row-index pairs: for each of the last `n_test_lots` lots `m`, train = rows with `lot_seq < m`, test = rows with `lot_seq == m`.""",
     "def forward_chain_lots(lot_seq, n_test_lots):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def forward_chain_lots(lot_seq, n_test_lots):\n    L = int(lot_seq.max()) + 1\n    return [(np.where(lot_seq < m)[0], np.where(lot_seq == m)[0]) for m in range(L - n_test_lots, L)]",
     r"""_seq = df["lot_seq"].to_numpy()
_fc = forward_chain_lots(_seq, 3)
_ts = list(TimeSeriesSplit(n_splits=3, test_size=1).split(np.arange(10)))
check("T3 3 splits", len(_fc), 3)
check("T3 lots match TimeSeriesSplit on the lot sequence",
      all(np.array_equal(np.unique(_seq[a]), c) and np.array_equal(np.unique(_seq[b]), d) for (a, b), (c, d) in zip(_fc, _ts)), True)"""),
    (r"""**Task 4 (bias and variance).** `P` holds the predictions of 300 fitted models (rows) at 50 points (columns) and `f` the true values. Write `bias_var(P, f)` returning `(bias2, var)`: the grid average of $(\bar f - f)^2$ and of the variance over models (`ddof=0`).""",
     "_rng = np.random.default_rng(1)\nf = np.sin(np.linspace(0, 3, 50))\nP = f + 0.2 + _rng.normal(0, 0.3, (300, 50))\ndef bias_var(P, f):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "_rng = np.random.default_rng(1)\nf = np.sin(np.linspace(0, 3, 50))\nP = f + 0.2 + _rng.normal(0, 0.3, (300, 50))\ndef bias_var(P, f):\n    fbar = P.mean(0)\n    return float(np.mean((fbar - f) ** 2)), float(np.mean(P.var(0)))",
     r"""_b, _v = bias_var(P, f)
check("T4 bias2 + var = mean squared distance to f (identity)", _b + _v, float(np.mean((P - f) ** 2)), tol=1e-10)
check("T4 bias2 close to 0.2^2", _b, 0.04, tol=0.01)
check("T4 var close to 0.3^2", _v, 0.09, tol=0.01)"""),
    (r"""**Task 5 (variance of the CV estimate).** Write `cv_variance(sigma2, rho, k)` $= \sigma^2/k + \frac{k-1}{k}\rho\sigma^2$ (equal folds, each fold error variance $\sigma^2$, pairwise correlation $\rho$).""",
     "def cv_variance(sigma2, rho, k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def cv_variance(sigma2, rho, k):\n    return sigma2 / k + (k - 1) / k * rho * sigma2",
     r"""check_function("T5 cv_variance", cv_variance, [((1.0, 0.0, 5), 0.2), ((1.0, 1.0, 5), 1.0), ((0.5, 0.2, 10), 0.05 + 0.9 * 0.1)])
_C = np.array([[1.0, 0.3, 0.3], [0.3, 1.0, 0.3], [0.3, 0.3, 1.0]])
check("T5 equals the mean of the covariance matrix", cv_variance(1.0, 0.3, 3), _C.mean(), tol=1e-12)"""),
    (r"""**Task 6 (the optimistic gap).** With `model = lambda: xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, tree_method="hist", n_jobs=4, random_state=0)` store `auc_random` = mean fold AUC with `StratifiedKFold(5, shuffle=True, random_state=0)`, and `auc_group` = mean fold AUC with `GroupKFold(5)` by `lots`. Use your own loop or `cross_val_score(..., scoring="roc_auc")`.""",
     "model = lambda: xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, tree_method='hist', n_jobs=4, random_state=0)\nauc_random = None  # YOUR CODE HERE\nauc_group = None",
     "model = lambda: xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, tree_method='hist', n_jobs=4, random_state=0)\nauc_random = cross_val_score(model(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring='roc_auc').mean()\nauc_group = cross_val_score(model(), X, y, groups=lots, cv=GroupKFold(5), scoring='roc_auc').mean()",
     r"""_m = lambda: xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, tree_method="hist", n_jobs=4, random_state=0)
_r = np.mean([roc_auc_score(y[te], _m().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)])
_gk = np.mean([roc_auc_score(y[te], _m().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) for tr, te in GroupKFold(5).split(X, y, lots)])
check("T6 auc_random", auc_random, _r, tol=1e-6)
check("T6 auc_group", auc_group, _gk, tol=1e-6)
check("T6 random folds are more optimistic", bool(auc_random > auc_group), True)"""),
    (r"""**Task 7 (target-leakage scan).** Write `leak_scan(frame, cols, target, limit)` returning the list of columns (in the order of `cols`) whose single-column AUC, $\max(\text{AUC}, 1-\text{AUC})$, is above `limit`. Then store `suspects = leak_scan(df, FEATS + ["ft_idd_ma"], "ft_fail", 0.95)`.""",
     "def leak_scan(frame, cols, target, limit):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nsuspects = None",
     "def leak_scan(frame, cols, target, limit):\n    out = []\n    for c in cols:\n        a = roc_auc_score(frame[target], frame[c])\n        if max(a, 1 - a) > limit:\n            out.append(c)\n    return out\n\n\nsuspects = leak_scan(df, FEATS + ['ft_idd_ma'], 'ft_fail', 0.95)",
     r"""check("T7 suspects", suspects, ["ft_idd_ma"])
_t = pd.DataFrame({"a": [0, 1, 2, 3], "b": [3, 2, 1, 0], "c": [1, 0, 1, 0], "t": [0, 0, 1, 1]})
check("T7 a perfect negative column is also flagged", leak_scan(_t, ["a", "b", "c"], "t", 0.95), ["a", "b"])"""),
    (r"""**Task 8 (target encoding fitted on training rows only).** Write `target_encode(keys_tr, y_tr, keys_te, prior)`: the mean of `y_tr` per key, looked up for `keys_te`; keys not seen in training get `prior`. Return a NumPy float array.""",
     "def target_encode(keys_tr, y_tr, keys_te, prior):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def target_encode(keys_tr, y_tr, keys_te, prior):\n    s = pd.Series(y_tr).groupby(np.asarray(keys_tr)).mean()\n    return pd.Series(keys_te).map(s).fillna(prior).to_numpy(float)",
     r"""check_function("T8 target_encode", target_encode, [
    ((np.array(["w1", "w1", "w2"]), np.array([1, 0, 0]), np.array(["w1", "w2", "w9"]), 0.03), np.array([0.5, 0.0, 0.03])),
    ((np.array([1, 1, 1]), np.array([1, 1, 0]), np.array([2]), 0.1), np.array([0.1]))])"""),
    (r"""**Task 9 (feature selection inside vs outside CV).** On `Xs, ys = noise_table(n=150, p=1000, seed=3)` (pure noise) and `cvs = StratifiedKFold(5, shuffle=True, random_state=0)`: store `auc_outside` = CV AUC of `LogisticRegression(max_iter=1000)` on the 20 columns chosen by `SelectKBest(f_classif, k=20)` fitted on **all** rows, and `auc_inside` = CV AUC of `make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))` on all 1000 columns.""",
     "Xs, ys = noise_table(n=150, p=1000, seed=3)\ncvs = StratifiedKFold(5, shuffle=True, random_state=0)\nauc_outside = None  # YOUR CODE HERE\nauc_inside = None",
     "Xs, ys = noise_table(n=150, p=1000, seed=3)\ncvs = StratifiedKFold(5, shuffle=True, random_state=0)\n_cols = SelectKBest(f_classif, k=20).fit(Xs, ys).get_support(indices=True)\nauc_outside = cross_val_score(LogisticRegression(max_iter=1000), Xs[:, _cols], ys, cv=cvs, scoring='roc_auc').mean()\nauc_inside = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), Xs, ys, cv=cvs, scoring='roc_auc').mean()",
     r"""_c = SelectKBest(f_classif, k=20).fit(Xs, ys).get_support(indices=True)
_cv = StratifiedKFold(5, shuffle=True, random_state=0)
check("T9 auc_outside", auc_outside, cross_val_score(LogisticRegression(max_iter=1000), Xs[:, _c], ys, cv=_cv, scoring="roc_auc").mean(), tol=1e-8)
check("T9 auc_inside", auc_inside, cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), Xs, ys, cv=_cv, scoring="roc_auc").mean(), tol=1e-8)
check("T9 outside is far more optimistic", bool(auc_outside > auc_inside + 0.2), True)"""),
    (r"""**Task 10 (inner loop of nested CV = GridSearchCV).** For `ks = [5, 25, 101]` and `make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))`, compute `inner` = array of mean fold AUCs over `GroupKFold(4)` by `lots` for each `k` (your own loop), and `k_best` = the `k` with the highest score.""",
     "ks = [5, 25, 101]\ninner = None  # YOUR CODE HERE\nk_best = None",
     "ks = [5, 25, 101]\n_sp = list(GroupKFold(4).split(X, y, lots))\ninner = np.array([np.mean([roc_auc_score(y[te], make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) for tr, te in _sp]) for k in ks])\nk_best = ks[int(np.argmax(inner))]",
     r"""_gs = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": ks},
                   cv=GroupKFold(4), scoring="roc_auc").fit(X, y, groups=lots)
check_array("T10 inner = GridSearchCV mean_test_score", inner, _gs.cv_results_["mean_test_score"], tol=1e-10)
check("T10 k_best", k_best, _gs.best_params_["kneighborsclassifier__n_neighbors"])"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `random_ok_for_new_lots`: is a random KFold over dies an honest estimate for a screen used on new lots?
- `naive_se_ok`: is $s_e/\sqrt K$ an unbiased standard error of the k-fold estimate?
- `best_score_is_unbiased`: is `GridSearchCV.best_score_` an unbiased estimate of the tuned model's performance?
- `ft_columns_ok_for_ws_screen`: may FT-measured columns be used as features in a wafer-sort screen?
- `scaler_in_pipeline`: should the scaler be fitted inside each training fold?""",
     "random_ok_for_new_lots = None  # YOUR CODE HERE\nnaive_se_ok = None\nbest_score_is_unbiased = None\nft_columns_ok_for_ws_screen = None\nscaler_in_pipeline = None",
     "random_ok_for_new_lots = False\nnaive_se_ok = False\nbest_score_is_unbiased = False\nft_columns_ok_for_ws_screen = False\nscaler_in_pipeline = True",
     r"""check("T11 random_ok_for_new_lots", random_ok_for_new_lots, False)
check("T11 naive_se_ok", naive_se_ok, False)
check("T11 best_score_is_unbiased", best_score_is_unbiased, False)
check("T11 ft_columns_ok_for_ws_screen", ft_columns_ok_for_ws_screen, False)
check("T11 scaler_in_pipeline", scaler_in_pipeline, True)"""),
]
def build(kind: str):
    head = (f"# m41 Validation & leakage: {kind}\n\n"
            "Data: `ws_ft_lots(n_lots=10, wafers_per_lot=3, dies_per_wafer=120, lot_sd=1.5, seed=7)`: 3600 dies of "
            "10 lots in time order, about 3 % FT fails, a hidden lot effect and an FT-derived column `ft_idd_ma`. "
            "Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
            "Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("summary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
if __name__ == "__main__":
    main()
