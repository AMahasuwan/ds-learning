"""Generate the m42 class imbalance notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m42.py
Idempotent: overwrites the three notebooks in modules/b6_trustworthy/m42_imbalance/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m22.py / make_m40.py.
Data: dslearn/data_m41_m42.ws_ft_lots with about 1 % FT fails (20000 dies, 10 lots in time order).
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b6_trustworthy" / "m42_imbalance"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, roc_curve, average_precision_score, precision_recall_curve,
                             brier_score_loss, accuracy_score, balanced_accuracy_score)
from sklearn.calibration import calibration_curve
from dslearn.data_m41_m42 import ws_ft_lots
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m42_imbalance")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
df = ws_ft_lots(n_lots=10, wafers_per_lot=5, dies_per_wafer=400, fail_rate=0.01, lot_sd=0.5, seed=3)
F = ["vref_ws_mv", "log_ileak_ws", "idd_ws_ma", "vos_ws_uv"]
seq, y = df["lot_seq"].to_numpy(), df["ft_fail"].to_numpy()
tr, va, te = seq < 6, (seq >= 6) & (seq < 8), seq >= 8            # lots 1-6 train, 7-8 validation, 9-10 test
Xraw = df[F].to_numpy()
X = np.c_[Xraw, (Xraw[:, 0] - np.median(Xraw[tr, 0])) ** 2]       # vref window as a squared deviation
mu, sd = X[tr].mean(0), X[tr].std(0)
Z = (X - mu) / sd                                                 # training statistics only (m41)
print(f"{len(df)} dies, FT fail rate {y.mean():.2%}; fails: train {y[tr].sum()}, validation {y[va].sum()}, test {y[te].sum()}")
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m42 Class imbalance: lesson
**Question this module answers:** *"Only 1 % of my dies fail at FT. My model is 99 % accurate. Is it any good, which threshold should I use, and should I re-balance the classes before training?"*
Rare fails are the normal case in test data (0.5-3 % FT fails, a few hundred DPPM at the customer). Imbalance breaks three things: **metrics** (accuracy rewards rejecting nothing), **decisions** (the 0.5 threshold is wrong for asymmetric costs) and, if you re-balance, **probabilities** (they shift away from the true fail rate). This module derives each effect and its fix, and ends with a DPPM-driven screen.
| Part | Content |
|---|---|
| 1 | How it thinks: base rates, why 99 % accuracy can mean nothing |
| 2 | The math: confusion metrics; ROC and AUC as a ranking probability; precision-recall and average precision derived, the PR baseline = prevalence; the Bayes decision rule $t^* = C_{fp}/(C_{fp}+C_{fn})$; class weights; the probability shift of resampling and its prior correction; SMOTE; calibration |
| 3 | Build it from scratch (NumPy): ROC/AUC (= Mann-Whitney), AP, weighted logistic regression (Newton), random over/under-sampling, SMOTE, reliability curve; each matched to sklearn |
| 4 | Statistics: the PR baseline by simulation, ROC invariance vs PR dependence on prevalence, the intercept shift after undersampling, the noise of metrics with few fails |
| 5 | Data: what to do with rare fails, and what not to do |
| 6 | Library version: `class_weight`, `scale_pos_weight`, resampling, every parameter explained; all strategies compared on the same lots |
| 7 | Failure modes, each with a check: accuracy, threshold 0.5 after reweighting, resampling before the split, uncalibrated probabilities |
| 8 | Apply to test data: cost threshold, calibration after reweighting, a DPPM target, overkill vs escapes curves; graded assignment |
**Prerequisites:** m09 (logistic regression, overkill / escapes), m17 (cost $20\,n_{\text{esc}} + n_{\text{ovk}}$), m41 (lot-wise validation).
**Data.** `ws_ft_lots(n_lots=10, wafers_per_lot=5, dies_per_wafer=400, fail_rate=0.01, lot_sd=0.5, seed=3)`: 20000 dies, about 1 % FT fails. Lots 1-6 train, lots 7-8 validation (threshold, calibration), lots 9-10 test (reported once), as m41 recommends.
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck) › Chapter 5. Classification › Evaluating Classification Models / Precision, Recall, and Specificity › p.241 (precision, recall = sensitivity, specificity).
- Practical Statistics for Data Scientists › Chapter 5. Classification › Evaluating Classification Models / ROC Curve › p.243 (ROC curve; precision-recall curves are especially useful for highly unbalanced outcomes).
- Practical Statistics for Data Scientists › Chapter 5. Classification › Strategies for Imbalanced Data › p.248 (undersample, oversample, up/down weight, data generation).
- Practical Statistics for Data Scientists › Chapter 5. Classification › Strategies for Imbalanced Data / Exploring the Predictions › p.252 (balance by under/oversampling, bootstrap or SMOTE; build the value ratio of the classes into the assessment metric).
- Not in the course library, cited from the original papers: Chawla et al., *SMOTE* (JAIR 2002); Elkan, *The foundations of cost-sensitive learning* (IJCAI 2001); Saerens, Latinne & Decaestecker, *Adjusting the outputs of a classifier to new a priori probabilities* (Neural Computation 2002); King & Zeng, *Logistic regression in rare events data* (Political Analysis 2001); Saito & Rehmsmeier, *The precision-recall plot is more informative than the ROC plot on imbalanced datasets* (PLoS ONE 2015); Platt (1999) sigmoid calibration.
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks: the base rate decides what a number means
The **base rate** (prevalence) $\pi = P(\text{fail})$ is 1 % here. A model that calls every die "pass" is right 99 % of the time and catches nothing. A logistic model with the default threshold 0.5 is barely different: almost no die reaches a 50 % fail probability when fails are this rare.
"""),
code(r"""
lr = LogisticRegression(max_iter=5000).fit(Z[tr], y[tr])
p_te = lr.predict_proba(Z[te])[:, 1]
yt = y[te]
acc_none = accuracy_score(yt, np.zeros_like(yt))
acc_05 = accuracy_score(yt, p_te >= 0.5)
cap_05 = (p_te[yt == 1] >= 0.5).mean()
print(f"test lots: {len(yt)} dies, {yt.sum()} fails (prevalence {yt.mean():.2%})")
print(f"reject nothing: accuracy {acc_none:.4f}, capture 0")
print(f"logistic, threshold 0.5: accuracy {acc_05:.4f}, capture {cap_05:.2f}, balanced accuracy {balanced_accuracy_score(yt, p_te >= 0.5):.3f}")
print(f"same model ranked: AUC {roc_auc_score(yt, p_te):.3f}, average precision {average_precision_score(yt, p_te):.3f} (baseline {yt.mean():.3f})")
check("rejecting nothing is about 99 % accurate", bool(acc_none > 0.98), True)
check("threshold 0.5 catches less than half of the fails", bool(cap_05 < 0.5), True)
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
**Reading the result.** The model ranks well (high AUC) but the default threshold wastes it. Imbalance is mainly a problem of **evaluation and decision**, not of the model: Parts 2.4-2.6 show that the ranking is barely changed by re-balancing, while the probabilities and the right threshold are.
## Part 2. The math, step by step
### 2.1 The confusion matrix at a threshold
Reject a die when its score $s \ge t$. With $P$ fails and $N$ good dies: $TP$ fails rejected (capture), $FN$ fails shipped (**escapes**), $FP$ good dies rejected (**overkill**), $TN$ good dies shipped.
$$\text{recall (TPR, capture)} = \frac{TP}{P},\quad \text{FPR} = \frac{FP}{N},\quad \text{precision} = \frac{TP}{TP + FP},\quad \text{accuracy} = \frac{TP + TN}{P + N}.$$
Accuracy $= \pi\,\text{TPR} + (1-\pi)(1 - \text{FPR})$: with $\pi = 0.01$ it is 99 % the specificity. Precision depends on $\pi$ through Bayes' rule:
$$\text{precision} = \frac{\pi\,\text{TPR}}{\pi\,\text{TPR} + (1-\pi)\,\text{FPR}}.$$
### 2.2 ROC and AUC
The ROC curve is TPR against FPR as $t$ moves; both are rates **within** one class, so the curve does not depend on $\pi$. The area under it equals a ranking probability: with $s^+$ the score of a random fail and $s^-$ of a random good die,
$$\text{AUC} = \int_0^1 \text{TPR}\, d\,\text{FPR} = P(s^+ > s^-) + \tfrac12 P(s^+ = s^-) = \frac{1}{PN}\sum_{i: y_i = 1}\sum_{j: y_j = 0}\Big(\mathbb 1[s_i > s_j] + \tfrac12\mathbb 1[s_i = s_j]\Big),$$
the Mann-Whitney statistic $U/(PN)$. Because $N \gg P$, a big change in the number of overkill dies is a tiny change in FPR: on rare-fail data the ROC curve can look excellent while the screen rejects many good dies per fail found.
### 2.3 Precision-recall and average precision; the baseline is the prevalence
The PR curve plots precision against recall. Sort the dies by decreasing score; at the $k$-th distinct threshold let $R_k$, $P_k$ be recall and precision ($R_0 = 0$). **Average precision** is the step-wise area
$$\text{AP} = \sum_k (R_k - R_{k-1})\,P_k,$$
i.e. the precision averaged over the recall gained at each fail found (for distinct scores: the mean over fails of the precision at that fail's rank). **Baseline:** for a score unrelated to the class, every threshold rejects a random subset, so the expected precision at every recall is $\pi$ and $E[\text{AP}] \approx \pi$. The ROC baseline is 0.5 whatever $\pi$; the PR baseline is $\pi$ (0.01 here). Always quote AP together with $\pi$: AP 0.28 at $\pi = 0.013$ is 20 times the baseline.
### 2.4 The Bayes decision rule: threshold from costs
Let $p = P(\text{fail} \mid x)$ be **calibrated**. Rejecting costs $C_{fp}$ if the die is good (overkill); shipping costs $C_{fn}$ if it fails (escape). Expected costs: reject $(1-p)C_{fp}$, ship $p\,C_{fn}$. Reject when $p\,C_{fn} \ge (1-p)C_{fp}$:
$$p \ \ge\ t^* = \frac{C_{fp}}{C_{fp} + C_{fn}}.$$
With the course cost $C_{fn} = 20$, $C_{fp} = 1$: $t^* = 1/21 \approx 0.048$, far below 0.5. No search over thresholds is needed **if** the probabilities are calibrated; with miscalibrated (e.g. re-balanced) probabilities $t^*$ is wrong.
### 2.5 Class weights
Weighted log-loss with weight $w_1$ on fails and $w_0$ on good dies:
$$\mathcal L(\beta) = -\sum_i w_{y_i}\big[y_i\log p_i + (1-y_i)\log(1-p_i)\big] + \tfrac{1}{2C}\|\beta_{-0}\|^2,\qquad p_i = \sigma(\beta_0 + x_i^\top\beta).$$
`class_weight="balanced"` sets $w_c = n/(2 n_c)$, i.e. it makes the two classes count equally. Gradient $\nabla = A^\top W(p - y) + R\beta$ and Hessian $A^\top W D A + R$ with $D = \operatorname{diag}(p_i(1-p_i))$: one Newton step $\beta \leftarrow \beta - H^{-1}\nabla$ (IRLS, m09) with weights.
### 2.6 Resampling shifts the probabilities, and the prior correction
Keep all fails and a random fraction $\beta$ of the good dies (undersampling). Within any region of $x$, fails are kept with probability 1 and good dies with probability $\beta$, so by Bayes' rule the probability learned on the resampled data is
$$p_s = \frac{p}{p + \beta(1-p)}\quad\Longleftrightarrow\quad \operatorname{logit} p_s = \operatorname{logit} p - \log\beta .$$
Only the intercept moves (by $-\log\beta = \log(1/\beta)$): the **ranking is unchanged**, the **probabilities are inflated**. Invert it to correct:
$$p = \frac{\beta\,p_s}{\beta\,p_s + 1 - p_s}.$$
Oversampling fails by a factor $r$ or a class weight $w_1/w_0 = r$ gives the same shift with $\beta = 1/r$. In general, for a model trained at class prior $\pi_s$ and used where the prior is $\pi$ (Saerens et al. 2002):
$$p = \frac{\frac{\pi}{\pi_s}\,p_s}{\frac{\pi}{\pi_s}\,p_s + \frac{1-\pi}{1-\pi_s}\,(1-p_s)}.$$
Equivalently, keep $p_s$ and move the threshold: reject when $p_s \ge \frac{t^*}{t^* + \beta(1-t^*)}$.
### 2.7 SMOTE (synthetic minority oversampling)
For each new point: pick a random fail $x_i$, pick one of its $k$ nearest **fail** neighbours $x_{nn}$, and create $x_{\text{new}} = x_i + u\,(x_{nn} - x_i)$, $u \sim U(0, 1)$: a random point on the segment between two fails. It fills the space between fails instead of duplicating them. It assumes the region between two fails is also fail territory, which is false for disjoint failure modes, and in high dimension the neighbours are far away.
### 2.8 Calibration
A model is calibrated when $P(y = 1 \mid \hat p = q) = q$. Checks: the **reliability curve** (mean predicted vs observed fail rate in bins; with rare fails use quantile bins), the **Brier score** $\frac1n\sum(\hat p_i - y_i)^2$ and the expected calibration error $\text{ECE} = \sum_b \frac{n_b}{n}|\bar y_b - \bar p_b|$. Fixes after re-balancing: the prior correction of 2.6 (exact for logistic regression up to the regularisation), or Platt scaling (a logistic regression of $y$ on $\operatorname{logit}\hat p$) fitted on a **validation lot**.
### 2.9 DPPM
Defective parts per million among the shipped dies: $\text{DPPM}(t) = 10^6\,\frac{FN(t)}{FN(t) + TN(t)}$. Unscreened, DPPM $= 10^6\pi$ (about 10 000 here). A DPPM target fixes the maximum escape rate; the screen should then reach it with the **least overkill**.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
### 3.1 ROC, AUC (two ways) and average precision
"""),
code(r"""
def roc_points(y_, s):
    order = np.argsort(-s, kind="stable")
    ys, ss = y_[order], s[order]
    last = np.r_[np.diff(ss) != 0, True]                 # last row of each distinct score
    tp, fp = np.cumsum(ys)[last], np.cumsum(1 - ys)[last]
    return np.r_[0, fp / fp[-1]], np.r_[0, tp / tp[-1]], tp, fp
def auc_trapezoid(y_, s):
    fpr, tpr, _, _ = roc_points(y_, s)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
def auc_mann_whitney(y_, s):
    from scipy.stats import rankdata
    r = rankdata(s)                                      # average ranks for ties
    n1, n0 = y_.sum(), (1 - y_).sum()
    return float((r[y_ == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def average_precision(y_, s):
    _, _, tp, fp = roc_points(y_, s)
    rec, prec = tp / tp[-1], tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))
s_r = np.round(p_te, 3)                                  # rounded scores, so there are ties
check("AUC trapezoid = roc_auc_score (with ties)", auc_trapezoid(yt, s_r), roc_auc_score(yt, s_r), tol=1e-12)
check("AUC = Mann-Whitney U / (P N)", auc_mann_whitney(yt, s_r), roc_auc_score(yt, s_r), tol=1e-12)
check("AP from scratch = average_precision_score (with ties)", average_precision(yt, s_r), average_precision_score(yt, s_r), tol=1e-12)
fpr_sk, tpr_sk, _ = roc_curve(yt, s_r, drop_intermediate=False)
fpr_me, tpr_me, _, _ = roc_points(yt, s_r)
check_array("ROC points = sklearn roc_curve (all thresholds)", np.c_[fpr_me, tpr_me], np.c_[fpr_sk, tpr_sk], tol=1e-12)
print(f"AUC {auc_trapezoid(yt, s_r):.6f}, AP {average_precision(yt, s_r):.6f}")
"""),
md(r"""
### 3.2 Weighted logistic regression by Newton's method, matched to `LogisticRegression(class_weight=...)`
sklearn minimises $C\sum_i w_i\,\ell_i + \frac12\|\beta_{-0}\|^2$; dividing by $C$ gives the form of 2.5 with $R = I/C$ (intercept not penalised).
"""),
code(r"""
def logreg_newton(Z_, y_, w, C=1.0, iters=50):
    A = np.c_[np.ones(len(Z_)), Z_]
    b = np.zeros(A.shape[1])
    R = np.eye(A.shape[1]) / C
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ b))
        g = A.T @ (w * (p - y_)) + R @ b
        H = A.T @ (A * (w * p * (1 - p))[:, None]) + R
        b = b - np.linalg.solve(H, g)
    return b
ytr = y[tr]
for cw in [None, "balanced", {0: 1, 1: 20}]:
    sk = LogisticRegression(C=1.0, class_weight=cw, max_iter=10000, tol=1e-12).fit(Z[tr], ytr)
    if cw is None:
        w = np.ones(len(ytr))
    elif cw == "balanced":
        w = np.where(ytr == 1, len(ytr) / (2 * ytr.sum()), len(ytr) / (2 * (1 - ytr).sum()))
    else:
        w = np.where(ytr == 1, 20.0, 1.0)
    b = logreg_newton(Z[tr], ytr, w)
    check_array(f"Newton weighted logistic = sklearn, class_weight={cw}", b, np.r_[sk.intercept_, sk.coef_[0]], tol=1e-5)
    print(f"class_weight={cw}: intercept {b[0]:.4f}, max |diff| {np.abs(b - np.r_[sk.intercept_, sk.coef_[0]]).max():.1e}")
"""),
md(r"""
### 3.3 Random under- and oversampling, and SMOTE
"""),
code(r"""
def undersample(y_, beta, rng):
    pos, neg = np.where(y_ == 1)[0], np.where(y_ == 0)[0]
    return np.sort(np.r_[pos, rng.choice(neg, int(round(beta * len(neg))), replace=False)])
def oversample(y_, r, rng):
    pos = np.where(y_ == 1)[0]
    extra = rng.choice(pos, int(round((r - 1) * len(pos))), replace=True)
    return np.r_[np.arange(len(y_)), extra]
def smote(Xmin, n_new, k, rng):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xmin)
    neigh = nn.kneighbors(Xmin, return_distance=False)[:, 1:]       # drop the point itself
    i = rng.integers(0, len(Xmin), n_new)
    j = neigh[i, rng.integers(0, k, n_new)]
    u = rng.uniform(size=(n_new, 1))
    return Xmin[i] + u * (Xmin[j] - Xmin[i]), i, j, u[:, 0]
rng = np.random.default_rng(0)
iu = undersample(ytr, 0.1, rng)
io = oversample(ytr, 10, rng)
print(f"undersampled: {len(iu)} rows, fail share {ytr[iu].mean():.3f}; oversampled: {len(io)} rows, fail share {ytr[io].mean():.3f}")
Zmin = Z[tr][ytr == 1]
S, i_s, j_s, u_s = smote(Zmin, 500, 5, rng)
D = ((Zmin[:, None, :] - Zmin[None, :, :]) ** 2).sum(-1)              # brute-force distances
np.fill_diagonal(D, np.inf)
knn_brute = np.sort(np.argsort(D, axis=1)[:, :5], axis=1)
knn_sk = np.sort(NearestNeighbors(n_neighbors=6).fit(Zmin).kneighbors(Zmin, return_distance=False)[:, 1:], axis=1)
check_array("SMOTE neighbours (brute force) = sklearn NearestNeighbors", knn_brute, knn_sk, tol=0)
on_seg = np.allclose(S, Zmin[i_s] + u_s[:, None] * (Zmin[j_s] - Zmin[i_s])) and bool(np.all((u_s >= 0) & (u_s <= 1)))
check("every synthetic point lies on a segment between two neighbouring fails", on_seg, True)
check("the partner is one of the k nearest fails", bool(np.all([j in knn_sk[i] for i, j in zip(i_s, j_s)])), True)
fig, ax = new_figure("SMOTE in the (leakage, Idd) plane of the training fails", "log leakage (standardised)", "Idd (standardised)")
ax.scatter(Z[tr][ytr == 0][:3000, 1], Z[tr][ytr == 0][:3000, 2], s=3, alpha=0.15, color="grey", label="good dies (3000 shown)")
ax.scatter(S[:, 1], S[:, 2], s=8, alpha=0.5, label="SMOTE synthetic fails")
ax.scatter(Zmin[:, 1], Zmin[:, 2], s=18, edgecolors="k", label="real fails")
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
The package `imbalanced-learn` (`imblearn.over_sampling.SMOTE(k_neighbors=5)`) implements the same algorithm; it is not installed in this course environment, so the from-scratch version is checked against its definition instead (neighbours = sklearn `NearestNeighbors`, points on segments).
### 3.4 Reliability curve and Brier score
"""),
code(r"""
def reliability(y_, p, n_bins=10):
    bins = np.percentile(p, np.linspace(0, 100, n_bins + 1))           # quantile bins: same number of dies per bin
    b = np.searchsorted(bins[1:-1], p)
    tot = np.bincount(b, minlength=n_bins)
    nz = tot > 0
    return (np.bincount(b, weights=y_, minlength=n_bins)[nz] / tot[nz],
            np.bincount(b, weights=p, minlength=n_bins)[nz] / tot[nz], tot[nz])
def ece(y_, p, n_bins=10):
    o, m, n = reliability(y_, p, n_bins)
    return float(np.sum(n / n.sum() * np.abs(o - m)))
obs, pred, _ = reliability(yt, p_te)
pt_sk, pp_sk = calibration_curve(yt, p_te, n_bins=10, strategy="quantile")
check_array("reliability curve = sklearn calibration_curve(strategy='quantile')", np.c_[obs, pred], np.c_[pt_sk, pp_sk], tol=1e-12)
check("Brier score from scratch = brier_score_loss", float(np.mean((p_te - yt) ** 2)), brier_score_loss(yt, p_te), tol=1e-12)
print(f"plain logistic on the test lots: Brier {brier_score_loss(yt, p_te):.5f}, ECE {ece(yt, p_te):.4f}, "
      f"mean predicted {p_te.mean():.4f} vs observed {yt.mean():.4f}")
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 The PR baseline is the prevalence; the ROC baseline is 0.5
Random scores (no information) at several prevalences, 200 repeats of 5000 dies each.
"""),
code(r"""
rng = np.random.default_rng(1)
rows = []
for pi in [0.005, 0.01, 0.03, 0.1, 0.3]:
    aps, aucs = [], []
    for _ in range(200):
        yy = (rng.uniform(size=5000) < pi).astype(int)
        if yy.sum() == 0:
            continue
        ss = rng.uniform(size=5000)
        aps.append(average_precision_score(yy, ss))
        aucs.append(roc_auc_score(yy, ss))
    rows.append({"prevalence": pi, "mean AP of random scores": np.mean(aps), "mean AUC of random scores": np.mean(aucs)})
base = pd.DataFrame(rows).set_index("prevalence")
display(base.round(4))
check_array("random-score AP is close to the prevalence", base["mean AP of random scores"], base.index.to_numpy(), tol=0.006)
check_array("random-score AUC is close to 0.5", base["mean AUC of random scores"], np.full(len(base), 0.5), tol=0.02)
"""),
md(r"""
### 4.2 ROC does not see the prevalence, precision-recall does
Same model, same test fails; only the number of good dies changes (we subsample the test good dies). AUC stays, AP falls with the prevalence, as the precision formula of 2.1 predicts.
"""),
code(r"""
rng = np.random.default_rng(2)
pos_t, neg_t = np.where(yt == 1)[0], np.where(yt == 0)[0]
rows = []
for keep in [1.0, 0.3, 0.1, 0.03]:
    idx = np.r_[pos_t, rng.choice(neg_t, int(keep * len(neg_t)), replace=False)]
    rows.append({"good dies kept": keep, "prevalence": yt[idx].mean(), "AUC": roc_auc_score(yt[idx], p_te[idx]),
                 "AP": average_precision_score(yt[idx], p_te[idx])})
prev_tab = pd.DataFrame(rows).set_index("good dies kept")
display(prev_tab.round(3))
check("AUC moves little with the prevalence", bool(prev_tab["AUC"].max() - prev_tab["AUC"].min() < 0.03), True)
check("AP rises when good dies are removed", bool(prev_tab["AP"].is_monotonic_increasing), True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for keep, ls in [(1.0, "-"), (0.1, "--")]:
    idx = np.r_[pos_t, np.random.default_rng(3).choice(neg_t, int(keep * len(neg_t)), replace=False)]
    f_, t_, _ = roc_curve(yt[idx], p_te[idx])
    pr, rc, _ = precision_recall_curve(yt[idx], p_te[idx])
    axes[0].plot(f_, t_, ls=ls, label=f"prevalence {yt[idx].mean():.3f}")
    axes[1].plot(rc, pr, ls=ls, label=f"prevalence {yt[idx].mean():.3f}")
    axes[1].axhline(yt[idx].mean(), ls=":", color="grey")
axes[0].set(xlabel="FPR (overkill share)", ylabel="TPR (capture)", title="ROC: the same curve")
axes[1].set(xlabel="recall (capture)", ylabel="precision", title="PR: depends on prevalence (dotted = baseline)")
for a in axes:
    a.legend(fontsize=8)
plt.tight_layout()
plt.show()
"""),
md(r"""
### 4.3 The intercept shift after undersampling, and the prior correction
Undersample the good training dies with $\beta = 0.1$ and refit. Part 2.6 predicts: slopes about the same, intercept up by $\log(1/\beta) = 2.30$, and the corrected probabilities back to the true fail rate.
"""),
code(r"""
rng = np.random.default_rng(4)
beta = 0.1
shift, slopes = [], []
for rep in range(20):
    ii = undersample(ytr, beta, rng)
    m = LogisticRegression(max_iter=5000).fit(Z[tr][ii], ytr[ii])
    shift.append(m.intercept_[0] - lr.intercept_[0])
    slopes.append(m.coef_[0])
m_us = m
ps_te = m_us.predict_proba(Z[te])[:, 1]
pc_te = beta * ps_te / (beta * ps_te + 1 - ps_te)
print(f"intercept shift over 20 undersamples: {np.mean(shift):.3f} +- {np.std(shift, ddof=1):.3f}; theory log(1/beta) = {np.log(1 / beta):.3f}")
print("mean slope ratio undersampled / full:", (np.mean(slopes, 0) / lr.coef_[0]).round(2))
print(f"test lots: mean p observed {yt.mean():.4f}; undersampled model {ps_te.mean():.4f}; prior-corrected {pc_te.mean():.4f}; full model {p_te.mean():.4f}")
print(f"AUC undersampled {roc_auc_score(yt, ps_te):.4f} = corrected {roc_auc_score(yt, pc_te):.4f} (monotone map), full {roc_auc_score(yt, p_te):.4f}")
check("intercept shift is close to log(1/beta)", float(np.mean(shift)), float(np.log(1 / beta)), tol=0.15)
check("the correction is monotone: AUC unchanged", roc_auc_score(yt, pc_te), roc_auc_score(yt, ps_te), tol=1e-12)
check("corrected probabilities are near the full-data model's mean", float(pc_te.mean()), float(p_te.mean()), tol=0.01)
"""),
md(r"""
The slopes are also slightly larger in magnitude (the undersampled fit has fewer rows, so the same L2 penalty and sampling noise act differently); the correction is exact for the intercept only, which is why a validation-lot recalibration (Part 8) is the safer fix.
### 4.4 With few fails, every metric is noisy
The test lots hold only about 50 fails. Bootstrap the dies to see the spread of AUC, AP and the capture at $t^*$.
"""),
code(r"""
rng = np.random.default_rng(5)
bs = []
for _ in range(300):
    ii = rng.integers(0, len(yt), len(yt))
    if yt[ii].sum() < 2:
        continue
    bs.append((roc_auc_score(yt[ii], p_te[ii]), average_precision_score(yt[ii], p_te[ii]), (p_te[ii][yt[ii] == 1] >= 1 / 21).mean()))
bs = np.array(bs)
print(f"bootstrap sd with {yt.sum()} fails: AUC {bs[:, 0].std():.3f}, AP {bs[:, 1].std():.3f}, capture at t* {bs[:, 2].std():.3f}")
check("AP is much noisier than AUC on rare fails", bool(bs[:, 1].std() > 1.5 * bs[:, 0].std()), True)
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what to do with rare fails
| Topic | What to do | Why |
|---|---|---|
| Metric | report AP (with the prevalence) and AUC; at the operating point capture, overkill, escapes, DPPM | accuracy is 99 % the specificity (2.1) |
| Validation | stratify so every fold has fails (`StratifiedGroupKFold`, m41); pool out-of-fold predictions before computing AP | a fold with 3 fails gives a random AP |
| Number of fails | count fails, not dies: about 10 fails per model parameter for logistic regression; few fails = wide error bars (4.4) | the information is in the minority class |
| Re-balancing | usually not needed for ranking; if used (weights, under/oversampling, SMOTE), do it **inside the training fold only** and correct the probabilities | resampling before the split leaks (7.3); probabilities shift (2.6) |
| Threshold | from costs, $t^* = C_{fp}/(C_{fp}+C_{fn})$ on calibrated probabilities, or tuned on a validation lot | 0.5 is the threshold for equal costs only |
| Calibration | check the reliability curve with quantile bins on a validation lot; recalibrate (prior correction, Platt) there | DPPM and cost decisions need true probabilities |
| Fail modes | several distinct fail mechanisms: do not SMOTE across them (synthetic points between modes are nonsense) | SMOTE assumes the space between fails is fail territory |
| Labels | FT fail = any bin; screens often target one bin (e.g. leakage) | a mixed label dilutes a specific screen |
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: every imbalance tool, every parameter explained
| Tool / parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `LogisticRegression(class_weight=None / "balanced" / {0: 1, 1: w})` | multiply the loss of each class by a weight | `None` plus a cost threshold; `"balanced"` only for ranking | weights change the probabilities (2.6) |
| `XGBClassifier(scale_pos_weight=w)` | weight of the positive class in boosting | 1 (then threshold), or about $N/P$ if the trees ignore fails | same shift as a class weight |
| `RandomForestClassifier(class_weight="balanced_subsample")` | re-weight inside every bootstrap sample | for very rare fails | trees otherwise see few fails per leaf |
| random undersampling (keep $\beta$ of good dies) | throw away good dies | $\beta$ so that fails are 10-30 % | faster training; loses information; correct with $\beta$ |
| random oversampling (repeat fails $r$ times) | duplicate fails | rarely | same as weight $r$, but duplicates leak across folds (7.3) |
| `imblearn SMOTE(k_neighbors=5, sampling_strategy=...)` | synthetic fails between fail neighbours | k = 5; only inside the fold | not installed here; Part 3.3 implements it |
| `roc_auc_score`, `average_precision_score` | ranking metrics | report both + prevalence | AP sees the overkill per fail found |
| `precision_recall_curve`, `roc_curve` | curves over all thresholds | `drop_intermediate=False` to see every step | |
| `calibration_curve(y, p, n_bins=10, strategy="quantile")` | reliability curve | quantile bins with rare fails | uniform bins leave the high-p bins nearly empty |
| `brier_score_loss` | mean squared probability error | report it with the base rate | calibration plus sharpness |
### 6.1 All strategies on the same lots
Ranking (AUC, AP) on the test lots, calibration (mean predicted rate, Brier, ECE) and the test cost at the naive Bayes threshold $t^* = 1/21$ applied to each model's raw probabilities.
"""),
code(r"""
rng = np.random.default_rng(6)
def fit_lr(Zf, yf, cw=None):
    return LogisticRegression(max_iter=5000, class_weight=cw).fit(Zf, yf)
iu = undersample(ytr, 0.1, rng)
io = oversample(ytr, 10, rng)
Ssm, _, _, _ = smote(Z[tr][ytr == 1], 9 * int(ytr.sum()), 5, rng)
models = {"plain": fit_lr(Z[tr], ytr),
          "class_weight balanced": fit_lr(Z[tr], ytr, "balanced"),
          "undersample beta 0.1": fit_lr(Z[tr][iu], ytr[iu]),
          "random oversample x10": fit_lr(Z[tr][io], ytr[io]),
          "SMOTE x10": fit_lr(np.r_[Z[tr], Ssm], np.r_[ytr, np.ones(len(Ssm), int)])}
def cost(p, y_, t, c_fn=20):
    return c_fn * int(np.sum((p < t) & (y_ == 1))) + int(np.sum((p >= t) & (y_ == 0)))
rows = []
for name, m in models.items():
    p = m.predict_proba(Z[te])[:, 1]
    rows.append({"strategy": name, "AUC": roc_auc_score(yt, p), "AP": average_precision_score(yt, p),
                 "mean p (obs %.4f)" % yt.mean(): p.mean(), "Brier": brier_score_loss(yt, p), "ECE": ece(yt, p),
                 "cost at t*=1/21": cost(p, yt, 1 / 21)})
strat = pd.DataFrame(rows).set_index("strategy")
display(strat.round(4))
print(f"reject nothing costs {20 * yt.sum()}")
check("re-balancing barely changes the ranking (AUC within 0.02 of plain)", bool((strat["AUC"] - strat.loc["plain", "AUC"]).abs().max() < 0.02), True)
check("re-balanced models are badly calibrated (mean p far above the fail rate)",
      bool((strat.iloc[1:, 2] > 5 * yt.mean()).all()), True)
check("at t* the plain (calibrated) model is cheapest", bool(strat["cost at t*=1/21"].idxmin() == "plain"), True)
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Accuracy as the metric | 99 % "accuracy", capture near 0 | compare with rejecting nothing (Part 1) |
| Threshold 0.5 | almost no rejects on calibrated rare-fail probabilities | $t^* = C_{fp}/(C_{fp}+C_{fn})$ (7.1) |
| Threshold $t^*$ on re-balanced probabilities | massive overkill | correct the probabilities or the threshold (7.2) |
| Resampling before the split | CV AP far above the test-lot AP | resample inside the fold (7.3) |
| Uncalibrated probabilities used for DPPM / cost | predicted DPPM differs from observed | reliability curve on a validation lot (Part 8) |
| Metrics from a handful of fails | results change with the seed / lot | bootstrap or per-lot spread (4.4) |
### 7.1 / 7.2 The threshold after reweighting
For a model trained with weight $w$ on fails, the equivalent threshold on its own scores is $t_w = \frac{w t^*}{w t^* + 1 - t^*}$ (2.6 with $\beta = 1/w$).
"""),
code(r"""
w_bal = (1 - ytr).sum() / ytr.sum()
p_bal = models["class_weight balanced"].predict_proba(Z[te])[:, 1]
t_star = 1 / 21
t_w = w_bal * t_star / (w_bal * t_star + 1 - t_star)
grid = np.linspace(0.001, 0.999, 999)
t_emp = grid[int(np.argmin([cost(p_bal, yt, t) for t in grid]))]
print(f"balanced weight w = {w_bal:.1f}: cost at t* = {cost(p_bal, yt, t_star)}, at the corrected t_w = {t_w:.3f}: {cost(p_bal, yt, t_w)}, "
      f"best possible on the test lots (t = {t_emp:.3f}, optimistic): {cost(p_bal, yt, t_emp)}")
check("correcting the threshold for the weight reduces the cost a lot", bool(cost(p_bal, yt, t_w) < 0.5 * cost(p_bal, yt, t_star)), True)
"""),
md(r"""
### 7.3 Oversampling before the split leaks
Random oversampling repeats each training fail 10 times. Done **before** a 5-fold split, copies of a test fail sit in the training folds, and a flexible model (random forest) recognises them. Done inside the fold, the copies stay in training.
"""),
code(r"""
Ztr = Z[tr]
rng = np.random.default_rng(7)
io_all = oversample(ytr, 10, rng)
Xo, yo = Ztr[io_all], ytr[io_all]
rf = lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=1, n_jobs=4, random_state=0)
before, inside = [], []
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xo, yo):
    before.append(average_precision_score(yo[b], rf().fit(Xo[a], yo[a]).predict_proba(Xo[b])[:, 1]))
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Ztr, ytr):
    ia = oversample(ytr[a], 10, rng)
    m = rf().fit(Ztr[a][ia], ytr[a][ia])
    inside.append(average_precision_score(ytr[b], m.predict_proba(Ztr[b])[:, 1]))
print(f"CV AP, oversampled before the split: {np.mean(before):.3f} (its test folds are 50 % fails: baseline about {yo.mean():.2f})")
print(f"CV AP, oversampled inside the training fold: {np.mean(inside):.3f} (baseline {ytr.mean():.3f})")
check("oversampling before the split is wildly optimistic", bool(np.mean(before) > np.mean(inside) + 0.3), True)
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: cost threshold, calibration after reweighting, a DPPM target
### 8.1 The Bayes threshold on calibrated probabilities vs a threshold search
Expected cost against the threshold on the **validation** lots for the plain model: the minimum should sit near $t^* = 1/21$ if the model is calibrated.
"""),
code(r"""
p_va = lr.predict_proba(Z[va])[:, 1]
yv = y[va]
grid = np.linspace(0.002, 0.3, 300)
cv_cost = np.array([cost(p_va, yv, t) for t in grid])
t_val = grid[int(np.argmin(cv_cost))]
exp_cost = np.array([np.sum(np.where(p_va >= t, 1 - p_va, 20 * p_va)) for t in grid])   # model-expected cost
print(f"validation lots: {len(yv)} dies, {yv.sum()} fails; best threshold by search {t_val:.3f} (cost {cv_cost.min()}), "
      f"t* = {t_star:.3f} (cost {cost(p_va, yv, t_star)}); model-expected cost is minimal at {grid[int(np.argmin(exp_cost))]:.3f}")
check("the model-expected cost is minimal at t* (Bayes rule)", float(grid[int(np.argmin(exp_cost))]), t_star, tol=0.005)
fig, ax = new_figure("Cost 20 x escapes + overkill on the validation lots", "threshold t", "cost")
ax.plot(grid, cv_cost, label="observed cost")
ax.plot(grid, exp_cost, label="expected cost from the probabilities")
ax.axvline(t_star, color="k", ls="--", lw=1, label="t* = 1/21")
ax.axhline(20 * yv.sum(), color="grey", ls=":", label="reject nothing")
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
**Reading the result.** The model-expected cost (computed from the probabilities alone) is minimal exactly at $t^*$, as the Bayes rule says. The observed cost on the validation lots prefers a higher threshold, because these two lots have a lower fail rate than the training lots (lot-to-lot shift) and only 25 fails: a threshold searched on one small validation set is noisy, while $t^*$ needs no search, only calibration.
### 8.2 Calibration after reweighting: prior correction vs Platt scaling on a validation lot
Take the `class_weight="balanced"` model. Fix its probabilities (a) with the prior correction of 2.6 ($\beta = 1/w$), (b) with Platt scaling fitted on the validation lots. Judge on the test lots.
"""),
code(r"""
def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))
def prior_correct(ps, beta):
    return beta * ps / (beta * ps + 1 - ps)
pb_va, pb_te = models["class_weight balanced"].predict_proba(Z[va])[:, 1], p_bal
pc = prior_correct(pb_te, 1 / w_bal)
platt = LogisticRegression(C=1e6, max_iter=10000, tol=1e-12).fit(logit(pb_va)[:, None], yv)
pp = platt.predict_proba(logit(pb_te)[:, None])[:, 1]
b_platt = logreg_newton(logit(pb_va)[:, None], yv, np.ones(len(yv)), C=1e6)
check_array("Platt scaling by Newton = sklearn (a 1-feature logistic regression)", b_platt, np.r_[platt.intercept_, platt.coef_[0]], tol=1e-4)
cal = pd.DataFrame({"model": ["plain", "balanced (raw)", "balanced + prior correction", "balanced + Platt (validation lots)"],
                    "mean p": [p_te.mean(), pb_te.mean(), pc.mean(), pp.mean()],
                    "Brier": [brier_score_loss(yt, q) for q in (p_te, pb_te, pc, pp)],
                    "ECE": [ece(yt, q) for q in (p_te, pb_te, pc, pp)],
                    "cost at t*": [cost(q, yt, t_star) for q in (p_te, pb_te, pc, pp)]}).set_index("model")
display(cal.round(4))
print(f"observed test fail rate {yt.mean():.4f}")
check("prior correction fixes most of the miscalibration", bool(cal.loc["balanced + prior correction", "ECE"] < 0.3 * cal.loc["balanced (raw)", "ECE"]), True)
fig, ax = new_figure("Reliability on the test lots (quantile bins)", "mean predicted fail probability", "observed fail rate", figsize=(6, 5))
for q, nm in [(p_te, "plain"), (pb_te, "balanced (raw)"), (pc, "balanced + prior correction"), (pp, "balanced + Platt")]:
    o, m_, _ = reliability(yt, q, 8)
    ax.plot(m_, o, "o-", label=nm)
ax.plot([0, 0.3], [0, 0.3], "k:", lw=1)
ax.set(xscale="symlog", yscale="symlog", xlim=(0, 1), ylim=(0, 1))
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
### 8.3 A DPPM target: the least overkill that meets it
Target: at most 2000 DPPM among shipped dies (from about 13 000 unscreened). Choose the **largest** threshold whose validation-lot DPPM meets the target (largest = least overkill), then report the test lots. The curve shows overkill against escapes for every threshold: the screen's trade-off.
"""),
code(r"""
def screen_stats(p, y_, t):
    rej = p >= t
    esc, ovk = int(np.sum(~rej & (y_ == 1))), int(np.sum(rej & (y_ == 0)))
    shipped = int(np.sum(~rej))
    return {"capture": float(rej[y_ == 1].mean()), "overkill": ovk, "escapes": esc,
            "DPPM": 1e6 * esc / max(shipped, 1), "yield loss": float(rej.mean())}
target = 2000
tg = np.linspace(0.001, 0.5, 500)
dppm_va = np.array([screen_stats(p_va, yv, t)["DPPM"] for t in tg])
ok = np.where(dppm_va <= target)[0]
t_dppm = float(tg[ok.max()])
s_va, s_te = screen_stats(p_va, yv, t_dppm), screen_stats(p_te, yt, t_dppm)
print(f"unscreened DPPM: validation {1e6 * yv.mean():.0f}, test {1e6 * yt.mean():.0f}")
print(f"threshold for <= {target} DPPM on the validation lots: t = {t_dppm:.4f}")
print("validation:", {k: round(v, 4) for k, v in s_va.items()})
print("test      :", {k: round(v, 4) for k, v in s_te.items()})
check("the target is met on the validation lots", bool(s_va["DPPM"] <= target), True)
curve = np.array([[screen_stats(p_te, yt, t)["escapes"], screen_stats(p_te, yt, t)["overkill"]] for t in tg])
fig, ax = new_figure("Test lots: overkill vs escapes over all thresholds", "escapes (FT fails shipped)", "overkill (good dies rejected)")
ax.plot(curve[:, 0], curve[:, 1], label="plain logistic")
ax.scatter([s_te["escapes"]], [s_te["overkill"]], s=60, zorder=3, label=f"DPPM threshold {t_dppm:.3f}")
st_ = screen_stats(p_te, yt, t_star)
ax.scatter([st_["escapes"]], [st_["overkill"]], s=60, marker="s", zorder=3, label="cost threshold t* = 1/21")
ax.set_yscale("symlog")
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
**Reading the result.** A DPPM target is an escape constraint: on the validation lots the threshold just meets it. On the test lots it does **not**: their unscreened fail rate is about twice that of the validation lots (lot-to-lot shift, m41), so the same threshold ships about 1.5 times the target DPPM. A DPPM target is tied to the base rate of the lots it was set on; with about 50 fails a few escapes more or less also move the DPPM by thousands (4.4). Quote DPPM with its uncertainty (e.g. a binomial interval on the escapes) and confirm on more lots before changing a production screen. The overkill-escape curve is the tool for the trade-off discussion: each point is a threshold, the cost threshold and the DPPM threshold are two points on it.
### Summary
- On rare fails accuracy is the specificity in disguise; report AP with the prevalence (its baseline) and AUC, and at the operating point capture, overkill, escapes and DPPM.
- ROC is prevalence-free; precision, AP and DPPM are not.
- With calibrated probabilities the best threshold is $t^* = C_{fp}/(C_{fp}+C_{fn})$, not 0.5.
- Class weights, under/oversampling and SMOTE barely change the ranking but shift the probabilities: $\operatorname{logit}p_s = \operatorname{logit}p - \log\beta$; correct with $p = \beta p_s/(\beta p_s + 1 - p_s)$ or recalibrate on a validation lot.
- Re-balance only inside the training fold; never before the split.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from dslearn.data_m41_m42 import ws_ft_lots
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m42_imbalance")
df = ws_ft_lots(n_lots=8, wafers_per_lot=4, dies_per_wafer=400, fail_rate=0.015, lot_sd=0.5, seed=11)
F = ["vref_ws_mv", "log_ileak_ws", "idd_ws_ma", "vos_ws_uv"]
seq, y = df["lot_seq"].to_numpy(), df["ft_fail"].to_numpy()
tr, te = seq < 5, seq >= 5
X = df[F].to_numpy()
Z = (X - X[tr].mean(0)) / X[tr].std(0)
lr = LogisticRegression(max_iter=5000).fit(Z[tr], y[tr])
p = lr.predict_proba(Z[te])[:, 1]
yt = y[te]
print(len(df), "dies; test lots:", len(yt), "dies,", yt.sum(), "fails")
"""
TASKS = [
    (r"""**Task 1 (accuracy misleads).** On the test lots store `acc_none` = accuracy of rejecting nothing, and `bal_acc_none` = its balanced accuracy (mean of recall on fails and recall on good dies).""",
     "acc_none = None  # YOUR CODE HERE\nbal_acc_none = None",
     "acc_none = float(np.mean(yt == 0))\nbal_acc_none = 0.5 * (0.0 + 1.0)",
     r"""check("T1 acc_none", acc_none, 1 - yt.mean(), tol=1e-12)
check("T1 bal_acc_none", bal_acc_none, 0.5, tol=1e-12)"""),
    (r"""**Task 2 (AUC as a ranking probability).** Write `auc_rank(y, s)` = Mann-Whitney $U/(PN)$ using `rankdata` (average ranks for ties).""",
     "def auc_rank(y, s):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def auc_rank(y, s):\n    r = rankdata(s)\n    n1, n0 = y.sum(), (1 - y).sum()\n    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))",
     r"""check("T2 auc_rank = roc_auc_score", auc_rank(yt, p), roc_auc_score(yt, p), tol=1e-12)
check("T2 with ties", auc_rank(yt, np.round(p, 2)), roc_auc_score(yt, np.round(p, 2)), tol=1e-12)"""),
    (r"""**Task 3 (average precision).** Write `ap_score(y, s)` = $\sum_k (R_k - R_{k-1})P_k$ over the distinct thresholds (sort by decreasing score; take the cumulative TP and FP at the last row of each distinct score).""",
     "def ap_score(y, s):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def ap_score(y, s):\n    o = np.argsort(-s, kind='stable')\n    ys, ss = y[o], s[o]\n    last = np.r_[np.diff(ss) != 0, True]\n    tp, fp = np.cumsum(ys)[last], np.cumsum(1 - ys)[last]\n    rec, prec = tp / tp[-1], tp / (tp + fp)\n    return float(np.sum(np.diff(np.r_[0, rec]) * prec))",
     r"""check("T3 ap_score = average_precision_score", ap_score(yt, p), average_precision_score(yt, p), tol=1e-12)
check("T3 with ties", ap_score(yt, np.round(p, 2)), average_precision_score(yt, np.round(p, 2)), tol=1e-12)"""),
    (r"""**Task 4 (Bayes decision rule).** Write `bayes_threshold(c_fp, c_fn)` $= C_{fp}/(C_{fp}+C_{fn})$.""",
     "def bayes_threshold(c_fp, c_fn):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def bayes_threshold(c_fp, c_fn):\n    return c_fp / (c_fp + c_fn)",
     r"""check_function("T4 bayes_threshold", bayes_threshold, [((1, 1), 0.5), ((1, 20), 1 / 21), ((5, 95), 0.05)])"""),
    (r"""**Task 5 (random undersampling).** Write `undersample(y, beta, seed)` returning the sorted row indices of all fails plus `round(beta * n_good)` good dies drawn without replacement with `np.random.default_rng(seed).choice`.""",
     "def undersample(y, beta, seed):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def undersample(y, beta, seed):\n    rng = np.random.default_rng(seed)\n    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]\n    return np.sort(np.r_[pos, rng.choice(neg, int(round(beta * len(neg))), replace=False)])",
     r"""_i = undersample(y[tr], 0.2, 0)
check("T5 all fails kept", int(y[tr][_i].sum()), int(y[tr].sum()))
check("T5 number of good dies", int((y[tr][_i] == 0).sum()), int(round(0.2 * (y[tr] == 0).sum())))
check("T5 no duplicates", len(np.unique(_i)), len(_i))"""),
    (r"""**Task 6 (prior correction).** Write `prior_correct(p_s, beta)` $= \beta p_s/(\beta p_s + 1 - p_s)$ (probabilities of a model trained after keeping a fraction $\beta$ of the good dies, mapped back).""",
     "def prior_correct(p_s, beta):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def prior_correct(p_s, beta):\n    p_s = np.asarray(p_s, float)\n    return beta * p_s / (beta * p_s + 1 - p_s)",
     r"""check_function("T6 prior_correct", prior_correct, [((0.5, 0.1), 0.1 / 1.1), ((np.array([0.0, 1.0]), 0.3), np.array([0.0, 1.0]))])
_p = np.array([0.001, 0.02, 0.3])
_ps = _p / (_p + 0.1 * (1 - _p))
check_array("T6 inverts the undersampling shift", prior_correct(_ps, 0.1), _p, tol=1e-12)"""),
    (r"""**Task 7 (general prior shift).** Write `prior_shift(p_s, pi_s, pi)` (Saerens): $p = \frac{(\pi/\pi_s)p_s}{(\pi/\pi_s)p_s + ((1-\pi)/(1-\pi_s))(1-p_s)}$. A model trained on a balanced set ($\pi_s = 0.5$) says 0.5: what is the probability at $\pi = 0.01$? Store it as `p_at_1pct`.""",
     "def prior_shift(p_s, pi_s, pi):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\np_at_1pct = None",
     "def prior_shift(p_s, pi_s, pi):\n    a, b = pi / pi_s * p_s, (1 - pi) / (1 - pi_s) * (1 - p_s)\n    return a / (a + b)\n\n\np_at_1pct = prior_shift(0.5, 0.5, 0.01)",
     r"""check("T7 p_at_1pct", p_at_1pct, 0.01, tol=1e-12)
check("T7 no shift when the priors match", prior_shift(0.3, 0.1, 0.1), 0.3, tol=1e-12)"""),
    (r"""**Task 8 (SMOTE).** Write `smote(Xmin, n_new, k, seed)` returning `(S, i, j, u)`: with `rng = np.random.default_rng(seed)`, neighbours from `NearestNeighbors(n_neighbors=k + 1)` (drop the first column, the point itself), `i = rng.integers(0, len(Xmin), n_new)`, `j = neigh[i, rng.integers(0, k, n_new)]`, `u = rng.uniform(size=n_new)` and `S = Xmin[i] + u[:, None] * (Xmin[j] - Xmin[i])`.""",
     "def smote(Xmin, n_new, k, seed):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def smote(Xmin, n_new, k, seed):\n    rng = np.random.default_rng(seed)\n    neigh = NearestNeighbors(n_neighbors=k + 1).fit(Xmin).kneighbors(Xmin, return_distance=False)[:, 1:]\n    i = rng.integers(0, len(Xmin), n_new)\n    j = neigh[i, rng.integers(0, k, n_new)]\n    u = rng.uniform(size=n_new)\n    return Xmin[i] + u[:, None] * (Xmin[j] - Xmin[i]), i, j, u",
     r"""_Xm = Z[tr][y[tr] == 1]
_S, _i, _j, _u = smote(_Xm, 300, 5, 0)
_nb = NearestNeighbors(n_neighbors=6).fit(_Xm).kneighbors(_Xm, return_distance=False)[:, 1:]
check("T8 shape", tuple(_S.shape), (300, _Xm.shape[1]))
check("T8 points on segments", bool(np.allclose(_S, _Xm[_i] + _u[:, None] * (_Xm[_j] - _Xm[_i])) and np.all((_u >= 0) & (_u <= 1))), True)
check("T8 partner is a k-nearest fail", bool(all(j in _nb[i] for i, j in zip(_i, _j))), True)"""),
    (r"""**Task 9 (weighted logistic regression by Newton).** Write `logreg_newton(Z, y, w, C)` returning `[intercept, coefficients...]` minimising $\sum_i w_i\ell_i + \frac1{2C}\|\beta_{-0}\|^2$ (50 Newton steps from zeros; the intercept is not penalised). Check it against `LogisticRegression(class_weight={0: 1, 1: 15})`.""",
     "def logreg_newton(Z, y, w, C=1.0):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def logreg_newton(Z, y, w, C=1.0):\n    A = np.c_[np.ones(len(Z)), Z]\n    b = np.zeros(A.shape[1])\n    R = np.eye(A.shape[1]) / C\n    R[0, 0] = 0.0\n    for _ in range(50):\n        q = 1 / (1 + np.exp(-A @ b))\n        g = A.T @ (w * (q - y)) + R @ b\n        H = A.T @ (A * (w * q * (1 - q))[:, None]) + R\n        b = b - np.linalg.solve(H, g)\n    return b",
     r"""_w = np.where(y[tr] == 1, 15.0, 1.0)
_sk = LogisticRegression(C=1.0, class_weight={0: 1, 1: 15}, max_iter=10000, tol=1e-12).fit(Z[tr], y[tr])
check_array("T9 Newton = sklearn class_weight", logreg_newton(Z[tr], y[tr], _w, 1.0), np.r_[_sk.intercept_, _sk.coef_[0]], tol=1e-5)"""),
    (r"""**Task 10 (calibration checks).** Write `brier(y, p)` and `reliability(y, p, n_bins)` returning `(observed, predicted)` per quantile bin exactly like `calibration_curve(..., strategy="quantile")` (bin edges `np.percentile(p, np.linspace(0, 100, n_bins + 1))`, bin index `np.searchsorted(edges[1:-1], p)`, empty bins dropped).""",
     "def brier(y, p):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef reliability(y, p, n_bins=10):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def brier(y, p):\n    return float(np.mean((p - y) ** 2))\n\n\ndef reliability(y, p, n_bins=10):\n    e = np.percentile(p, np.linspace(0, 100, n_bins + 1))\n    b = np.searchsorted(e[1:-1], p)\n    tot = np.bincount(b, minlength=n_bins)\n    nz = tot > 0\n    return (np.bincount(b, weights=y, minlength=n_bins)[nz] / tot[nz], np.bincount(b, weights=p, minlength=n_bins)[nz] / tot[nz])",
     r"""check("T10 brier", brier(yt, p), brier_score_loss(yt, p), tol=1e-12)
_o, _m = reliability(yt, p, 8)
_to, _tm = calibration_curve(yt, p, n_bins=8, strategy="quantile")
check_array("T10 reliability = calibration_curve", np.c_[_o, _m], np.c_[_to, _tm], tol=1e-12)"""),
    (r"""**Task 11 (DPPM threshold).** Write `dppm(p, y, t)` $= 10^6\,FN/(FN+TN)$ (escapes per million shipped dies, shipped = $p < t$). Then on the test lots store `t_dppm` = the **largest** threshold in `np.linspace(0.001, 0.5, 500)` with `dppm(p, yt, t) <= 3000`, and `overkill_dppm` = the good dies rejected at it.""",
     "def dppm(p, y, t):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nt_dppm = None\noverkill_dppm = None",
     "def dppm(p, y, t):\n    ship = p < t\n    return 1e6 * np.sum(ship & (y == 1)) / max(int(ship.sum()), 1)\n\n\n_g = np.linspace(0.001, 0.5, 500)\nt_dppm = float(_g[max(i for i, t in enumerate(_g) if dppm(p, yt, t) <= 3000)])\noverkill_dppm = int(np.sum((p >= t_dppm) & (yt == 0)))",
     r"""check_function("T11 dppm", dppm, [((np.array([0.1, 0.9, 0.2, 0.05]), np.array([1, 1, 0, 0]), 0.5), 1e6 / 3)])
_g = np.linspace(0.001, 0.5, 500)
_d = np.array([1e6 * np.sum((p < t) & (yt == 1)) / max(int(np.sum(p < t)), 1) for t in _g])
_t = float(_g[np.where(_d <= 3000)[0].max()])
check("T11 t_dppm", t_dppm, _t, tol=1e-12)
check("T11 overkill_dppm", overkill_dppm, int(np.sum((p >= _t) & (yt == 0))))"""),
    (r"""**Task 12 (interpretation).** Answer with `True` / `False`:
- `auc_depends_on_prevalence`: does the ROC AUC change when only the number of good dies changes?
- `pr_baseline_is_prevalence`: is the expected AP of random scores about the prevalence?
- `resampling_changes_ranking_a_lot`: does undersampling the good dies change a logistic model's ranking a lot?
- `resample_before_split_ok`: is it fine to oversample before splitting into CV folds?
- `threshold_half_is_optimal`: is 0.5 the cost-optimal threshold when an escape costs 20 overkills?""",
     "auc_depends_on_prevalence = None  # YOUR CODE HERE\npr_baseline_is_prevalence = None\nresampling_changes_ranking_a_lot = None\nresample_before_split_ok = None\nthreshold_half_is_optimal = None",
     "auc_depends_on_prevalence = False\npr_baseline_is_prevalence = True\nresampling_changes_ranking_a_lot = False\nresample_before_split_ok = False\nthreshold_half_is_optimal = False",
     r"""check("T12 auc_depends_on_prevalence", auc_depends_on_prevalence, False)
check("T12 pr_baseline_is_prevalence", pr_baseline_is_prevalence, True)
check("T12 resampling_changes_ranking_a_lot", resampling_changes_ranking_a_lot, False)
check("T12 resample_before_split_ok", resample_before_split_ok, False)
check("T12 threshold_half_is_optimal", threshold_half_is_optimal, False)"""),
]
def build(kind: str):
    head = (f"# m42 Class imbalance: {kind}\n\n"
            "Data: `ws_ft_lots(n_lots=8, wafers_per_lot=4, dies_per_wafer=400, fail_rate=0.015, lot_sd=0.5, seed=11)`: "
            "12800 dies, about 1.5 % FT fails; lots 1-5 train, lots 6-8 test; `p` = plain logistic probabilities on the test lots. "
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
