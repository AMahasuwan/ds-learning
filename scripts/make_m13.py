"""Generate the m13 k-nearest neighbours notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m13.py
Idempotent: overwrites the three notebooks in modules/b1_linear/m13_knn/.
Follows the full 8-part model template (course/module_template.md); m07 is the reference module.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b1_linear" / "m13_knn"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


SETUP_LESSON = r"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial import distance
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import KNNImputer
from sklearn.metrics import accuracy_score, recall_score, precision_score
from dslearn.data import wafer_map_param, paired_parametrics
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m13_knn")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)


def two_arcs(n, noise, rng):
    # two interleaving half-moons, a classic non-linear 2-class problem
    t = rng.uniform(0, np.pi, n)
    lab = rng.integers(0, 2, n)
    x = np.where(lab == 0, np.cos(t), 1 - np.cos(t))
    y = np.where(lab == 0, np.sin(t), 0.5 - np.sin(t))
    return np.column_stack([x, y]) + rng.normal(0, noise, (n, 2)), lab
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m13 k-nearest neighbours (kNN): lesson

**Question the model answers:** *"Which already-measured examples look most like this new one, and what happened to them?"*

kNN is the simplest model that can learn any boundary. It has **no training step**: the model *is* the stored data. To predict, find the $k$ stored points closest to the query and let them vote (classification) or average (regression). Everything interesting is hidden in two words: *closest* (the distance and the scaling) and $k$ (the bias-variance dial).

| Part | Content |
|---|---|
| 1 | How it thinks: memory as the model, a neighbourhood vote, k = 1 vs k = 100 |
| 2 | The math: distance metrics, kNN as a local density / posterior estimate, distance weighting, kNN regression and its bias-variance decomposition, the Cover-Hart bound |
| 3 | Build it from scratch in NumPy (classifier, weighted regressor) and match scikit-learn |
| 4 | Statistics: choosing $k$ by cross-validation, the curse of dimensionality in numbers, Bayes error and Cover-Hart by simulation |
| 5 | Data: scaling (critical), irrelevant features, categorical inputs, missing values (`KNNImputer`), duplicates, class imbalance |
| 6 | Library: `KNeighborsClassifier` / `KNeighborsRegressor` / `NearestNeighbors`, every parameter; KD-tree and ball-tree speed |
| 7 | Failure modes, each with a check you can run |
| 8 | Apply to test data: wafer-map neighbourhood smoothing and kNN-distance outlier detection (a preview of anomaly detection, m25) |

**Prerequisites:** m01 (norms, distance), m04 (bias, variance), m07 (train/test, bias-variance), m12 (Mahalanobis distance, Bayes classifier).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 6. Statistical Machine Learning › K-Nearest Neighbors (p.238-249); › K-Nearest Neighbors / Distance Metrics › p.260 (Euclidean, Manhattan, Mahalanobis); index entries "choosing K", "standardization in KNN", "KNN as a feature engine".
- Practical Statistics for Data Scientists › Chapter 5. Classification › Discriminant Analysis / Covariance Matrix › p.220 (Mahalanobis as a multivariate z-score).
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

A new die arrives. You do not fit any equation. You look up the $k$ dies in your database whose measurements are closest to it and ask how they ended up (pass/fail, final-test value). The answer for the new die is their majority vote or their average.

- **"Training"** = storing the data (plus, at most, building a search index).
- **Prediction** = a search: compute distances, take the $k$ smallest, vote.
- **Assumption** = *smoothness*: points that are close in feature space have similar labels. Nothing else: no Gaussian, no straight line.

$k$ sets how local the answer is. $k = 1$ copies the single nearest neighbour: the boundary wraps around every training point (low bias, high variance). Large $k$ averages over a wide area: smooth boundary, but it blurs real structure (high bias). $k = n$ always predicts the majority class.
"""),
code(r"""
rng = np.random.default_rng(0)
X1, y1 = two_arcs(300, 0.25, rng)
q = np.array([0.5, 0.25])
d_q = np.sqrt(((X1 - q) ** 2).sum(1))
nn7 = np.argsort(d_q)[:7]
g1, g2 = np.meshgrid(np.linspace(-1.6, 2.6, 250), np.linspace(-1.3, 1.7, 250))
G = np.column_stack([g1.ravel(), g2.ravel()])
fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
axes[0].scatter(*X1[y1 == 0].T, s=10, label="class 0")
axes[0].scatter(*X1[y1 == 1].T, s=10, label="class 1")
axes[0].scatter(*X1[nn7].T, s=90, facecolors="none", edgecolors="k", label="7 nearest")
axes[0].scatter(*q, marker="*", s=250, color="C3", label="query")
axes[0].add_patch(plt.Circle(q, d_q[nn7[-1]], fill=False, ls="--"))
axes[0].set_title(f"query: {np.sum(y1[nn7] == 1)} of 7 neighbours are class 1")
axes[0].set_aspect("equal")
axes[0].legend(fontsize=7)
for ax, k in zip(axes[1:], [1, 15, 150]):
    m = KNeighborsClassifier(n_neighbors=k).fit(X1, y1)
    ax.contourf(g1, g2, m.predict_proba(G)[:, 1].reshape(g1.shape), levels=20, cmap="RdBu_r", alpha=0.4)
    ax.scatter(*X1.T, c=y1, cmap="RdBu_r", s=6, edgecolors="k", linewidths=0.2)
    ax.set_title(f"k = {k}: train acc {m.score(X1, y1):.2f}")
plt.tight_layout()
plt.show()
"""),
md(r"""
**Key idea to keep:** kNN replaces a model with a *similarity search*. Its quality is the quality of "similar": the right features, on the right scale, in a space with few enough dimensions for "near" to mean something.
""")]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step

**Notation.** Training set $\{(x_i, y_i)\}_{i=1}^n$, $x_i\in\mathbb R^p$. For a query $x$, $N_k(x)$ is the set of indices of the $k$ training points with the smallest distance $d(x, x_i)$.

### 2.1 Distance metrics
| Metric | Formula | Notes |
|---|---|---|
| Euclidean ($L_2$) | $\sqrt{\sum_j (a_j-b_j)^2}$ | default; straight-line distance; sensitive to big differences in one feature |
| Manhattan ($L_1$) | $\sum_j \lvert a_j-b_j\rvert$ | sum of per-feature gaps; less dominated by one large gap |
| Minkowski ($L_q$) | $\big(\sum_j \lvert a_j-b_j\rvert^q\big)^{1/q}$ | $q=1$ Manhattan, $q=2$ Euclidean, $q\to\infty$ Chebyshev $\max_j\lvert a_j-b_j\rvert$ |
| Mahalanobis | $\sqrt{(a-b)^\top\Sigma^{-1}(a-b)}$ | scale- and correlation-aware (m12); Euclidean after whitening (Practical Statistics for Data Scientists › Ch. 6 › Distance Metrics › p.260) |
| Cosine distance | $1 - \dfrac{a^\top b}{\lVert a\rVert\,\lVert b\rVert}$ | only the *direction* counts, not the length: shapes of curves, spectra, test-vector profiles |

A *metric* satisfies $d(a,b)\ge0$, $d(a,b)=0 \iff a=b$, symmetry, and the triangle inequality $d(a,c)\le d(a,b)+d(b,c)$. Tree indexes (Part 6) rely on the triangle inequality to skip whole regions; cosine distance is not a true metric, so it falls back to brute force.

**Why scaling is critical.** Euclidean distance adds squared differences in the features' own units. If test 1 is in volts (spread 0.001) and test 2 in nanoamps (spread 50), test 2 decides every distance on its own; test 1 is invisible. Standardise each feature, $z_j = (x_j-\bar x_j)/s_j$, using **training** statistics (Part 5).

### 2.2 kNN as a local estimate of the posterior
Put a small ball around $x$ that contains exactly $k$ training points, with volume $V$. A density estimate is "points per volume": $\hat p(x) = \frac{k}{nV}$. Of those $k$ points, $k_c$ belong to class $c$; per class $\hat p(x\mid c) = \frac{k_c}{n_cV}$ and the prior is $\hat\pi_c = n_c/n$. Bayes' rule (m03, m12):
$$\hat P(c\mid x) = \frac{\hat\pi_c\,\hat p(x\mid c)}{\hat p(x)} = \frac{\frac{n_c}{n}\cdot\frac{k_c}{n_cV}}{\frac{k}{nV}} = \frac{k_c}{k}.$$
**The vote share is a posterior estimate.** kNN is a Bayes classifier with a non-parametric density estimate, where m12 used a Gaussian. Picking the majority class = picking the largest estimated posterior. Note the posterior can only take the values $0, \frac1k, \frac2k, \dots, 1$: with $k = 5$ "0.6" means 3 of 5.

### 2.3 Distance weighting
Uniform voting treats the closest and the $k$-th neighbour alike. Weighted voting uses $w_i = 1/d(x,x_i)$:
$$\hat P(c\mid x) = \frac{\sum_{i\in N_k(x)} w_i\,\mathbb 1(y_i=c)}{\sum_{i\in N_k(x)} w_i},\qquad \hat f(x) = \frac{\sum_{i\in N_k(x)} w_i\,y_i}{\sum_{i\in N_k(x)} w_i}\ (\text{regression}).$$
It reduces the sensitivity to $k$ and makes the fit interpolate the training points exactly (a training point is its own neighbour at distance 0, weight $\infty$), so training error is always 0: judge it only on held-out data.

### 2.4 kNN regression and its bias-variance decomposition
$\hat f(x_0) = \frac1k\sum_{l\in N_k(x_0)} y_l$. Assume $y_i = f(x_i) + \varepsilon_i$ with independent noise, $E\varepsilon=0$, $\operatorname{Var}\varepsilon=\sigma^2$, and treat the training inputs as fixed. For a new $Y_0 = f(x_0)+\varepsilon_0$:

**Step 1.** $E\hat f(x_0) = \frac1k\sum_{l} f(x_l)$ (the noise averages to zero).

**Step 2.** $\hat f(x_0) - E\hat f(x_0) = \frac1k\sum_l\varepsilon_l$, so $\operatorname{Var}\hat f(x_0) = \frac{1}{k^2}\cdot k\sigma^2 = \frac{\sigma^2}{k}$.

**Step 3.** $\varepsilon_0$ is independent of the training noise, so the expected squared error splits into three parts:
$$E\big[(Y_0-\hat f(x_0))^2\big] = \underbrace{\sigma^2}_{\text{irreducible}} + \underbrace{\Big(f(x_0) - \frac1k\sum_{l\in N_k(x_0)} f(x_l)\Big)^2}_{\text{bias}^2:\ \text{grows with }k} + \underbrace{\frac{\sigma^2}{k}}_{\text{variance: falls with }k}.$$
Small $k$: neighbours are very close (small bias) but few (variance $\sigma^2/k$ large). Large $k$: the average reaches far-away points where $f$ is different (bias). The **effective number of parameters** is about $n/k$ (one "local mean" per group of $k$ points), the counterpart of $p$ in m07.

### 2.5 How good can 1-NN be? The Cover-Hart bound (1967)
Let $r(x) = \min_c P(c\mid x)$ be the error of the best possible (Bayes) rule at $x$ for two classes, and $R^* = E[r(X)]$ the **Bayes error rate**. As $n\to\infty$ the nearest neighbour $x'$ of $x$ gets arbitrarily close, so its label $y'$ has the same class probabilities $p = P(1\mid x)$, independently of the query's own label $y$.

**Step 1.** 1-NN errs when $y\ne y'$: $P(\text{err}\mid x) = p(1-p) + (1-p)p = 2p(1-p) = 2r(x)(1-r(x))$ (symmetric in $p$ and $1-p$).

**Step 2.** Average over $x$: $R_{1NN} = E[2r(1-r)] = 2R^* - 2E[r^2]$.

**Step 3.** $E[r^2] \ge (E r)^2 = R^{*2}$ (variance is non-negative), so
$$R^* \;\le\; R_{1NN} \;\le\; 2R^*(1-R^*) \;\le\; 2R^*.$$
(The lower bound: $2r(1-r) \ge r$ because $r\le\frac12$.) **With unlimited data, the simplest rule has at most twice the best possible error.** And if $k\to\infty$ with $k/n\to0$, the kNN error converges to $R^*$ itself (the vote share converges to the true posterior). The catch is in "unlimited data": the curse of dimensionality (Part 4.2) tells how much data "unlimited" is.
"""),
code(r"""
a, b = np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.0, 3.5])
for name, val, ref in [("euclidean", np.sqrt(((a - b) ** 2).sum()), distance.euclidean(a, b)),
                       ("manhattan", np.abs(a - b).sum(), distance.cityblock(a, b)),
                       ("minkowski q=3", (np.abs(a - b) ** 3).sum() ** (1 / 3), distance.minkowski(a, b, 3)),
                       ("chebyshev", np.abs(a - b).max(), distance.chebyshev(a, b)),
                       ("cosine", 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), distance.cosine(a, b))]:
    print(f"{name:14s} by hand {val:.6f}   scipy {ref:.6f}")
S_ab = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 0.25]])
print(f"mahalanobis    by hand {np.sqrt((a - b) @ np.linalg.solve(S_ab, a - b)):.6f}   scipy {distance.mahalanobis(a, b, np.linalg.inv(S_ab)):.6f}")
# unit balls: the set of points at distance 1 from the origin for each metric
t = np.linspace(0, 2 * np.pi, 400)
fig, ax = new_figure("Unit 'circles' of the Minkowski family", "x1", "x2", figsize=(5, 5))
for qq in [1, 2, 4, np.inf]:
    u = np.column_stack([np.cos(t), np.sin(t)])
    nrm = np.abs(u).max(1) if np.isinf(qq) else (np.abs(u) ** qq).sum(1) ** (1 / qq)
    ax.plot(*(u / nrm[:, None]).T, label=f"q = {qq}")
ax.set_aspect("equal")
ax.legend()
plt.show()
""")]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

Three pieces: a pairwise distance matrix (vectorised with $\lVert a-b\rVert^2 = \lVert a\rVert^2 + \lVert b\rVert^2 - 2a^\top b$), a neighbour search (`np.argpartition` finds the $k$ smallest without a full sort), and a vote / average.
"""),
code(r"""
def pairwise_dist(A, B, metric="euclidean"):
    if metric == "euclidean":
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0.0))                          # clip tiny negative round-off
    if metric == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(-1)
    raise ValueError(metric)


def kneighbors(X_train, X_query, k, metric="euclidean"):
    D = pairwise_dist(X_query, X_train, metric)
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]                  # k smallest, unordered
    order = np.argsort(np.take_along_axis(D, idx, 1), axis=1)
    idx = np.take_along_axis(idx, order, 1)                           # sorted by distance
    return np.take_along_axis(D, idx, 1), idx


def knn_predict_proba(X_train, y_train, X_query, k, weights="uniform", metric="euclidean"):
    dist, idx = kneighbors(X_train, X_query, k, metric)
    classes = np.unique(y_train)
    w = np.ones_like(dist) if weights == "uniform" else 1.0 / np.maximum(dist, 1e-12)
    votes = np.stack([(w * (y_train[idx] == c)).sum(1) for c in classes], axis=1)
    return votes / votes.sum(1, keepdims=True)


def knn_predict(X_train, y_train, X_query, k, **kw):
    classes = np.unique(y_train)
    return classes[np.argmax(knn_predict_proba(X_train, y_train, X_query, k, **kw), axis=1)]   # ties -> smallest label


def knn_regress(X_train, y_train, X_query, k, weights="uniform"):
    dist, idx = kneighbors(X_train, X_query, k)
    w = np.ones_like(dist) if weights == "uniform" else 1.0 / np.maximum(dist, 1e-12)
    return (w * y_train[idx]).sum(1) / w.sum(1)
"""),
code(r"""
X_tr1, X_te1, y_tr1, y_te1 = train_test_split(X1, y1, test_size=0.3, random_state=1, stratify=y1)
for k, wts, met in [(1, "uniform", "euclidean"), (7, "uniform", "euclidean"), (7, "distance", "euclidean"), (9, "uniform", "manhattan")]:
    mine = knn_predict_proba(X_tr1, y_tr1, X_te1, k, weights=wts, metric=met)
    sk = KNeighborsClassifier(n_neighbors=k, weights=wts, metric=met).fit(X_tr1, y_tr1)
    print(f"k={k:2d} {wts:8s} {met:9s}: max |proba diff| = {np.abs(mine - sk.predict_proba(X_te1)).max():.2e}, "
          f"same labels: {np.array_equal(knn_predict(X_tr1, y_tr1, X_te1, k, weights=wts, metric=met), sk.predict(X_te1))}, "
          f"test acc {sk.score(X_te1, y_te1):.3f}")
xr = np.sort(rng.uniform(0, 10, 200))
yr = np.sin(xr) + rng.normal(0, 0.3, xr.size)
xq = np.linspace(0.05, 9.95, 300)
for wts in ["uniform", "distance"]:
    ref = KNeighborsRegressor(n_neighbors=10, weights=wts).fit(xr[:, None], yr).predict(xq[:, None])
    print(f"regression k=10 {wts:8s}: max diff vs sklearn = {np.abs(knn_regress(xr[:, None], yr, xq[:, None], 10, wts) - ref).max():.2e}")
fig, ax = new_figure("kNN regression: a step-like local average", "x", "y")
ax.scatter(xr, yr, s=8, alpha=0.5, label="data")
for k in [1, 10, 60]:
    ax.plot(xq, knn_regress(xr[:, None], yr, xq[:, None], k), label=f"k = {k}")
ax.plot(xq, np.sin(xq), "k--", label="truth")
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
The from-scratch versions match sklearn exactly. The regression curve is piecewise constant (it only changes when the neighbour set changes): $k = 1$ follows the noise, $k = 60$ flattens the peaks (bias), $k = 10$ is a reasonable middle.
""")]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it

### 4.1 Choosing $k$: cross-validation and the bias-variance curve
Training error is useless for choosing $k$: with $k = 1$ every training point is its own nearest neighbour, so the training error is 0. Use $V$-fold cross-validation (m07, m41) and plot the error against $k$ (or against the effective number of parameters $n/k$). Rules of thumb ($k \approx \sqrt n$, odd $k$ for two classes to avoid ties) are only starting points (Practical Statistics for Data Scientists › Ch. 6 › K-Nearest Neighbors, "choosing K").
"""),
code(r"""
X41, y41 = two_arcs(600, 0.3, np.random.default_rng(41))
k_list = [1, 3, 5, 9, 15, 25, 41, 71, 121, 201, 301]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
tr_err, cv_err, cv_sd = [], [], []
for k in k_list:
    m = KNeighborsClassifier(n_neighbors=k)
    s = cross_val_score(m, X41, y41, cv=cv)
    cv_err.append(1 - s.mean())
    cv_sd.append(s.std())
    tr_err.append(1 - m.fit(X41, y41).score(X41, y41))
best = k_list[int(np.argmin(cv_err))]
fig, ax = new_figure("Train vs 5-fold CV error: bias-variance in k", "k (log scale; left = flexible)", "error rate")
ax.semilogx(k_list, tr_err, "o-", label="training error")
ax.errorbar(k_list, cv_err, yerr=cv_sd, fmt="o-", capsize=3, label="CV error (+/- 1 sd over folds)")
ax.axvline(best, color="C3", ls=":", label=f"best k = {best}")
ax.legend()
plt.show()
print(pd.DataFrame({"k": k_list, "n/k (eff. params)": np.round(480 / np.array(k_list), 1), "train err": tr_err, "CV err": cv_err}).to_string(index=False))
"""),
md(r"""
Read the curve the m07 way: on the left (small $k$) training error is near 0 and CV error is high: **variance**. On the right the two meet and rise together: **bias**. Pick the minimum, or the largest $k$ within one standard error of it (a smoother, more stable model for almost the same error).

### 4.2 The curse of dimensionality, in numbers
kNN assumes the $k$ nearest points are *near*. In high dimensions that fails, for three geometric reasons:

1. **To capture a fraction $f$ of uniformly spread data you need a cube of edge $f^{1/p}$.** For $f = 1\%$: edge 0.01 in 1-D, 0.1 in 2-D, 0.63 in 10-D, 0.91 in 50-D. A "neighbourhood" with 1 % of the data spans most of the range of every feature: it is not local any more.
2. **Almost all volume sits near the surface.** The fraction of a unit cube within $\varepsilon$ of the boundary is $1-(1-2\varepsilon)^p$: with $\varepsilon = 0.05$ that is 19 % in 2-D and 99.5 % in 50-D. Every point is an edge point, where estimates are worst.
3. **Distances concentrate.** For random points the relative contrast $\frac{d_{\max}-d_{\min}}{d_{\min}}$ from a query to the others shrinks toward 0 as $p$ grows: the nearest and the farthest point are almost equally far. "Nearest" then carries little information. (Each squared distance is a sum of $p$ independent terms; its mean grows like $p$ while its sd grows like $\sqrt p$, so the relative spread falls like $1/\sqrt p$.)

The consequence for data: to keep the same neighbourhood size you need the sample size to grow **exponentially** with $p$. The remedies: fewer, better features (domain knowledge, m22 PCA, feature selection), a metric that ignores irrelevant directions, or a model that does not depend on raw distances.
"""),
code(r"""
dims = np.array([1, 2, 3, 5, 10, 20, 50, 100, 500])
rng42 = np.random.default_rng(42)
contrast, ratio_nn = [], []
for d in dims:
    U = rng42.random((2001, d))
    dd = np.sqrt(((U[1:] - U[0]) ** 2).sum(1))
    contrast.append((dd.max() - dd.min()) / dd.min())
    ratio_nn.append(dd.min() / dd.mean())
tab = pd.DataFrame({"p": dims, "edge for 1 % of data": 0.01 ** (1 / dims), "volume within 0.05 of surface": 1 - 0.9 ** dims,
                    "(dmax-dmin)/dmin": contrast, "nearest / mean distance": ratio_nn})
print(tab.to_string(index=False))
# kNN accuracy when irrelevant noise features are added to the 2 informative ones
X42, y42 = two_arcs(800, 0.25, np.random.default_rng(43))
acc_noise = []
noise_dims = [0, 2, 5, 10, 20, 50, 100]
for m_noise in noise_dims:
    Xn = np.column_stack([X42, np.random.default_rng(44).normal(0, 0.5, (800, m_noise))])
    acc_noise.append(cross_val_score(KNeighborsClassifier(15), Xn, y42, cv=cv).mean())
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].semilogx(dims, contrast, "o-")
axes[0].set(title="distance contrast collapses with dimension", xlabel="dimension p", ylabel="(dmax - dmin) / dmin")
axes[1].plot(noise_dims, acc_noise, "o-")
axes[1].axhline(0.5, color="k", ls=":")
axes[1].set(title="kNN (k = 15) accuracy vs added noise features", xlabel="number of irrelevant features", ylabel="CV accuracy")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 4.3 Bayes error and Cover-Hart by simulation
Two classes $\mathcal N(0, I_2)$ and $\mathcal N((2,0), I_2)$ with equal priors. The Bayes rule is the perpendicular bisector, and its error is $R^* = \Phi(-\Delta/2)$ with Mahalanobis separation $\Delta = 2$ (m12): $R^* = \Phi(-1) = 0.1587$. Cover-Hart predicts a 1-NN error between $R^*$ and $2R^*(1-R^*) = 0.267$ for large $n$, and a large-$k$ kNN error close to $R^*$.
"""),
code(r"""
r43 = np.random.default_rng(430)
R_star = stats.norm.cdf(-1.0)
bound = 2 * R_star * (1 - R_star)


def gauss_pair(n, r):
    lab = r.integers(0, 2, n)
    return r.normal(0, 1, (n, 2)) + np.column_stack([2.0 * lab, np.zeros(n)]), lab


Xte43, yte43 = gauss_pair(20000, r43)
rows = []
for n_train in [100, 1000, 10000, 50000]:
    Xtr43, ytr43 = gauss_pair(n_train, r43)
    row = {"n train": n_train}
    for k in [1, 5, 51, 201]:
        if k < n_train:
            row[f"k={k}"] = 1 - KNeighborsClassifier(k).fit(Xtr43, ytr43).score(Xte43, yte43)
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
print(f"Bayes error R* = {R_star:.4f}   Cover-Hart upper bound 2R*(1-R*) = {bound:.4f}")
"""),
md(r"""
The 1-NN error settles at about 0.22: above $R^* = 0.159$ and below the Cover-Hart bound 0.267 (the bound is reached only if $r(x)$ is the same everywhere; here it varies, so $E[r^2] > R^{*2}$ and the error is lower). With enough data a large $k$ gets close to $R^*$. In 2-D, 10 000 points is "unlimited"; Part 4.2 shows why it would not be in 50-D.
""")]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what kNN needs and how to prepare it

| Item | What kNN needs | What to do |
|---|---|---|
| Scale | comparable units, because every feature adds directly to the distance | **always** standardise (or robust-scale) using training statistics, inside a pipeline; Mahalanobis if features are strongly correlated |
| Relevance | only features that matter: every irrelevant feature adds noise to every distance | select features with domain knowledge; drop IDs, timestamps, constant columns |
| Dimension | few features (roughly $p \lesssim 10$-$20$ for raw kNN) | PCA (m22) or feature selection first |
| Categorical | a numeric distance | one-hot (each mismatch adds a fixed amount) with scaling; Hamming or Gower distance for mixed data |
| Missing values | complete rows (NaN breaks distances) | `KNNImputer` (fill from the neighbours' values), or a simple imputer; keep a "was missing" flag |
| Duplicates | independent rows | a retested die appears twice: keep both in the **same** fold (`GroupKFold`), or it will find its own twin (Part 7) |
| Size | memory for all of it; prediction cost grows with $n$ | fine up to $10^5$-$10^6$ rows with tree indexes in low $p$; otherwise approximate search or another model |
| Class balance | the majority class wins most votes | `weights="distance"`, a lower vote threshold for the rare class, or resampling (m42) |

### 5.1 Scaling: one feature in volts, one in nanoamps
"""),
code(r"""
r51 = np.random.default_rng(51)
n51 = 1000
y51 = r51.integers(0, 2, n51)
vth_v = 0.45 + 0.002 * y51 + r51.normal(0, 0.0015, n51)       # informative, tiny numbers (volts)
ileak_na = 200 + r51.normal(0, 50, n51)                         # useless here, big numbers (nanoamps)
X51 = np.column_stack([vth_v, ileak_na])
raw = cross_val_score(KNeighborsClassifier(15), X51, y51, cv=cv).mean()
scaled = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(15)), X51, y51, cv=cv).mean()
only_vth = cross_val_score(KNeighborsClassifier(15), X51[:, :1], y51, cv=cv).mean()
print(f"raw units: {raw:.3f}   standardised: {scaled:.3f}   vth alone: {only_vth:.3f}")
print("share of squared distance from each feature, raw units:",
      np.round(X51.var(0) / X51.var(0).sum(), 6))
"""),
md(r"""
In raw units the nanoamp column provides 99.9999 % of every distance, so kNN is guessing. Standardising gives both features equal say; dropping the irrelevant one is better still.

### 5.2 Missing values with `KNNImputer`
The neighbour idea also fills gaps: for a row with a missing test, find the $k$ nearest rows using the tests that *are* present (`nan_euclidean` distance, rescaled for the missing coordinates) and use the mean of their values. It exploits correlations between tests, which a column-mean imputer ignores.
"""),
code(r"""
r52 = np.random.default_rng(52)
z = r52.multivariate_normal([0, 0, 0], [[1, 0.9, 0.7], [0.9, 1, 0.6], [0.7, 0.6, 1]], 500)
z_miss = z.copy()
hole = r52.random(500) < 0.15
z_miss[hole, 1] = np.nan
fill_knn = KNNImputer(n_neighbors=5).fit_transform(z_miss)[hole, 1]
fill_mean = np.full(hole.sum(), np.nanmean(z_miss[:, 1]))
print(f"RMSE of the filled values: column mean {np.sqrt(np.mean((fill_mean - z[hole, 1]) ** 2)):.3f}   "
      f"KNNImputer(k=5) {np.sqrt(np.mean((fill_knn - z[hole, 1]) ** 2)):.3f}")
"""),
md(r"""
### 5.3 Class imbalance
With 3 % bad dies, a neighbourhood of $k = 25$ contains on average less than one bad die, so the vote almost never says "bad". The vote share is still a usable *score*: lower the threshold (reject if at least 1 or 2 of $k$ neighbours are bad), or use distance weights. Always report recall (capture) **and** precision / overkill.
"""),
code(r"""
r53 = np.random.default_rng(53)
n53 = 6000
y53 = (r53.random(n53) < 0.03).astype(int)
X53 = r53.normal(0, 1, (n53, 2)) + np.column_stack([1.8 * y53, 1.2 * y53])
Xa53, Xb53, ya53, yb53 = train_test_split(X53, y53, test_size=0.5, stratify=y53, random_state=0)
rows = []
for k in [1, 5, 25, 75]:
    m = KNeighborsClassifier(k).fit(Xa53, ya53)
    p = m.predict_proba(Xb53)[:, 1]
    for rule, pred in [("majority (> 0.5)", p > 0.5), ("at least 10 % of votes", p >= 0.1)]:
        pred = pred.astype(int)
        rows.append([k, rule, recall_score(yb53, pred), precision_score(yb53, pred, zero_division=0), np.mean(pred[yb53 == 0])])
print(pd.DataFrame(rows, columns=["k", "rule", "recall (capture)", "precision", "overkill rate"]).to_string(index=False))
""")]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: scikit-learn

### 6.1 `sklearn.neighbors.KNeighborsClassifier` and `KNeighborsRegressor` (same parameters)

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_neighbors` | $k$, how many neighbours vote | start at 5-15, then choose by CV (Part 4.1); odd for two classes | small = flexible/noisy, large = smooth/biased |
| `weights` | `"uniform"`: every neighbour counts the same; `"distance"`: weight $1/d$ | `"uniform"` to start; try `"distance"` in CV, especially with imbalance or uneven density | distance weights make the result less sensitive to $k$ but interpolate the training data (train error 0) |
| `algorithm` | how neighbours are searched: `"brute"`, `"kd_tree"`, `"ball_tree"`, `"auto"` | `"auto"` | it picks a tree for low $p$ and brute force for high $p$ or sparse data; results are identical, only speed differs |
| `leaf_size` | points per leaf of the tree | `30` (default) | affects speed and memory only; change only after profiling |
| `p` | the Minkowski power $q$ (1 = Manhattan, 2 = Euclidean) | `2` | `1` is more robust when single features have occasional large gaps |
| `metric` | the distance: `"minkowski"`, `"euclidean"`, `"manhattan"`, `"chebyshev"`, `"cosine"`, `"mahalanobis"`, a callable | `"minkowski"` with standardised inputs | cosine for profile shapes; `"mahalanobis"` needs `metric_params={"VI": inv_cov}` and `algorithm="brute"` or `"ball_tree"` |
| `metric_params` | extra arguments of the metric | `None` | e.g. `{"VI": np.linalg.inv(S)}` for Mahalanobis |
| `n_jobs` | CPU cores used for the search | `None` (1); `-1` for big prediction batches | prediction is the expensive step in kNN |

`fit` only stores the data (and builds the tree). Useful methods: `predict`, `predict_proba` (vote shares, multiples of $1/k$ for uniform weights), `kneighbors(X, n_neighbors)` (distances and indices; when called **without** `X` it returns the neighbours of each training point excluding itself), `kneighbors_graph`.

`NearestNeighbors` is the same search engine with no labels: use it for outlier scores and neighbourhood statistics (Part 8). `RadiusNeighborsClassifier/Regressor` vote over all points within a fixed radius instead of a fixed count.

### 6.2 Search speed: brute force vs KD-tree vs ball tree
- **Brute force:** compute all $n$ distances per query: $O(np)$ per query, trivially parallel, best when $p$ is large.
- **KD-tree:** recursively split the data on one coordinate at the median. A query descends to its leaf, then visits other boxes only if they could contain a closer point (the triangle inequality bounds the distance to a whole box). About $O(\log n)$ per query in low $p$; degrades toward brute force above $p \approx 15$-$20$ because almost every box is "close enough" (the curse again).
- **Ball tree:** nested hyperspheres instead of boxes; works with any true metric and copes better with moderate $p$ and clustered data.
"""),
code(r"""
r62 = np.random.default_rng(62)
rows = []
for p_ in [3, 50]:
    Xs_ = r62.normal(size=(20000, p_))
    Qs_ = r62.normal(size=(2000, p_))
    ref_idx = None
    for alg in ["brute", "kd_tree", "ball_tree"]:
        nn = NearestNeighbors(n_neighbors=5, algorithm=alg).fit(Xs_)
        t0 = time.perf_counter()
        _, idx = nn.kneighbors(Qs_)
        dt = time.perf_counter() - t0
        ref_idx = idx if ref_idx is None else ref_idx
        rows.append([p_, alg, round(1000 * dt, 1), bool(np.array_equal(np.sort(idx, 1), np.sort(ref_idx, 1)))])
print(pd.DataFrame(rows, columns=["p", "algorithm", "query time 2000 x 20000 (ms)", "same neighbours as brute"]).to_string(index=False))
print("(timings depend on the machine; the pattern is what matters: trees win in low p, not in high p)")
"""),
code(r"""
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="uniform", algorithm="auto",
                                                            leaf_size=30, p=2, metric="minkowski", n_jobs=None))
X_tr41, X_te41, y_tr41, y_te41 = train_test_split(X41, y41, test_size=0.3, random_state=0, stratify=y41)
pipe.fit(X_tr41, y_tr41)
print("test accuracy:", round(pipe.score(X_te41, y_te41), 4))
print("vote shares of the first 5 test points:", pipe.predict_proba(X_te41[:5])[:, 1])
sc = pipe.named_steps["standardscaler"]
mine = knn_predict(sc.transform(X_tr41), y_tr41, sc.transform(X_te41), 15)
print("same predictions as the from-scratch version:", np.array_equal(mine, pipe.predict(X_te41)))
""")]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check

| # | Failure | Symptom | Check you can run |
|---|---|---|---|
| 7.1 | unscaled features | one feature decides everything | per-feature share of the squared distance (Part 5.1) |
| 7.2 | irrelevant or too many features | accuracy falls as features are added | CV accuracy with and without each feature group (Part 4.2) |
| 7.3 | duplicated units (retests) across train and test | near-perfect CV that collapses in production | `GroupKFold` by unit id vs plain `KFold` |
| 7.4 | extrapolation | flat prediction outside the training range | plot predictions beyond the data; check the distance to the nearest neighbour |
| 7.5 | imbalance | rare class never predicted | recall per class, vote-share threshold (Part 5.3) |
| 7.6 | slow or memory-heavy prediction | latency grows with $n$ | time `kneighbors` on a batch; tree vs brute (Part 6.2) |
| 7.7 | ties (even $k$, duplicate distances on a grid) | results depend on row order | use odd $k$; on grids use a radius neighbourhood (Part 8) |

### 7.3 Retests leak: the die finds its own twin
Each die is tested twice (a retest with small repeatability noise). If both copies can land in different folds, 1-NN simply finds the other copy of the same die.
"""),
code(r"""
r73 = np.random.default_rng(73)
n_die = 400
die_X = r73.normal(0, 1, (n_die, 4))
die_y = (die_X[:, 0] + 0.8 * r73.normal(0, 1, n_die) > 0).astype(int)        # a noisy label
X73 = np.vstack([die_X, die_X + r73.normal(0, 0.05, die_X.shape)])          # retest copy
y73 = np.r_[die_y, die_y]
groups = np.r_[np.arange(n_die), np.arange(n_die)]
m73 = KNeighborsClassifier(1)
plain = cross_val_score(m73, X73, y73, cv=KFold(5, shuffle=True, random_state=0)).mean()
grouped = cross_val_score(m73, X73, y73, cv=GroupKFold(5), groups=groups).mean()
print(f"1-NN CV accuracy: plain KFold {plain:.3f} (leaky)   GroupKFold by die {grouped:.3f} (honest)")
"""),
md(r"""
### 7.4 Extrapolation
A kNN regressor can only return averages of training targets. Beyond the training range it repeats the value at the edge, with no warning. Flag queries whose nearest-neighbour distance is much larger than typical training distances.
"""),
code(r"""
x74 = np.linspace(0, 5, 60)
y74 = 2.0 * x74 + np.random.default_rng(74).normal(0, 0.3, x74.size)
m74 = KNeighborsRegressor(5).fit(x74[:, None], y74)
xq74 = np.array([2.5, 5.0, 7.0, 10.0])
d74, _ = m74.kneighbors(xq74[:, None], n_neighbors=1)
typical = np.median(NearestNeighbors(n_neighbors=1).fit(x74[:, None]).kneighbors()[0][:, 0])   # no X: self excluded
print(pd.DataFrame({"x": xq74, "kNN prediction": m74.predict(xq74[:, None]), "truth 2x": 2 * xq74,
                    "NN distance": d74[:, 0], "flag (> 10x typical)": d74[:, 0] > 10 * typical}).to_string(index=False))
""")]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data

### 8.1 Wafer-map neighbourhood smoothing: finding single-die outliers
`wafer_map_param()` simulates one parametric on every die of a wafer: a smooth wafer signature (a radial bowl, edge dies about +2 mV, plus a left-right gradient), measurement noise, and a few isolated defective dies with an extra $\pm 3$ mV.

A **global** limit (wafer mean $\pm 3$ sd) mixes the signature with the defects: the bowl and the gradient widen the wafer-level sd, so the limit is loose; it misses a centre die that is only bad *relative to its neighbours*, and with a stronger signature it would also start flagging normal edge dies. The neighbourhood view, which is spatial kNN regression, asks: *what does this die's neighbourhood predict for it?*
1. For each die take its spatial neighbours **excluding itself** (leave-one-out, otherwise the die votes for itself).
2. Neighbourhood prediction = mean of their values (kNN regression in $(x, y)$).
3. Residual = measured − predicted; robust z-score with the median absolute deviation, $z = (r - \operatorname{med} r)/(1.4826\cdot\mathrm{MAD})$, so the outliers do not inflate their own yardstick.
4. Flag $|z| > 4$.

On a grid, many neighbours are at exactly the same distance (4 at 1, 4 at $\sqrt2$, 4 at 2, ...), so "the 8 nearest" is ambiguous at the wafer edge (Part 7.7). We use a **radius** neighbourhood of 1.5 (the 8-ring) instead: same idea, no ties.
"""),
code(r"""
wf = wafer_map_param(radius=20, noise_sd=0.4, n_outliers=15, outlier_size=3.0, seed=4)
XY = wf[["x", "y"]].to_numpy()
val = wf["value"].to_numpy()
nn8 = NearestNeighbors(radius=1.5).fit(XY)
_, ind = nn8.radius_neighbors(XY)                                        # includes the die itself
smooth = np.array([val[i[i != j]].mean() for j, i in enumerate(ind)])
resid = val - smooth
z = (resid - np.median(resid)) / (1.4826 * np.median(np.abs(resid - np.median(resid))))
flag_nbr = np.abs(z) > 4
flag_glob = np.abs(val - val.mean()) > 3 * val.std(ddof=1)
truth = wf["is_outlier"].to_numpy()


def flag_table(flags, truth):
    rows = []
    for name, f in flags.items():
        rows.append([name, int(truth.sum()), int(np.sum(f & truth)), int(np.sum(~f & truth)), int(np.sum(f & ~truth)), int((~truth).sum())])
    return pd.DataFrame(rows, columns=["method", "n true outliers", "caught", "missed", "false alarms", "n normal dies"])


print(flag_table({"global mean +/- 3 sd": flag_glob, "neighbourhood |z| > 4": flag_nbr}, truth).to_string(index=False))
fig, axes = plt.subplots(1, 4, figsize=(19, 4.5))
for ax, v, name in [(axes[0], val, "measured value (mV)"), (axes[1], smooth, "neighbourhood prediction"), (axes[2], z, "robust z of residual")]:
    sc_ = ax.scatter(XY[:, 0], XY[:, 1], c=v, s=14, marker="s", cmap="coolwarm" if ax is axes[2] else "viridis",
                     vmin=-6 if ax is axes[2] else None, vmax=6 if ax is axes[2] else None)
    plt.colorbar(sc_, ax=ax, fraction=0.046)
    ax.set_title(name)
    ax.set_aspect("equal")
axes[3].scatter(XY[:, 0], XY[:, 1], c="lightgrey", s=14, marker="s")
axes[3].scatter(*XY[flag_glob].T, s=60, facecolors="none", edgecolors="C1", label="global flag")
axes[3].scatter(*XY[flag_nbr].T, s=25, color="C3", marker="x", label="neighbourhood flag")
axes[3].scatter(*XY[truth].T, s=110, facecolors="none", edgecolors="k", label="true outlier")
axes[3].set_title("flags vs truth")
axes[3].set_aspect("equal")
axes[3].legend(fontsize=7, loc="lower left")
plt.tight_layout()
plt.show()
"""),
md(r"""
The neighbourhood residual removes the wafer signature (the bowl and the gradient sit in the prediction), so what is left is noise plus the single-die defects. This is the logic behind "good die in a bad neighbourhood" screens (GDBN) and spatial outlier screens used for automotive parts, here built from kNN regression. Note the trade: a genuine **cluster** of bad dies (a scratch, an edge ring) is absorbed into the neighbourhood prediction; detect clusters with a different tool (m21 DBSCAN, m33 CNN on wafer maps).

### 8.2 kNN-distance outlier score: a one-class screen (preview of m25)
Back to the two correlated parametrics of m12. Use **good dies only** as the reference memory. For any die, the outlier score is the distance to its $k$-th nearest reference die (standardised units). Typical dies live in a dense region (small score); a die off the correlation line has no close good neighbours (large score). The limit is the 99.73 % quantile of the *leave-one-out* scores of the reference dies themselves, the same overkill budget as $\pm3\sigma$.

Unlike Mahalanobis (m12), this needs no Gaussian shape: it works for curved or multi-modal good populations too. The price: it needs more reference data, the curse of dimensionality, and a choice of $k$.
"""),
code(r"""
df82 = paired_parametrics(n_good=900, n_bad=100, rho=0.9, seed=3)
X82 = df82[["vref_mv", "iq_ua"]].to_numpy()
y82 = df82["bad"].to_numpy()
Xa82, Xb82, ya82, yb82 = train_test_split(X82, y82, test_size=0.5, stratify=y82, random_state=0)
ref_sc = StandardScaler().fit(Xa82[ya82 == 0])
R = ref_sc.transform(Xa82[ya82 == 0])                       # reference memory: good training dies
k82 = 5
nn82 = NearestNeighbors(n_neighbors=k82).fit(R)
ref_scores = nn82.kneighbors()[0][:, -1]                   # no X -> each reference die excluding itself
thr82 = np.quantile(ref_scores, 0.9973)
test_scores = nn82.kneighbors(ref_sc.transform(Xb82))[0][:, -1]
rej82 = test_scores > thr82
nb, ng = int(np.sum(yb82 == 1)), int(np.sum(yb82 == 0))
print(f"limit = {thr82:.3f} (standardised units)")
print(pd.DataFrame([["kNN distance (k=5, good only)", nb, int(np.sum(rej82 & (yb82 == 1))), int(np.sum(~rej82 & (yb82 == 1))),
                     ng, int(np.sum(rej82 & (yb82 == 0)))]],
                   columns=["screen", "n bad", "caught", "escapes", "n good", "overkill"]).to_string(index=False))
g1_, g2_ = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-4, 4, 200))
Gs = np.column_stack([g1_.ravel(), g2_.ravel()])
score_grid = nn82.kneighbors(Gs)[0][:, -1].reshape(g1_.shape)
fig, ax = new_figure("kNN-distance score: the limit follows the shape of the good cloud", "vref (standardised)", "iq (standardised)", figsize=(6.5, 6))
ax.contourf(g1_, g2_, np.log(score_grid), levels=20, cmap="Greys", alpha=0.5)
ax.contour(g1_, g2_, score_grid, levels=[thr82], colors="C2", linewidths=2)
Tb = ref_sc.transform(Xb82)
ax.scatter(*Tb[yb82 == 0].T, s=7, label="good (test)")
ax.scatter(*Tb[yb82 == 1].T, s=14, color="C3", label="bad (test)")
ax.plot([], [], color="C2", label="kNN-distance limit")
ax.legend(fontsize=8)
plt.show()
"""),
md(r"""
**Reading the result.** The kNN limit is a data-shaped contour around the good dies, close to the Mahalanobis ellipse of m12 because the good cloud really is Gaussian here, but it would follow a banana-shaped or two-lobed good population just as well. Its edge is ragged where reference data are thin, which is the variance side of kNN. With 450 reference dies the 99.73 % quantile rests on about one or two dies, so the limit itself is uncertain: in production, use thousands of reference dies across several lots and validate the overkill per lot.

**What this does not support:** the outliers are synthetic and isolated by construction; real wafer defects cluster, drift with lot and test temperature, and must be confirmed by downstream test results.

## Summary
- kNN stores the data and predicts by a vote / average of the $k$ nearest points; the vote share $k_c/k$ is a local posterior estimate.
- Distance is everything: standardise, drop irrelevant features, choose the metric (Minkowski, Mahalanobis, cosine) on purpose.
- $k$ is the bias-variance dial (variance $\sigma^2/k$, effective parameters $\approx n/k$): choose it by CV, never on training error.
- Cover-Hart: with unlimited data 1-NN errs at most $2R^*(1-R^*)$; the curse of dimensionality says how far from unlimited real data are.
- Trees speed up search in low dimensions only; prediction, not fitting, is the cost.
- Neighbourhood residuals and kNN distances make simple, assumption-light outlier screens (m25 continues with LOF and isolation forest).
""")]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import distance
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from dslearn.data import wafer_map_param, paired_parametrics
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m13_knn")
_r = np.random.default_rng(13)
n = 800
y = _r.integers(0, 2, n)
vth_mv = 450 + 3.0 * y + _r.normal(0, 2.0, n)               # informative, mV
ileak_pa = 120 + 25.0 * y + _r.normal(0, 30.0, n)           # informative, pA (large numbers)
gain = 1.0 + _r.normal(0, 0.01, n)                          # irrelevant
X = np.column_stack([vth_mv, ileak_pa, gain])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
wf = wafer_map_param(radius=18, noise_sd=0.4, n_outliers=12, outlier_size=3.0, seed=9)
XY, val = wf[["x", "y"]].to_numpy(), wf["value"].to_numpy()
Q_wafer = np.random.default_rng(5).uniform(-12, 12, (20, 2))
U = np.random.default_rng(7).random((500, 50))
_pp = paired_parametrics(n_good=900, n_bad=100, rho=0.9, seed=21)
REF = _pp.loc[_pp.bad == 0, ["vref_mv", "iq_ua"]].to_numpy()[:600]
QRY = np.vstack([_pp.loc[_pp.bad == 0, ["vref_mv", "iq_ua"]].to_numpy()[600:], _pp.loc[_pp.bad == 1, ["vref_mv", "iq_ua"]].to_numpy()])
QRY_bad = np.r_[np.zeros(np.sum(_pp.bad == 0) - 600), np.ones(np.sum(_pp.bad == 1))].astype(int)
print("classification:", X_tr.shape, X_te.shape, "| wafer dies:", len(wf), "| reference good dies:", REF.shape, "queries:", QRY.shape)
"""

TASKS = [
    (r"""**Task 1 (Minkowski distance).** Write `minkowski(a, b, q)` $= \big(\sum_j |a_j-b_j|^q\big)^{1/q}$ (Part 2.1).""",
     "def minkowski(a, b, q):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def minkowski(a, b, q):\n    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)\n    return float((np.abs(a - b) ** q).sum() ** (1.0 / q))",
     r"""_a, _b = np.array([1.0, -2.0, 0.5]), np.array([0.0, 1.0, 2.5])
check_function("T1 minkowski", minkowski, [((_a, _b, 1), distance.minkowski(_a, _b, 1)), ((_a, _b, 2), distance.minkowski(_a, _b, 2)),
                                           ((_a, _b, 3), distance.minkowski(_a, _b, 3)), ((X_tr[0], X_tr[1], 2), distance.euclidean(X_tr[0], X_tr[1]))])"""),
    (r"""**Task 2 (standardise with training statistics).** Compute the training mean and sd (`ddof=0`, as `StandardScaler`) of each column and return `Xs_tr` and `Xs_te`, both scaled with the **training** statistics (Part 5).""",
     "Xs_tr = None      # YOUR CODE HERE\nXs_te = None",
     "_mu, _sd = X_tr.mean(0), X_tr.std(0)\nXs_tr = (X_tr - _mu) / _sd\nXs_te = (X_te - _mu) / _sd",
     r"""_sc = StandardScaler().fit(X_tr)
check_array("T2 Xs_tr", Xs_tr, _sc.transform(X_tr))
check_array("T2 Xs_te", Xs_te, _sc.transform(X_te))"""),
    (r"""**Task 3 (kNN classifier from scratch).** Write `knn_predict(X_train, y_train, X_query, k)`: Euclidean distances, the `k` nearest training rows, majority vote (ties to the smaller label). NumPy only (Part 3).""",
     "def knn_predict(X_train, y_train, X_query, k):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def knn_predict(X_train, y_train, X_query, k):\n    D = np.sqrt(((X_query[:, None, :] - X_train[None, :, :]) ** 2).sum(-1))\n    idx = np.argsort(D, axis=1)[:, :k]\n    classes = np.unique(y_train)\n    votes = np.stack([(y_train[idx] == c).sum(1) for c in classes], axis=1)\n    return classes[np.argmax(votes, axis=1)]",
     r"""_s = StandardScaler().fit(X_tr)
_A, _B = _s.transform(X_tr), _s.transform(X_te)
check_function("T3 knn_predict", knn_predict, [((_A, y_tr, _B[:60], 5), KNeighborsClassifier(5).fit(_A, y_tr).predict(_B[:60])),
                                               ((_A, y_tr, _B[60:120], 1), KNeighborsClassifier(1).fit(_A, y_tr).predict(_B[60:120]))])"""),
    (r"""**Task 4 (why scaling matters).** With $k = 5$, return the test accuracy on raw units `acc_raw` and on standardised data `acc_scaled` (your Task 2 arrays). Also return `share_ileak`: the fraction of the summed training variances (raw units) that belongs to the `ileak_pa` column (Part 5.1).""",
     "acc_raw = None    # YOUR CODE HERE\nacc_scaled = None\nshare_ileak = None",
     "acc_raw = np.mean(knn_predict(X_tr, y_tr, X_te, 5) == y_te)\nacc_scaled = np.mean(knn_predict(Xs_tr, y_tr, Xs_te, 5) == y_te)\nshare_ileak = X_tr.var(0)[1] / X_tr.var(0).sum()",
     r"""check("T4 acc_raw", acc_raw, KNeighborsClassifier(5).fit(X_tr, y_tr).score(X_te, y_te))
check("T4 acc_scaled", acc_scaled, make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X_tr, y_tr).score(X_te, y_te))
check("T4 share_ileak", share_ileak, np.var(X_tr[:, 1]) / np.var(X_tr, axis=0).sum())"""),
    (r"""**Task 5 (choose k by cross-validation).** For `k_grid = [1, 3, 5, ..., 51]` compute the mean 5-fold CV accuracy on the **training** rows of `make_pipeline(StandardScaler(), KNeighborsClassifier(k))` with `StratifiedKFold(5, shuffle=True, random_state=0)`. Return `cv_scores` (array in grid order) and `best_k` (the first k with the highest score) (Part 4.1).""",
     "k_grid = list(range(1, 52, 2))\ncv_scores = None  # YOUR CODE HERE\nbest_k = None",
     "k_grid = list(range(1, 52, 2))\n_cv = StratifiedKFold(5, shuffle=True, random_state=0)\ncv_scores = np.array([cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X_tr, y_tr, cv=_cv).mean() for k in k_grid])\nbest_k = int(k_grid[int(np.argmax(cv_scores))])",
     r"""_cv = StratifiedKFold(5, shuffle=True, random_state=0)
_cs = np.array([cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X_tr, y_tr, cv=_cv).mean() for k in range(1, 52, 2)])
check_array("T5 cv_scores", cv_scores, _cs)
check("T5 best_k", best_k, list(range(1, 52, 2))[int(np.argmax(_cs))])"""),
    (r"""**Task 6 (distance-weighted kNN regression on the wafer).** Predict the wafer value at the 20 off-grid points `Q_wafer` from the dies (`XY`, `val`) with $k = 6$ and weights $1/d$: `pred_w` (Part 2.3). Also return the unweighted prediction `pred_u`.""",
     "pred_w = None     # YOUR CODE HERE\npred_u = None",
     "_D = np.sqrt(((Q_wafer[:, None, :] - XY[None, :, :]) ** 2).sum(-1))\n_idx = np.argsort(_D, axis=1)[:, :6]\n_d = np.take_along_axis(_D, _idx, 1)\n_w = 1 / _d\npred_w = (_w * val[_idx]).sum(1) / _w.sum(1)\npred_u = val[_idx].mean(1)",
     r"""check_array("T6 pred_w", pred_w, KNeighborsRegressor(6, weights="distance").fit(XY, val).predict(Q_wafer))
check_array("T6 pred_u", pred_u, KNeighborsRegressor(6).fit(XY, val).predict(Q_wafer))"""),
    (r"""**Task 7 (curse of dimensionality).** For `dims = [1, 2, 5, 10, 20, 50]`, use the first `d` columns of `U` and the Euclidean distances from row 0 to rows 1..499. Return `contrast` = $(d_{\max}-d_{\min})/d_{\min}$ per dimension (array), and `edge_1pct` = $0.01^{1/d}$ per dimension (Part 4.2).""",
     "dims = [1, 2, 5, 10, 20, 50]\ncontrast = None   # YOUR CODE HERE\nedge_1pct = None",
     "dims = [1, 2, 5, 10, 20, 50]\n_c = []\nfor d in dims:\n    _dd = np.sqrt(((U[1:, :d] - U[0, :d]) ** 2).sum(1))\n    _c.append((_dd.max() - _dd.min()) / _dd.min())\ncontrast = np.array(_c)\nedge_1pct = 0.01 ** (1 / np.array(dims))",
     r"""_c = []
for d in [1, 2, 5, 10, 20, 50]:
    _dd = distance.cdist(U[:1, :d], U[1:, :d])[0]
    _c.append((_dd.max() - _dd.min()) / _dd.min())
check_array("T7 contrast", contrast, np.array(_c))
check_array("T7 edge_1pct", edge_1pct, np.power(0.01, 1 / np.array([1, 2, 5, 10, 20, 50.0])))"""),
    (r"""**Task 8 (Bayes error and Cover-Hart).** Two 1-D classes $\mathcal N(0, 1)$ and $\mathcal N(2.5, 1)$ with equal priors. Return the Bayes error `bayes_err` $= \Phi(-\Delta/2)$ and the Cover-Hart upper bound for 1-NN `ch_bound` $= 2R^*(1-R^*)$ (Parts 2.5, 4.3).""",
     "bayes_err = None  # YOUR CODE HERE\nch_bound = None",
     "bayes_err = stats.norm.cdf(-2.5 / 2)\nch_bound = 2 * bayes_err * (1 - bayes_err)",
     r"""_R = 0.5 * stats.norm.sf(1.25) + 0.5 * stats.norm.cdf(1.25 - 2.5)
check("T8 bayes_err", bayes_err, _R)
check("T8 ch_bound", ch_bound, 2 * _R * (1 - _R))"""),
    (r"""**Task 9 (wafer neighbourhood outliers).** For each die, take all **other** dies within distance 1.5 (the 8-ring), predict its value as their mean (`smooth`), compute the residual `val - smooth`, the robust z-score $z = (r-\operatorname{med} r)/(1.4826\,\mathrm{MAD})$ and return `n_flag` = number of dies with $|z| > 4$ and `n_caught` = how many of them are true outliers (`wf["is_outlier"]`) (Part 8.1).""",
     "smooth = None     # YOUR CODE HERE\nn_flag = None\nn_caught = None",
     "_D = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))\n_M = (_D <= 1.5) & (_D > 0)\nsmooth = (_M * val[None, :]).sum(1) / _M.sum(1)\n_r = val - smooth\n_z = (_r - np.median(_r)) / (1.4826 * np.median(np.abs(_r - np.median(_r))))\n_f = np.abs(_z) > 4\nn_flag = int(_f.sum())\nn_caught = int(np.sum(_f & wf['is_outlier'].to_numpy()))",
     r"""_, _ind = NearestNeighbors(radius=1.5).fit(XY).radius_neighbors(XY)
_sm = np.array([val[i[i != j]].mean() for j, i in enumerate(_ind)])
_r = val - _sm
_mad = stats.median_abs_deviation(_r, scale="normal")
_f = np.abs((_r - np.median(_r)) / _mad) > 4
check_array("T9 smooth", smooth, _sm)
check("T9 n_flag", n_flag, int(_f.sum()))
check("T9 n_caught", n_caught, int(np.sum(_f & wf["is_outlier"].to_numpy())))"""),
    (r"""**Task 10 (kNN-distance outlier score).** Standardise with the mean and sd (`ddof=0`) of the good reference dies `REF`. The score of a die = Euclidean distance to its 5th nearest **reference** die (for reference dies themselves, exclude the die itself). Return `ref_scores` (600 values), the limit `thr` = `np.quantile(ref_scores, 0.99)`, `qry_scores` for `QRY`, and the capture `capture` = fraction of bad queries (`QRY_bad == 1`) with score > `thr` and `overkill` = fraction of good queries with score > `thr` (Part 8.2).""",
     "ref_scores = None # YOUR CODE HERE\nthr = None\nqry_scores = None\ncapture = None\noverkill = None",
     "_m, _s = REF.mean(0), REF.std(0)\n_R, _Q = (REF - _m) / _s, (QRY - _m) / _s\n_DR = np.sqrt(((_R[:, None, :] - _R[None, :, :]) ** 2).sum(-1))\nnp.fill_diagonal(_DR, np.inf)\nref_scores = np.sort(_DR, axis=1)[:, 4]\nthr = np.quantile(ref_scores, 0.99)\n_DQ = np.sqrt(((_Q[:, None, :] - _R[None, :, :]) ** 2).sum(-1))\nqry_scores = np.sort(_DQ, axis=1)[:, 4]\ncapture = np.mean(qry_scores[QRY_bad == 1] > thr)\noverkill = np.mean(qry_scores[QRY_bad == 0] > thr)",
     r"""_sc = StandardScaler().fit(REF)
_nn = NearestNeighbors(n_neighbors=5).fit(_sc.transform(REF))
_rs = _nn.kneighbors()[0][:, -1]
_t = np.quantile(_rs, 0.99)
_qs = _nn.kneighbors(_sc.transform(QRY))[0][:, -1]
check_array("T10 ref_scores", ref_scores, _rs)
check("T10 thr", thr, _t)
check_array("T10 qry_scores", qry_scores, _qs)
check("T10 capture", capture, np.mean(_qs[QRY_bad == 1] > _t))
check("T10 overkill", overkill, np.mean(_qs[QRY_bad == 0] > _t))"""),
    (r"""**Task 11 (interpretation).** Answer from the lesson and your results:
- `scaling_helped`: was `acc_scaled` higher than `acc_raw`? (`True` / `False`)
- `k1_problem`: the main problem of $k=1$: `"high bias"` or `"high variance"`?
- `trees_fast_in_high_d`: are KD-trees much faster than brute force at $p = 50$? (`True` / `False`)
- `training_cost`: what does `fit` do for kNN: `"store the data"` or `"solve equations"`?
- `contrast_falls`: does the distance contrast fall from 1-D to 50-D in Task 7? (`True` / `False`)""",
     "scaling_helped = None    # YOUR CODE HERE\nk1_problem = None\ntrees_fast_in_high_d = None\ntraining_cost = None\ncontrast_falls = None",
     "scaling_helped = bool(acc_scaled > acc_raw)\nk1_problem = 'high variance'\ntrees_fast_in_high_d = False\ntraining_cost = 'store the data'\ncontrast_falls = bool(contrast[-1] < contrast[0])",
     r"""check("T11 scaling_helped", scaling_helped, True)
check("T11 k1_problem", k1_problem, "high variance")
check("T11 trees_fast_in_high_d", trees_fast_in_high_d, False)
check("T11 training_cost", training_cost, "store the data")
check("T11 contrast_falls", contrast_falls, True)"""),
]


def build(kind: str):
    head = (f"# m13 k-nearest neighbours: {kind}\n\n"
            "Data: 800 dies with three tests (`vth_mv`, `ileak_pa`, `gain`; very different scales) and a pass/fail label "
            "split 70/30 into `X_tr, y_tr` / `X_te, y_te`; a wafer map `wf` (`XY`, `val`); 50-D uniform points `U`; "
            "good reference dies `REF` and query dies `QRY` with labels `QRY_bad`. Write your code in the cells marked "
            "`# YOUR CODE HERE`, then run the check cell below it. Tasks build on each other: run them in order.")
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
