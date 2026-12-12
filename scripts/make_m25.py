"""Generate the m25 anomaly-detection notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m25.py
Idempotent: overwrites the three notebooks in modules/b3_unsupervised/m25_anomaly_detection/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m15.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b3_unsupervised" / "m25_anomaly_detection"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP_LESSON = r"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.covariance import EmpiricalCovariance, MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from dslearn.data import ws_anomaly_wafer
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m25_anomaly_detection")
use_style()
warnings.filterwarnings("ignore", category=UserWarning)
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
TYPES = ["tail", "corr", "local"]
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m25 Anomaly detection: lesson
**Question the method answers:** *"Every die on this wafer passed its WS limits. Which ones are nevertheless unlike their population, so that they are the most likely future FT fails, early-life failures or customer returns?"* That is the logic of **Part Average Testing (PAT)**: a die that is far from its own population is suspect even inside the spec. Anomaly detection gives a **score** per die ("how unusual") with **no labels**; the engineer then sets the threshold.
| Part | Content |
|---|---|
| 1 | How it thinks: no labels, contamination, three kinds of outlier (tail, correlation, local / spatial) |
| 2 | The math: z and robust z (MAD), PAT limits, Mahalanobis distance and its $\chi^2$ law, isolation forest with $c(n)$ derived, LOF, one-class SVM (m14) |
| 3 | Build it from scratch (NumPy): robust z / PAT, Mahalanobis, the isolation-forest score, an own isolation forest, LOF, a spatial nearest-neighbour residual; matched to sklearn |
| 4 | Statistics: masking and swamping, robust covariance, what `contamination` really does, evaluation with rare labels (precision@k, PR-AUC) |
| 5 | Data: scaling, logs, per-wafer normalisation (DPAT), hard fails, missing values |
| 6 | Library: `IsolationForest`, `LocalOutlierFactor`, `OneClassSVM`, `EllipticEnvelope` / `MinCovDet`, every parameter |
| 7 | Failure modes, each with a check |
| 8 | Apply to test data: a DPAT / Mahalanobis / NNR outlier screen on three wafers, threshold as an overkill vs escape trade-off, good die in bad neighbourhood |
**Prerequisites:** m03-m04 (normal distribution, quantiles), m12 (covariance, Gaussian densities), m13 (nearest neighbours), m14 (one-class SVM preview), m15-m16 (trees, random ensembles), m22 (PCA, whitening), m09 (PR curves, cost-based thresholds).
**References used in this module**
- NIST/SEMATECH e-Handbook of Statistical Methods › 1. Exploratory Data Analysis › 1.3.5.17. Detection of Outliers › p.282 (labelling vs accommodation vs identification) and p.283 (masking and swamping; z-score limited by $(n-1)/\sqrt n$; Iglewicz-Hoaglin modified z-score $0.6745(x_i - \tilde x)/\mathrm{MAD}$, label $|M_i| > 3.5$).
- NIST/SEMATECH e-Handbook › 1.3.3.14.8. Histogram Interpretation: Symmetric with Outlier › p.116 (outliers must be investigated; automatic rejection can become automatic information rejection).
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 1. Exploratory Data Analysis › Estimates of Location / Median and Robust Estimates › p.29 (in anomaly detection the outliers are the points of interest and the bulk defines "normal"); › Chapter 6 › K-Nearest Neighbors / Distance Metrics › p.260 (Mahalanobis distance = Euclidean distance between principal components, uses the covariance matrix).
- Original papers: Liu, Ting & Zhou (2008) *Isolation forest*, ICDM; Breunig et al. (2000) *LOF*, SIGMOD; Schölkopf et al. (2001) *Estimating the support of a high-dimensional distribution*; AEC-Q001 *Guidelines for Part Average Testing*.
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
**No labels.** In classification (m09-m17) we learned from dies labelled pass/fail. Here nobody tells us which dies are bad: the bad dies are rare, often new failure modes, and their label (a customer return) arrives months later. The method must learn what **normal** looks like from the bulk of the data and score how far each die is from it. The assumption, called **contamination**, is that the training wafer is mostly normal with a small, unknown share of anomalies.
**Analogy: the odd one out in a class photo.** A child twice as tall as the others is obvious (a *tail* outlier). A child of normal height and normal weight, but very heavy *for that height*, is only odd when you look at both at once (a *correlation* outlier). A child of normal height who stands in the row of the youngest is odd only compared with *the neighbours* (a *local* outlier). Each method in this module sees some of these, not all.
Our wafer (`ws_anomaly_wafer`) has all three, injected among WS-passing dies: 8 *tail* (one test 6-8 robust sigma out), 8 *corr* (vref high and iq low, each normal alone, but the vref-iq correlation is broken) and 8 *local* (a centre die with an edge-like vref: normal for the wafer, abnormal for its neighbours).
"""),
code(r"""
w = ws_anomaly_wafer(seed=0)
TESTS = w.attrs["tests"]
Xr = w[TESTS].to_numpy()
Xs = StandardScaler().fit_transform(Xr)
y = w["is_outlier"].to_numpy()
typ = w["outlier_type"].to_numpy()
print(w.shape[0], "dies;", int(w["ws_fail"].sum()), "hard WS fails;", int(y.sum()), "injected outliers:", dict(zip(*np.unique(typ[y == 1], return_counts=True))))
print(w[TESTS].describe().T[["mean", "std", "min", "max"]].round(3))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
sc = axes[0].scatter(w["x"], w["y"], c=w["vref_mv"], cmap="viridis", s=18, marker="s")
plt.colorbar(sc, ax=axes[0], label="vref_mv")
for t, mk in zip(TYPES, ["^", "s", "o"]):
    m = typ == t
    axes[0].scatter(w["x"][m], w["y"][m], facecolors="none", edgecolors="red", s=80, marker=mk, label=t)
axes[0].set(title="wafer map of vref (red = injected outliers)", aspect="equal")
axes[0].legend(fontsize=8, loc="lower left")
axes[1].scatter(w["vref_mv"][y == 0], w["iq_ua"][y == 0], s=6, color="grey", label="normal")
for t, mk in zip(TYPES, ["^", "s", "o"]):
    m = typ == t
    axes[1].scatter(w["vref_mv"][m], w["iq_ua"][m], s=40, marker=mk, label=t)
axes[1].set(title="vref vs iq: the corr outliers break the correlation", xlabel="vref_mv", ylabel="iq_ua")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math
### 2.1 z-score and why it fails as an outlier test
$z_i = (x_i - \bar x)/s$. Two problems: $\bar x$ and $s$ are themselves pulled by the outliers (an outlier inflates $s$ and hides itself: **masking**), and with $n$ points the largest possible $|z|$ is $(n-1)/\sqrt n$ (NIST › 1.3.5.17 › p.283), so in a small sample no point can reach a large z.
### 2.2 Robust z with the median and the MAD
Replace the mean by the median $\tilde x$ and the standard deviation by the **median absolute deviation**
$$\mathrm{MAD} = \operatorname{median}_i\,\lvert x_i - \tilde x\rvert.$$
For a normal distribution $\lvert X - \mu\rvert$ has median $\sigma\,\Phi^{-1}(0.75) = 0.6745\,\sigma$, so $\hat\sigma_{\text{rob}} = \mathrm{MAD}/0.6745 = 1.4826\,\mathrm{MAD}$ estimates $\sigma$ and
$$z^{\text{rob}}_i = \frac{x_i - \tilde x}{1.4826\,\mathrm{MAD}}.$$
The Iglewicz-Hoaglin **modified z-score** $M_i = 0.6745(x_i - \tilde x)/\mathrm{MAD}$ is the same number; they label $|M_i| > 3.5$ (NIST › 1.3.5.17 › p.283). Up to half of the data can be outliers before the median and the MAD break down (breakdown point 50 %, vs 0 % for mean and s).
### 2.3 PAT: part average testing (AEC-Q001)
**Static PAT** sets new limits per test from a reference population: robust mean $\pm 6$ robust sigma, with robust sigma $= (Q_3 - Q_1)/1.35$ (the IQR of a normal is $1.349\,\sigma$). **Dynamic PAT (DPAT)** recomputes the same limits per wafer or per lot, so a die is judged against *its own* wafer. A die inside the spec limits but outside the PAT limits is binned out. Six robust sigma with $n$ normal dies gives an expected false-alarm count of $n\cdot 2\Phi(-6) \approx n \cdot 2\times10^{-9}$: practically zero overkill on a well-behaved test.
### 2.4 Mahalanobis distance: one number for all tests at once
With mean $\mu$ and covariance $\Sigma$ of $p$ tests,
$$d_M^2(x) = (x - \mu)^\top\Sigma^{-1}(x - \mu).$$
**Why it catches the correlation outliers.** Diagonalise $\Sigma = V\Lambda V^\top$ (PCA, m22). Then $d_M^2 = \lVert\Lambda^{-1/2}V^\top(x - \mu)\rVert^2 = \sum_{k} u_k^2/\lambda_k$ with $u = V^\top(x-\mu)$: the squared Euclidean distance after rotating to the principal components and dividing each by its standard deviation (PSDS › Ch. 6 › Distance Metrics › p.260). A die that is ordinary along vref and along iq but sits *across* the narrow direction of the vref-iq ellipse has a large $u_k$ on a component with tiny $\lambda_k$: a large distance.
**Its distribution.** If $x \sim \mathcal N(\mu, \Sigma)$ then $z = \Lambda^{-1/2}V^\top(x-\mu) \sim \mathcal N(0, I_p)$ and $d_M^2 = \sum_k z_k^2 \sim \chi^2_p$. A threshold with false-alarm rate $\alpha$ is the quantile $\chi^2_{p,\,1-\alpha}$ (for $p = 4$, $\alpha = 0.001$: 18.47). With estimated $\mu, \Sigma$ this is approximate, and the outliers must not be allowed to inflate $\Sigma$ (robust MCD covariance, Part 4).
### 2.5 Isolation forest: anomalies are easy to isolate
Build a random tree: pick a test at random, a split value uniformly between that test's min and max in the node, and recurse until each die is alone (or a depth limit). An anomaly, sitting alone in an empty region, is separated after **few** random splits; a die in the dense core needs many. The **path length** $h(x)$ = number of edges from the root to the leaf of $x$. Average over many trees, each grown on a random subsample of $\psi$ dies (default 256): $E[h(x)]$.
**Normalising by $c(n)$.** An isolation tree on $n$ points has the same structure as a binary search tree (BST) on $n - 1$ keys: its $n$ leaves are the BST's external nodes, so $c(n)$ = the average depth of an unsuccessful search in a random BST with $n - 1$ keys. For a random BST with $m$ keys the average internal path length $I_m$ satisfies (the root has rank $k + 1$ with probability $1/m$, every other key is one level deeper)
$$I_m = (m - 1) + \frac{1}{m}\sum_{k=0}^{m-1}\left(I_k + I_{m-1-k}\right) = (m - 1) + \frac{2}{m}\sum_{k=0}^{m-1} I_k,$$
whose solution is $I_m = 2(m + 1)H_m - 4m$, with $H_m = \sum_{i=1}^{m} 1/i$ the harmonic number. A tree with $m$ internal nodes has $m + 1$ external nodes and external path length $E_m = I_m + 2m$, so the average external depth is
$$\frac{E_m}{m+1} = \frac{2(m+1)H_m - 2m}{m+1} = 2H_m - \frac{2m}{m+1}.$$
Put $m = n - 1$:
$$\boxed{\,c(n) = 2H(n-1) - \frac{2(n-1)}{n},\qquad H(i) \approx \ln i + \gamma\ (\gamma = 0.5772)\,}, \qquad c(2) = 1,\ c(1) = 0.$$
**The score.** A leaf that still holds $n_{\text{leaf}}$ dies (depth limit reached) adds $c(n_{\text{leaf}})$ to the path length (the expected depth still needed). Then
$$s(x, \psi) = 2^{-E[h(x)]/c(\psi)} \in (0, 1].$$
$E[h] \to 0$: $s \to 1$ (certainly an anomaly); $E[h] = c(\psi)$: $s = 0.5$ (an average die); $E[h] \to \psi - 1$: $s \to 0$. sklearn's `score_samples` returns $-s$ (larger = more normal).
### 2.6 Local outlier factor (LOF): density relative to the neighbours
For die $a$ with $k$ nearest neighbours $N_k(a)$:
- **k-distance** $k\text{-dist}(a)$ = distance to its $k$-th nearest neighbour;
- **reachability distance** $\text{reach}_k(a, b) = \max\{k\text{-dist}(b),\ d(a, b)\}$ (smooths the distances inside dense clumps);
- **local reachability density** $\mathrm{lrd}_k(a) = \left(\frac{1}{k}\sum_{b \in N_k(a)}\text{reach}_k(a, b)\right)^{-1}$;
- $$\mathrm{LOF}_k(a) = \frac{1}{k}\sum_{b \in N_k(a)}\frac{\mathrm{lrd}_k(b)}{\mathrm{lrd}_k(a)}.$$
$\mathrm{LOF} \approx 1$: as dense as its neighbours; $\mathrm{LOF} \gg 1$: much sparser than its neighbours. Because it compares with the *local* density, LOF finds a die that is unusual for its region even if the region itself is sparse (sklearn: `negative_outlier_factor_` $= -\mathrm{LOF}$).
### 2.7 One-class SVM (link to m14)
Map the dies with a kernel $\phi$ (RBF) and find the hyperplane that separates them from the origin with maximal margin $\rho/\lVert w\rVert$:
$$\min_{w, \xi, \rho}\ \tfrac12\lVert w\rVert^2 + \frac{1}{\nu n}\sum_i \xi_i - \rho \quad\text{s.t.}\quad w^\top\phi(x_i) \ge \rho - \xi_i,\ \xi_i \ge 0.$$
The dual is the m14 SVM dual with box $0 \le \alpha_i \le 1/(\nu n)$ and $\sum\alpha_i = 1$. **The $\nu$-property:** $\nu$ is an upper bound on the share of training dies outside the boundary and a lower bound on the share of support vectors: $\nu$ plays the role of the contamination. The decision function $f(x) = \sum_i\alpha_i K(x_i, x) - \rho$ is negative outside.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Each piece is matched to the library: robust z and PAT (by formula), Mahalanobis vs `EmpiricalCovariance.mahalanobis`, $c(n)$ vs a simulation of random BSTs, the isolation-forest score rebuilt from sklearn's own trees, an independent isolation forest of our own, LOF vs `LocalOutlierFactor`, and a spatial nearest-neighbour residual (NNR).
"""),
code(r"""
def robust_z(X):
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    return (X - med) / (1.4826 * mad)
def pat_limits(X, k=6.0):
    med = np.median(X, axis=0)
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    rs = (q3 - q1) / 1.35
    return med - k * rs, med + k * rs
Zr = robust_z(Xr)
lo, hi = pat_limits(Xr)
pat_flag = ((Xr < lo) | (Xr > hi)).any(1)
print("PAT limits (6 robust sigma):")
print(pd.DataFrame({"low": lo, "high": hi}, index=TESTS).round(3))
print("dies outside PAT:", int(pat_flag.sum()), "; by type:", {t: int(pat_flag[typ == t].sum()) for t in ["none"] + TYPES})
check_array("modified z = robust z (NIST 0.6745 form)", 0.6745 * (Xr - np.median(Xr, 0)) / np.median(np.abs(Xr - np.median(Xr, 0)), 0), Zr, tol=1e-3)
"""),
code(r"""
def mahalanobis2(X, mu, S):
    D = X - mu
    return np.einsum("ij,jk,ik->i", D, np.linalg.inv(S), D)
mu, S = Xr.mean(0), np.cov(Xr, rowvar=False, bias=True)
d2 = mahalanobis2(Xr, mu, S)
check_array("Mahalanobis matches sklearn EmpiricalCovariance", d2, EmpiricalCovariance().fit(Xr).mahalanobis(Xr), tol=1e-8)
lam, V = np.linalg.eigh(S)
U = (Xr - mu) @ V / np.sqrt(lam)
check_array("d^2 = squared length of the whitened principal components", (U ** 2).sum(1), d2, tol=1e-8)
cut = stats.chi2.ppf(0.999, df=len(TESTS))
print(f"chi2 cut (p = 4, 0.999) = {cut:.2f}; flagged:", int((d2 > cut).sum()), "; by type:", {t: int((d2 > cut)[typ == t].sum()) for t in ["none"] + TYPES})
fig, ax = new_figure("Mahalanobis d^2 of normal dies vs the chi-square(4) law", "d^2", "density")
ax.hist(d2[y == 0], bins=60, density=True, alpha=0.6, label="normal dies")
xx = np.linspace(0, 25, 300)
ax.plot(xx, stats.chi2.pdf(xx, 4), label=r"$\chi^2_4$")
ax.axvline(cut, ls="--", color="k", label="0.999 quantile")
ax.legend()
plt.show()
"""),
code(r"""
def c_n(n):
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    out[n == 2] = 1.0
    m = n > 2
    out[m] = 2.0 * (np.log(n[m] - 1.0) + np.euler_gamma) - 2.0 * (n[m] - 1.0) / n[m]
    return out
def bst_unsuccessful_depth(n, reps=4000, seed=0):
    # insert n-1 random keys into a BST, then search a new random key: depth of the external node reached
    rng = np.random.default_rng(seed)
    depths = []
    for _ in range(reps):
        keys = rng.random(n - 1)
        q = rng.random()
        lo_, hi_, d = -np.inf, np.inf, 0
        for k in keys:                  # the BST path of q only depends on the keys that fall in its current interval
            if lo_ < k < hi_:
                d += 1
                if q < k:
                    hi_ = k
                else:
                    lo_ = k
        depths.append(d)
    return np.mean(depths)
for n_ in [2, 8, 32, 256]:
    print(f"n = {n_:4d}: c(n) = {float(c_n([n_])[0]):6.3f}   simulated random-BST unsuccessful-search depth = {bst_unsuccessful_depth(n_, 2000):6.3f}")
"""),
code(r"""
iso = IsolationForest(n_estimators=100, random_state=0).fit(Xs)
psi = iso.max_samples_
Eh = np.zeros(len(Xs))
for est, feats in zip(iso.estimators_, iso.estimators_features_):
    Xf = Xs[:, feats]
    leaf = est.apply(Xf)
    depth = np.asarray(est.decision_path(Xf).sum(1)).ravel() - 1      # edges from the root to the leaf
    Eh += depth + c_n(est.tree_.n_node_samples[leaf])                  # + expected depth still needed in a non-pure leaf
Eh /= len(iso.estimators_)
s_iso = 2.0 ** (-Eh / c_n([psi])[0])
check_array("isolation score rebuilt from sklearn's trees = -score_samples", s_iso, -iso.score_samples(Xs), tol=1e-10)
print("psi =", psi, " c(psi) =", round(float(c_n([psi])[0]), 3), " E[h] of normal dies", round(Eh[y == 0].mean(), 2), "| outliers", round(Eh[y == 1].mean(), 2))
"""),
code(r"""
def grow_itree(X, rng, depth, max_depth):
    n = len(X)
    if depth >= max_depth or n <= 1:
        return ("leaf", n)
    j = int(rng.integers(X.shape[1]))
    a, b = X[:, j].min(), X[:, j].max()
    if a == b:
        return ("leaf", n)
    t = rng.uniform(a, b)
    m = X[:, j] < t
    return ("split", j, t, grow_itree(X[m], rng, depth + 1, max_depth), grow_itree(X[~m], rng, depth + 1, max_depth))
def path_length(x, node, depth=0):
    if node[0] == "leaf":
        return depth + float(c_n([node[1]])[0])
    _, j, t, L, R = node
    return path_length(x, L if x[j] < t else R, depth + 1)
def own_iforest(X, n_trees=100, psi=256, seed=0):
    rng = np.random.default_rng(seed)
    max_depth = int(np.ceil(np.log2(psi)))
    trees = [grow_itree(X[rng.choice(len(X), psi, replace=False)], rng, 0, max_depth) for _ in range(n_trees)]
    Eh_ = np.array([[path_length(x, tr) for tr in trees] for x in X]).mean(1)
    return 2.0 ** (-Eh_ / c_n([psi])[0])
s_own = own_iforest(Xs)
r_s = stats.spearmanr(s_own, s_iso).statistic
print(f"own isolation forest vs sklearn: Spearman rank correlation {r_s:.3f}; PR-AUC own {average_precision_score(y, s_own):.3f}, sklearn {average_precision_score(y, s_iso):.3f}")
check("own isolation forest ranks dies like sklearn (Spearman > 0.9)", bool(r_s > 0.9), True)
"""),
code(r"""
def lof_scratch(X, k=20):
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    dist, idx = dist[:, 1:], idx[:, 1:]               # drop the die itself
    kdist = dist[:, -1]
    reach = np.maximum(kdist[idx], dist)              # reach_k(a, b) = max(k-dist(b), d(a, b))
    lrd = 1.0 / reach.mean(1)
    return lrd[idx].mean(1) / lrd, lrd, kdist
lof, lrd, kdist = lof_scratch(Xs, 20)
sk_lof = LocalOutlierFactor(n_neighbors=20).fit(Xs)
check_array("LOF matches sklearn (-negative_outlier_factor_)", lof, -sk_lof.negative_outlier_factor_, tol=1e-8)
print("LOF of normal dies: median", round(np.median(lof[y == 0]), 3), "| outliers by type:", {t: round(float(np.median(lof[typ == t])), 2) for t in TYPES})
"""),
code(r"""
def nnr_residual(df, col, radius=2):
    # residual = reading minus the median of the dies within +-radius on the wafer grid (excluding itself)
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(df["x"], df["y"]))}
    v = df[col].to_numpy()
    res = np.zeros(len(v))
    for i, (a, b) in enumerate(zip(df["x"], df["y"])):
        nb = [pos[(a + dx, b + dy)] for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)
              if (dx or dy) and (a + dx, b + dy) in pos]
        res[i] = v[i] - np.median(v[nb])
    return res
res_v = nnr_residual(w, "vref_mv")
z_nnr = robust_z(res_v[:, None])[:, 0]
print("NNR robust z of vref: normal dies |z| 99th pct", round(np.percentile(np.abs(z_nnr[y == 0]), 99), 2),
      "| local outliers median |z|", round(float(np.median(np.abs(z_nnr[typ == "local"]))), 2))
print("global robust z of vref for the local outliers (they look normal globally):", np.round(Zr[typ == "local", 0], 2))
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
### 4.1 Masking and swamping (NIST › 1.3.5.17 › p.283)
**Masking:** several outliers inflate the mean and covariance so that none of them looks extreme. **Swamping:** the inflated estimates make normal dies look extreme. The cure is robust estimation: median/MAD in 1-D, the **Minimum Covariance Determinant** (MCD) in p-D, which estimates $\mu, \Sigma$ from the $h \approx (n + p + 1)/2$ dies whose covariance has the smallest determinant (sklearn `MinCovDet`).
"""),
code(r"""
rng = np.random.default_rng(1)
Xm = Xr.copy()
grp_bad = rng.choice(np.flatnonzero(y == 0), 60, replace=False)        # 60 extra dies from a shifted cluster (6 %)
Xm[grp_bad, 0] += 6.0
Xm[grp_bad, 1] -= 6.0
d2_emp = EmpiricalCovariance().fit(Xm).mahalanobis(Xm)
d2_mcd = MinCovDet(random_state=0).fit(Xm).mahalanobis(Xm)
for name, dd in [("empirical covariance", d2_emp), ("MCD (robust)", d2_mcd)]:
    print(f"{name:21s}: shifted cluster flagged {int((dd[grp_bad] > cut).sum())}/60, corr outliers flagged {int((dd[typ == 'corr'] > cut).sum())}/8")
"""),
md(r"""
### 4.2 What `contamination` does (and does not do)
In `IsolationForest`, `LocalOutlierFactor` and `EllipticEnvelope`, `contamination` **does not change the scores** at all: it only sets `offset_` to the quantile of the training scores so that `predict` flags that share of dies. It is a threshold, and choosing it is choosing the overkill (Part 8). `contamination="auto"` uses the paper's fixed cut ($s > 0.5$ for isolation forest, LOF $> 1.5$).
"""),
code(r"""
for c_ in ["auto", 0.01, 0.05]:
    m_ = IsolationForest(n_estimators=100, contamination=c_, random_state=0).fit(Xs)
    print(f"contamination={c_!s:5s}: identical scores {np.allclose(m_.score_samples(Xs), iso.score_samples(Xs))}, offset_ {m_.offset_:.4f}, flagged {int((m_.predict(Xs) == -1).sum())}")
"""),
md(r"""
### 4.3 Evaluating with rare labels
When labels exist (injected outliers, customer returns found later), accuracy is useless: flagging nothing is 97.6 % "accurate" here. Use ranking metrics:
- **precision@k**: $\frac1k\sum_{i \in \text{top }k} y_i$, the share of true outliers among the $k$ highest scores (k = the number of dies you can afford to scrap or send to failure analysis);
- **PR-AUC / average precision** $\mathrm{AP} = \sum_n (R_n - R_{n-1})P_n$ over the ranked list; its baseline (random scores) is the prevalence $\pi$, here $24/1009 \approx 0.024$, *not* 0.5;
- ROC-AUC is optimistic with rare positives: millions of easy true negatives inflate it (m09, m42).
"""),
code(r"""
def precision_at_k(y, s, k):
    return float(y[np.argsort(-s)[:k]].mean())
oc = OneClassSVM(nu=0.03, gamma="scale").fit(Xs)
scores = {"max |robust z| (PAT-like)": np.abs(Zr).max(1), "Mahalanobis d^2": d2, "isolation forest s": s_iso,
          "LOF (k=20)": lof, "one-class SVM": -oc.decision_function(Xs), "NNR |z| (vref, spatial)": np.abs(z_nnr)}
rows = []
for name, s_ in scores.items():
    row = {"method": name, "precision@24": precision_at_k(y, s_, 24), "PR-AUC": average_precision_score(y, s_), "ROC-AUC": roc_auc_score(y, s_)}
    for t in TYPES:
        m_ = (typ == t) | (y == 0)
        row[f"PR-AUC {t}"] = average_precision_score(y[m_], s_[m_])
    rows.append(row)
cmp = pd.DataFrame(rows)
display(cmp.round(3))
print("baseline PR-AUC (prevalence):", round(y.mean(), 3), "; one-class SVM flags", round(float((oc.predict(Xs) == -1).mean()), 3), "of the dies with nu = 0.03")
"""),
md(r"""
**Reading the table.** No method wins on every type. PAT, Mahalanobis and LOF catch the tails; only Mahalanobis and LOF catch the correlation breakers (the one-class SVM with $\nu = 0.03$ barely does: its boundary is too loose); **only the spatial NNR catches the local outliers**, because they are normal in test space and only abnormal next to their wafer neighbours. The isolation forest is weaker here because its axis-parallel random cuts rarely isolate a die that is unusual only in a *combination* of tests. That is why production outlier screens combine several rules.
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what anomaly detectors need
| Item | What to do | Why |
|---|---|---|
| Hard fails | Remove dies that fail WS limits (and opens/shorts) first | They are already rejected and would dominate the "normal" model. |
| Scale | Standardise (robust: median / MAD) for LOF, OC-SVM, isolation forest is scale-free per split but its cuts are uniform over the range | Distances and kernels mix units (PSDS › Ch. 6 › Distance Metrics › p.260). Mahalanobis is scale-invariant by construction. |
| Skew | log10 of leakage / currents | z and Mahalanobis assume a roughly normal bulk; otherwise the tail of a skewed test is flagged as outliers (NIST › 1.3.5.17 › p.283: check normality first). |
| Population | Normalise per wafer or per lot (DPAT) | Lot-to-lot shifts would make whole wafers "anomalous". |
| Spatial signature | Remove it (residual vs neighbours, NNR) before global methods, or add the residual as a feature | The radial trend is normal process variation; a local outlier hides in it. |
| Missing values | Median-impute per test or drop the test; keep a flag | All methods need complete rows. |
| Number of tests | Few, physically related tests per screen (2-10) | In very many dimensions every die is far from every other (distance concentration). |
| Labels | None needed; keep any known bad dies apart for evaluation | Mixing them into the fit lets them define 'normal'. |
"""),
code(r"""
wa, wb = ws_anomaly_wafer(seed=0), ws_anomaly_wafer(seed=1)
Xa, Xb = wa[TESTS].to_numpy(), wb[TESTS].to_numpy().copy()
Xb[:, 0] += 6.0                                  # wafer b: a lot shifted by +6 mV vref (and iq following it)
Xb[:, 1] += 3.6
Xl = np.vstack([Xa, Xb])
tail_l = np.r_[wa["outlier_type"] == "tail", wb["outlier_type"] == "tail"]
pooled = (np.abs(robust_z(Xl)) > 3.5).any(1)
per_wafer = np.r_[(np.abs(robust_z(Xa)) > 3.5).any(1), (np.abs(robust_z(Xb)) > 3.5).any(1)]
print("robust sigma of vref: pooled", round(1.4826 * np.median(np.abs(Xl[:, 0] - np.median(Xl[:, 0]))), 2), "mV; per wafer",
      round(1.4826 * np.median(np.abs(Xa[:, 0] - np.median(Xa[:, 0]))), 2), "mV")
print(f"|robust z| > 3.5 in any test: pooled limits catch {int(pooled[tail_l].sum())}/{int(tail_l.sum())} tail outliers; "
      f"per-wafer (DPAT) limits catch {int(per_wafer[tail_l].sum())}/{int(tail_l.sum())}")
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version
### 6.1 `sklearn.ensemble.IsolationForest`
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_estimators` | number of random trees | 100-300 | the score is an average; more trees = less random score; beyond 300 little changes |
| `max_samples` | dies per tree ($\psi$) | `"auto"` (= min(256, n)) | small subsamples isolate anomalies better (less masking) and are fast |
| `contamination` | share of dies `predict` flags | `"auto"` or your overkill budget | only moves the threshold, never the score |
| `max_features` | share of tests per tree | 1.0 | lower adds randomness, rarely useful with few tests |
| `bootstrap` | sample with replacement | False | as in the paper |
| `random_state` | seed | fix it | reproducible scores |
### 6.2 `sklearn.neighbors.LocalOutlierFactor`
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_neighbors` | $k$, the size of the neighbourhood | 20 (10-50) | small = noisy scores; large = local outliers merge into the bulk; $k$ must exceed the size of a small outlier clump |
| `metric` | distance | `"minkowski"` (Euclidean) on standardised data | as for kNN (m13) |
| `contamination` | threshold share | `"auto"` (LOF > 1.5) | threshold only |
| `novelty` | allow scoring new dies | False to score the training wafer; True to fit on a reference wafer and score new ones | with False there is no `predict` on new data |
### 6.3 `sklearn.svm.OneClassSVM`
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `kernel` | similarity | `"rbf"` | smooth closed boundary |
| `gamma` | kernel width (1/length-scale$^2$) | `"scale"` | too large = a boundary around every die |
| `nu` | upper bound on the training share outside / lower bound on support vectors | your expected contamination, 0.01-0.05 | the $\nu$-property (2.7) |
### 6.4 `sklearn.covariance.MinCovDet` / `EllipticEnvelope`
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `support_fraction` | share of dies used for the robust fit | None (= $(n+p+1)/2n$) | maximum robustness |
| `contamination` (EllipticEnvelope) | threshold share | your overkill budget, or use $\chi^2_{p,0.999}$ on `mahalanobis` | threshold only |
| `random_state` | seed of the FAST-MCD search | fix it | reproducible |
"""),
code(r"""
rows = []
for k_ in [5, 20, 50]:
    l_ = -LocalOutlierFactor(n_neighbors=k_).fit(Xs).negative_outlier_factor_
    rows.append({"model": f"LOF k={k_}", "PR-AUC": average_precision_score(y, l_), "precision@24": precision_at_k(y, l_, 24)})
for nt in [10, 100, 300]:
    s_ = -IsolationForest(n_estimators=nt, random_state=0).fit(Xs).score_samples(Xs)
    rows.append({"model": f"iForest n_estimators={nt}", "PR-AUC": average_precision_score(y, s_), "precision@24": precision_at_k(y, s_, 24)})
for nu_ in [0.01, 0.03, 0.1]:
    s_ = -OneClassSVM(nu=nu_, gamma="scale").fit(Xs).decision_function(Xs)
    rows.append({"model": f"OC-SVM nu={nu_}", "PR-AUC": average_precision_score(y, s_), "precision@24": precision_at_k(y, s_, 24)})
print(pd.DataFrame(rows).round(3).to_string(index=False))
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check)
1. **Masking by a non-robust fit** (4.1). *Check:* compare the empirical and the MCD Mahalanobis flags; if they differ a lot, the data contain a cluster of outliers.
2. **Non-normal bulk read as outliers.** *Check:* normal probability plot of each test before setting z / PAT limits (NIST › 1.3.5.17 › p.283); log-transform skewed tests.
3. **Wrong neighbourhood size in LOF.** *Check:* a clump of $m$ similar outliers is invisible to LOF with $k < m$ (they are each other's neighbours). Below: 15 identical-ish outliers.
4. **Global methods blind to local outliers** (Part 4 table). *Check:* a wafer map of the residual vs neighbours.
5. **Automatic rejection = automatic information rejection** (NIST › 1.3.3.14.8 › p.116). *Check:* send flagged dies to review / failure analysis, track what they are, and keep their data.
6. **Fitting on a contaminated reference.** *Check:* the share of flagged dies per wafer is stable; a wafer with 10x more flags is an excursion, not 10x more anomalies.
"""),
code(r"""
rng = np.random.default_rng(2)
clump = np.array([4.0, -4.0, 0.0, 0.0]) + rng.normal(0, 0.05, (15, 4))
Xc = np.vstack([Xs, clump])
yc = np.r_[np.zeros(len(Xs)), np.ones(15)]
for k_ in [5, 10, 20, 40]:
    l_ = -LocalOutlierFactor(n_neighbors=k_).fit(Xc).negative_outlier_factor_
    print(f"k = {k_:2d}: median LOF of the 15-die clump {np.median(l_[-15:]):5.2f}; clump dies in the top 30: {int(yc[np.argsort(-l_)[:30]].sum())}/15")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: a WS outlier screen (DPAT / Mahalanobis / NNR)
**Engineering question.** On WS-passing dies, which outlier rules should be added so that the latent-defect dies (here: the injected outliers, the proxy for future customer returns) are removed, and what does each rule cost in good dies? Protocol, all thresholds **fixed before looking at the three wafers**:
- **DPAT**: per wafer, any test outside median $\pm 6$ robust sigma (IQR/1.35);
- **Mahalanobis**: per wafer, MCD robust $d^2 > \chi^2_{4,\,0.999}$;
- **NNR**: per wafer, robust z of the vref residual vs the $5\times5$ neighbourhood, $|z| > 4$;
- **combined**: any of the three.
Each wafer is a different seed (a different lot): nothing is tuned on them.
"""),
code(r"""
def screen_wafer(wf):
    wf = wf[wf["ws_fail"] == 0].reset_index(drop=True)          # hard fails are already rejected
    X_ = wf[TESTS].to_numpy()
    lo_, hi_ = pat_limits(X_)
    f_pat = ((X_ < lo_) | (X_ > hi_)).any(1)
    f_mah = MinCovDet(random_state=0).fit(X_).mahalanobis(X_) > stats.chi2.ppf(0.999, len(TESTS))
    f_nnr = np.abs(robust_z(nnr_residual(wf, "vref_mv")[:, None])[:, 0]) > 4.0
    return wf, {"DPAT 6 sigma": f_pat, "Mahalanobis MCD": f_mah, "NNR vref": f_nnr, "combined (any)": f_pat | f_mah | f_nnr}
rows = []
pooled = {}
for seed_ in [10, 11, 12]:
    wf, flags = screen_wafer(ws_anomaly_wafer(seed=seed_))
    yy = wf["is_outlier"].to_numpy()
    for name, f in flags.items():
        rows.append({"wafer (seed)": seed_, "rule": name, "WS-pass dies": len(yy), "outliers": int(yy.sum()), "flagged": int(f.sum()),
                     "capture": f[yy == 1].mean(), "overkill (normal flagged)": int((f & (yy == 0)).sum()), "escapes": int((~f & (yy == 1)).sum())})
res = pd.DataFrame(rows)
display(res.round(3))
pool = res.groupby("rule")[["WS-pass dies", "outliers", "flagged", "overkill (normal flagged)", "escapes"]].sum()
pool["capture"] = 1 - pool["escapes"] / pool["outliers"]
print("pooled over the three wafers:")
display(pool.round(3))
"""),
md(r"""
### 8.2 The threshold is an overkill vs escape trade-off
For one score (Mahalanobis on wafer 10), every threshold gives a number of escapes (outliers kept) and overkill (normal dies scrapped). With a cost of 20 per escape (a field return) and 1 per overkill (a good die), the best threshold minimises $20\cdot\text{escapes} + \text{overkill}$. The $\chi^2$ cut is a *statistical* choice (false-alarm rate 0.1 %); the cost-optimal cut is an *economic* one; report both.
"""),
code(r"""
wf, _ = screen_wafer(ws_anomaly_wafer(seed=10))
X_ = wf[TESTS].to_numpy()
yy = wf["is_outlier"].to_numpy()
sc_ = MinCovDet(random_state=0).fit(X_).mahalanobis(X_)
th = np.unique(sc_)
esc = np.array([int(((sc_ < t) & (yy == 1)).sum()) for t in th])
ovk = np.array([int(((sc_ >= t) & (yy == 0)).sum()) for t in th])
cost = 20 * esc + ovk
best = int(np.argmin(cost))
chi_cut = stats.chi2.ppf(0.999, len(TESTS))
fig, ax = new_figure("Wafer 10, Mahalanobis (MCD): escapes and overkill vs threshold", "threshold on d^2 (flag if d^2 >= threshold)", "dies")
ax.plot(th, esc, label="escapes (outliers kept)")
ax.plot(th, ovk, label="overkill (normal dies flagged)")
ax.axvline(chi_cut, ls="--", color="k", label=r"$\chi^2_{4,0.999}$")
ax.axvline(th[best], ls=":", color="r", label="min 20 esc + ovk")
ax.set_xscale("log")
ax.set_ylim(0, 40)
ax.legend(fontsize=8)
plt.show()
print(f"chi2 cut {chi_cut:.1f}: escapes {int(((sc_ < chi_cut) & (yy == 1)).sum())}, overkill {int(((sc_ >= chi_cut) & (yy == 0)).sum())}")
print(f"cost-optimal cut {th[best]:.1f}: escapes {esc[best]}, overkill {ovk[best]}, cost {cost[best]}")
"""),
md(r"""
### 8.3 Good die in bad neighbourhood (GDBN)
A passing die surrounded by failing dies (a scratch, a particle cluster) has a higher latent-defect risk. The rule counts the failing dies among its 8 neighbours; a typical screen rejects a passing die with $\ge 3$ failing neighbours. There is no label to validate it on this synthetic wafer: in production it is validated by burn-in or customer-return history.
"""),
code(r"""
wg = ws_anomaly_wafer(seed=10)
posg = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(wg["x"], wg["y"]))}
fail = wg["ws_fail"].to_numpy()
nbad = np.array([sum(fail[posg[(a + dx, b + dy)]] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                     if (dx or dy) and (a + dx, b + dy) in posg) for a, b in zip(wg["x"], wg["y"])])
gdbn = (fail == 0) & (nbad >= 3)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(wg["x"], wg["y"], c=np.where(fail == 1, "black", "lightgrey"), s=18, marker="s")
ax.scatter(wg["x"][gdbn], wg["y"][gdbn], facecolors="none", edgecolors="red", s=60, marker="s", label="GDBN: pass with >= 3 failing neighbours")
ax.set(title="black = WS fail (scratch + random), red = GDBN rejects", aspect="equal")
ax.legend(fontsize=8, loc="lower left")
plt.show()
print("GDBN rejects:", int(gdbn.sum()), "passing dies")
"""),
md(r"""
**What the result supports.** On three unseen wafers the fixed rules behave the same way: DPAT catches the tail outliers only, robust Mahalanobis adds the correlation breakers, the spatial NNR adds the local ones, and the combination captures almost all injected outliers for a small, stated overkill. **What it does not support:** that these injected outliers are real customer returns (in production, validate the screen on dies with return or burn-in history), or that the $6\sigma$ and $\chi^2$ cuts are cost-optimal for your product (compute the escape / overkill table with your own costs, per lot).
## Summary
- Robust z: $(x - \tilde x)/(1.4826\,\mathrm{MAD})$; PAT: median $\pm 6$ robust sigma, per wafer (DPAT).
- Mahalanobis $d^2 = (x-\mu)^\top\Sigma^{-1}(x-\mu) \sim \chi^2_p$; fit $\Sigma$ robustly (MCD).
- Isolation forest $s = 2^{-E[h(x)]/c(\psi)}$, $c(n) = 2H(n-1) - 2(n-1)/n$; LOF = neighbours' density / own density; OC-SVM with $\nu$ = contamination bound.
- `contamination` is only a threshold. Evaluate with precision@k and PR-AUC against the prevalence; choose the threshold from escape and overkill costs, per lot.
- No single method sees tail, correlation and local outliers: combine rules.
Next: the assignment (`assignment.ipynb`).
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import EmpiricalCovariance
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from dslearn.data import ws_anomaly_wafer
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m25_anomaly_detection")
warnings.filterwarnings("ignore", category=UserWarning)
w = ws_anomaly_wafer(seed=4)
TESTS = w.attrs["tests"]
Xr = w[TESTS].to_numpy()
Xs = StandardScaler().fit_transform(Xr)
y = w["is_outlier"].to_numpy()
typ = w["outlier_type"].to_numpy()
"""
TASKS = [
    (r"""**Task 1 (robust z).** Compute `Zr`, the robust z-score of every die and test in `Xr`: $(x - \tilde x)/(1.4826\,\mathrm{MAD})$ per column.""",
     "Zr = None  # YOUR CODE HERE",
     "_med = np.median(Xr, 0)\nZr = (Xr - _med) / (1.4826 * np.median(np.abs(Xr - _med), 0))",
     r"""_m = np.median(Xr, 0)
check_array("T1 Zr", Zr, (Xr - _m) / (1.4826 * np.median(np.abs(Xr - _m), 0)), tol=1e-9)"""),
    (r"""**Task 2 (PAT limits).** Per test, `pat_lo` and `pat_hi` = median $\mp 6$ robust sigma with robust sigma $= (Q_3 - Q_1)/1.35$ (`np.percentile`, default interpolation). Store `pat_flag` (bool per die: any test outside) and `n_pat` (its count).""",
     "pat_lo = None  # YOUR CODE HERE\npat_hi = None\npat_flag = None\nn_pat = None",
     "_q1, _q3 = np.percentile(Xr, [25, 75], axis=0)\n_rs = (_q3 - _q1) / 1.35\npat_lo = np.median(Xr, 0) - 6 * _rs\npat_hi = np.median(Xr, 0) + 6 * _rs\npat_flag = ((Xr < pat_lo) | (Xr > pat_hi)).any(1)\nn_pat = int(pat_flag.sum())",
     r"""_q1, _q3 = np.percentile(Xr, [25, 75], axis=0)
_lo = np.median(Xr, 0) - 6 * (_q3 - _q1) / 1.35
_hi = np.median(Xr, 0) + 6 * (_q3 - _q1) / 1.35
check_array("T2 pat_lo", pat_lo, _lo, tol=1e-9)
check_array("T2 pat_hi", pat_hi, _hi, tol=1e-9)
check("T2 n_pat", n_pat, int(((Xr < _lo) | (Xr > _hi)).any(1).sum()))"""),
    (r"""**Task 3 (Mahalanobis).** Compute `d2`, the squared Mahalanobis distance of every die using the mean and the covariance with `bias=True` (divide by $n$) of `Xr`, and `n_maha`, the number of dies with `d2` above the $\chi^2_{4}$ 0.999 quantile.""",
     "d2 = None  # YOUR CODE HERE\nn_maha = None",
     "_D = Xr - Xr.mean(0)\nd2 = np.einsum('ij,jk,ik->i', _D, np.linalg.inv(np.cov(Xr, rowvar=False, bias=True)), _D)\nn_maha = int((d2 > stats.chi2.ppf(0.999, 4)).sum())",
     r"""_d2 = EmpiricalCovariance().fit(Xr).mahalanobis(Xr)
check_array("T3 d2", d2, _d2, tol=1e-8)
check("T3 n_maha", n_maha, int((_d2 > stats.chi2.ppf(0.999, 4)).sum()))"""),
    (r"""**Task 4 (c(n)).** Write `c_n(n)` for one integer `n`: 0 for $n \le 1$, 1 for $n = 2$, else $2(\ln(n-1) + \gamma) - 2(n-1)/n$ with $\gamma$ = `np.euler_gamma`.""",
     "def c_n(n):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def c_n(n):\n    if n <= 1:\n        return 0.0\n    if n == 2:\n        return 1.0\n    return 2 * (np.log(n - 1) + np.euler_gamma) - 2 * (n - 1) / n",
     r"""check_function("T4 c_n", c_n, [(1, 0.0), (2, 1.0), (256, 2 * (np.log(255) + np.euler_gamma) - 2 * 255 / 256), (10, 2 * (np.log(9) + np.euler_gamma) - 1.8)], tol=1e-9)"""),
    (r"""**Task 5 (isolation score).** Write `iso_score(Eh, psi)` $= 2^{-E[h]/c(\psi)}$. What is the score of a die whose average path length equals $c(\psi)$? Store it in `s_average`.""",
     "def iso_score(Eh, psi):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ns_average = None",
     "def iso_score(Eh, psi):\n    return 2.0 ** (-Eh / c_n(psi))\n\n\ns_average = iso_score(c_n(256), 256)",
     r"""_c = 2 * (np.log(255) + np.euler_gamma) - 2 * 255 / 256
check_function("T5 iso_score", iso_score, [((0.0, 256), 1.0), ((_c, 256), 0.5), ((2 * _c, 256), 0.25)], tol=1e-9)
check("T5 s_average", s_average, 0.5, tol=1e-9)"""),
    (r"""**Task 6 (LOF from scratch).** With `k = 20` on `Xs`, compute `lof` (one value per die) from the k-distance, the reachability distance, the lrd and the LOF formula of Part 2.6. Use `NearestNeighbors(n_neighbors=k + 1)` and drop the first neighbour (the die itself).""",
     "from sklearn.neighbors import NearestNeighbors\nlof = None  # YOUR CODE HERE",
     "from sklearn.neighbors import NearestNeighbors\n_dist, _idx = NearestNeighbors(n_neighbors=21).fit(Xs).kneighbors(Xs)\n_dist, _idx = _dist[:, 1:], _idx[:, 1:]\n_reach = np.maximum(_dist[:, -1][_idx], _dist)\n_lrd = 1 / _reach.mean(1)\nlof = _lrd[_idx].mean(1) / _lrd",
     r"""check_array("T6 lof", lof, -LocalOutlierFactor(n_neighbors=20).fit(Xs).negative_outlier_factor_, tol=1e-8)"""),
    (r"""**Task 7 (evaluation).** Write `precision_at_k(y, s, k)` (share of true outliers among the `k` highest scores). Store `p24_maha = precision_at_k(y, d2, 24)` and `ap_maha`, the average precision (PR-AUC) of `d2`.""",
     "def precision_at_k(y, s, k):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\np24_maha = None\nap_maha = None",
     "def precision_at_k(y, s, k):\n    return float(y[np.argsort(-s)[:k]].mean())\n\n\np24_maha = precision_at_k(y, d2, 24)\nap_maha = average_precision_score(y, d2)",
     r"""_d2 = EmpiricalCovariance().fit(Xr).mahalanobis(Xr)
check_function("T7 precision_at_k", precision_at_k, [((np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.8, 0.2]), 2), 0.5), ((np.array([1, 0, 0]), np.array([3.0, 1.0, 2.0]), 1), 1.0)])
check("T7 p24_maha", p24_maha, float(y[np.argsort(-_d2)[:24]].mean()), tol=1e-9)
check("T7 ap_maha", ap_maha, average_precision_score(y, _d2), tol=1e-9)"""),
    (r"""**Task 8 (spatial NNR).** For every die compute `res`, its `vref_mv` minus the median `vref_mv` of the dies within $\pm 2$ grid steps in x and y (excluding itself; only dies that exist on the wafer). Then `z_nnr` = robust z of `res` (1.4826 MAD) and `n_local_caught` = number of `"local"` outliers with `abs(z_nnr) > 4`.""",
     "res = None  # YOUR CODE HERE\nz_nnr = None\nn_local_caught = None",
     "_pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(w['x'], w['y']))}\n_v = w['vref_mv'].to_numpy()\nres = np.array([_v[i] - np.median(_v[[_pos[(a + dx, b + dy)] for dx in range(-2, 3) for dy in range(-2, 3) if (dx or dy) and (a + dx, b + dy) in _pos]]) for i, (a, b) in enumerate(zip(w['x'], w['y']))])\nz_nnr = (res - np.median(res)) / (1.4826 * np.median(np.abs(res - np.median(res))))\nn_local_caught = int((np.abs(z_nnr[typ == 'local']) > 4).sum())",
     r"""_pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(w["x"], w["y"]))}
_v = w["vref_mv"].to_numpy()
_r = np.zeros(len(_v))
for _i, (_a, _b) in enumerate(zip(w["x"], w["y"])):
    _nb = [_pos[(_a + dx, _b + dy)] for dx in range(-2, 3) for dy in range(-2, 3) if (dx or dy) and (_a + dx, _b + dy) in _pos]
    _r[_i] = _v[_i] - np.median(_v[_nb])
_z = (_r - np.median(_r)) / (1.4826 * np.median(np.abs(_r - np.median(_r))))
check_array("T8 res", res, _r, tol=1e-9)
check("T8 n_local_caught", n_local_caught, int((np.abs(_z[typ == "local"]) > 4).sum()))
check("T8 NNR catches most local outliers", bool(n_local_caught >= 6), True)"""),
    (r"""**Task 9 (threshold from costs).** Among WS-passing dies only (`w["ws_fail"] == 0`), for every candidate threshold `t` in `np.unique(d2_pass)` (flag if `d2_pass >= t`) compute escapes (outliers not flagged) and overkill (normal dies flagged). Store `t_best`, the threshold minimising `20 * escapes + overkill` (the first one if tied), and `cost_best`.""",
     "t_best = None  # YOUR CODE HERE\ncost_best = None",
     "_m = (w['ws_fail'] == 0).to_numpy()\nd2_pass, y_pass = d2[_m], y[_m]\n_th = np.unique(d2_pass)\n_cost = np.array([20 * int(((d2_pass < t) & (y_pass == 1)).sum()) + int(((d2_pass >= t) & (y_pass == 0)).sum()) for t in _th])\nt_best = _th[int(np.argmin(_cost))]\ncost_best = int(_cost.min())",
     r"""_m = (w["ws_fail"] == 0).to_numpy()
_s, _y = EmpiricalCovariance().fit(Xr).mahalanobis(Xr)[_m], y[_m]
_th = np.unique(_s)
_c = np.array([20 * int(((_s < t) & (_y == 1)).sum()) + int(((_s >= t) & (_y == 0)).sum()) for t in _th])
check("T9 t_best", t_best, _th[int(np.argmin(_c))], tol=1e-8)
check("T9 cost_best", cost_best, int(_c.min()))"""),
    (r"""**Task 10 (interpretation).** Answer with `True` / `False`:
- `contamination_changes_scores`: does `contamination` change the isolation-forest scores?
- `pat_catches_corr`: does univariate PAT catch a die whose tests are each within 2.5 sigma but break their correlation?
- `pr_baseline_half`: is the PR-AUC of random scores 0.5?
- `mad_robust`: is the MAD-based sigma less affected by a few outliers than the standard deviation?""",
     "contamination_changes_scores = None  # YOUR CODE HERE\npat_catches_corr = None\npr_baseline_half = None\nmad_robust = None",
     "contamination_changes_scores = False\npat_catches_corr = False\npr_baseline_half = False\nmad_robust = True",
     r"""check("T10 contamination_changes_scores", contamination_changes_scores, False)
check("T10 pat_catches_corr", pat_catches_corr, False)
check("T10 pr_baseline_half", pr_baseline_half, False)
check("T10 mad_robust", mad_robust, True)"""),
]
def build(kind: str):
    head = (f"# m25 Anomaly detection: {kind}\n\n"
            "Data: one wafer of WS parametrics (`w`, `ws_anomaly_wafer(seed=4)`), tests "
            + ", ".join(f"`{t}`" for t in ["vref_mv", "iq_ua", "log10_ileak", "vos_uv"])
            + " in `Xr` (raw) and `Xs` (standardised), with injected outliers `y` (1 = outlier) of type `typ` "
            "(tail / corr / local). Write your code in the cells marked `# YOUR CODE HERE`, then run the check "
            "cell below it. Tasks build on each other: run them in order.")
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
