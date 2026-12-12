"""Generate the m18 k-means notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m18.py
Idempotent: overwrites the three notebooks in modules/b3_unsupervised/m18_kmeans/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m15.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b3_unsupervised" / "m18_kmeans"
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
from sklearn.cluster import KMeans, MiniBatchKMeans, kmeans_plusplus
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_samples, silhouette_score, adjusted_rand_score
from dslearn.data import site_clusters
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m18_kmeans")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
FEATS = ["vos_uv", "idd_ma"]
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m18 k-means: lesson
**Question the model answers:** *"If I forget every label (site, lot, bin), into which $k$ compact groups do these dies fall?"* k-means is the first **unsupervised** model of the course: there is no target $y$. It looks only at the measurements and returns $k$ group centres (centroids) and, for each die, the group it belongs to.
In test engineering the groups are often physical causes you did not log or did not suspect: tester sites with an offset, two probe cards, a split lot, a wafer-edge population. k-means is the quickest way to ask *"is this one population or several?"*.
| Part | Content |
|---|---|
| 1 | How it thinks: centroids, nearest-centroid regions (Voronoi cells) |
| 2 | The math: within-cluster SSE, Lloyd's assign / update steps, proof that the SSE never increases, k-means++ |
| 3 | Build it from scratch in NumPy: Lloyd, k-means++ (same random draws as sklearn), silhouette; matched to sklearn |
| 4 | Statistics: choosing $k$ (elbow, silhouette, gap statistic), assumptions, stability |
| 5 | Data: scaling, outliers, missing values, categories, many dimensions |
| 6 | Library: `KMeans` (every parameter), `MiniBatchKMeans` |
| 7 | Failure modes, each with a check: no scaling, elongated clusters, unequal sizes, local minima |
| 8 | Apply to test data: find hidden tester-site offsets from FT parametrics alone, then read the centroids in mV / mA |
**Prerequisites:** m01 (vectors, norms, distances), m02 (derivative of a quadratic), m04 (mean as least-squares estimate), m13 (distance-based models, scaling).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 7. Unsupervised Learning › K-Means Clustering › p.312 (within-cluster sum of squares; normalise the variables first); › K-Means Clustering / K-Means Algorithm › p.316 (assign to the nearest mean, recompute the means, repeat; several random starts, keep the lowest within-cluster SS; sklearn `n_init`, `max_iter`).
- Practical Statistics for Data Scientists › Chapter 7 › Model-Based Clustering / Selecting the Number of Clusters › p.333-334 (the elbow plot as a way to choose the number of clusters; compared with BIC in m19).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Imagine dropping $k$ pins on the scatter plot of the dies. Every die walks to its nearest pin. Then every pin moves to the **centre of gravity** of the dies that came to it. Repeat until the pins stop moving. The pins are the **centroids** $\mu_1,\dots,\mu_k$; the region of the plane that is closer to $\mu_j$ than to any other centroid is the **Voronoi cell** of cluster $j$. Its borders are straight lines (the perpendicular bisectors between two centroids), so k-means always cuts the space into convex polygons.
The data of this module: `site_clusters`, FT readings of offset voltage `vos_uv` (µV) and supply current `idd_ma` (mA) on a 4-site tester. Each site adds a small offset to both readings. We hide the site column and ask k-means to find the sites.
"""),
code(r"""
df = site_clusters(n=1200, n_sites=4, seed=0)
display(df.head())
print(df.attrs["truth"])
Xraw = df[FEATS].to_numpy()
scaler = StandardScaler().fit(Xraw)
X = scaler.transform(Xraw)                                  # z-scores: Part 5 explains why
km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
gx, gy = np.meshgrid(np.linspace(X[:, 0].min() - .3, X[:, 0].max() + .3, 300), np.linspace(X[:, 1].min() - .3, X[:, 1].max() + .3, 300))
cell = km.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].scatter(Xraw[:, 0], Xraw[:, 1], s=5, c="grey", alpha=0.6)
axes[0].set(xlabel="vos (uV)", ylabel="idd (mA)", title="what k-means sees: no labels")
axes[1].contourf(gx, gy, cell, levels=np.arange(-0.5, 4.5), cmap="Pastel1", alpha=0.7)
axes[1].scatter(X[:, 0], X[:, 1], s=5, c=km.labels_, cmap="Set1", vmin=0, vmax=8)
axes[1].scatter(*km.cluster_centers_.T, marker="X", s=220, c="k", label="centroids")
axes[1].set(xlabel="vos (z-score)", ylabel="idd (z-score)", title="k = 4: Voronoi cells and centroids")
axes[1].legend()
plt.tight_layout()
plt.show()
print(pd.crosstab(df["site"], km.labels_, rownames=["true site"], colnames=["k-means cluster"]))
"""),
md(r"""
**Key idea to keep:** k-means only knows **distances**. A die belongs to the centroid it is closest to, and a centroid is the mean of its dies. Everything else (why scaling matters, why clusters come out round and of similar width, why outliers drag a centroid) follows from those two sentences. The cluster numbers are arbitrary: cluster 2 is not "site 2", which is why we compare with a cross-table (and later the adjusted Rand index), never with equality.
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
**Notation.** Dies $x_1, \dots, x_n \in \mathbb{R}^d$ (here $d = 2$). An assignment $c(i) \in \{1, \dots, k\}$ and centroids $\mu_1, \dots, \mu_k \in \mathbb{R}^d$. $C_j = \{i : c(i) = j\}$ and $n_j = |C_j|$.
### 2.1 The objective: within-cluster sum of squares
$$J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2 = \sum_{j=1}^{k}\sum_{i \in C_j}\lVert x_i - \mu_j\rVert^2 .$$
This is the **within-cluster SSE** (PSDS › Ch. 7 › K-Means Clustering › p.312 calls it the within-cluster sum of squares; sklearn calls it `inertia_`). Minimising $J$ over both $c$ and $\mu$ exactly is NP-hard, so we alternate between the two easy sub-problems.
### 2.2 Assign step: best $c$ for fixed $\mu$
For fixed centroids, $J$ is a sum of independent terms, one per die. Each term is smallest when the die picks the nearest centroid:
$$c(i) \leftarrow \arg\min_{j}\ \lVert x_i - \mu_j\rVert^2 .$$
Expanding $\lVert x - \mu_j\rVert^2 = \lVert x\rVert^2 - 2x^\top\mu_j + \lVert\mu_j\rVert^2$, the border between cells $j$ and $l$ is where the two are equal: $2x^\top(\mu_l - \mu_j) = \lVert\mu_l\rVert^2 - \lVert\mu_j\rVert^2$, a **straight line** (a hyperplane). That is why the cells are convex polygons.
### 2.3 Update step: best $\mu$ for fixed $c$
For fixed assignments, cluster $j$ contributes $f(\mu_j) = \sum_{i \in C_j}\lVert x_i - \mu_j\rVert^2$. Set the gradient (m02) to zero:
$$\nabla_{\mu_j} f = -2\sum_{i \in C_j}(x_i - \mu_j) = 0 \quad\Longrightarrow\quad \mu_j \leftarrow \frac{1}{n_j}\sum_{i \in C_j} x_i .$$
$f$ is a convex quadratic (its Hessian is $2n_j I$, positive definite), so the mean is the unique minimum. It is the same result as m04: the sample mean is the least-squares estimate of a location. A useful identity (add and subtract $\bar x_j$):
$$\sum_{i \in C_j}\lVert x_i - m\rVert^2 = \sum_{i \in C_j}\lVert x_i - \bar x_j\rVert^2 + n_j\lVert \bar x_j - m\rVert^2 \ \ge\ \sum_{i \in C_j}\lVert x_i - \bar x_j\rVert^2 ,$$
so any point $m$ other than the mean costs exactly $n_j\lVert\bar x_j - m\rVert^2$ more.
### 2.4 Proof that Lloyd's algorithm never increases $J$, and stops
Write one iteration as $(c^{(t)}, \mu^{(t)}) \to (c^{(t+1)}, \mu^{(t)}) \to (c^{(t+1)}, \mu^{(t+1)})$.
1. Assign step: each die moves to its nearest centroid, so each term can only shrink: $J(c^{(t+1)}, \mu^{(t)}) \le J(c^{(t)}, \mu^{(t)})$.
2. Update step: each centroid moves to the minimiser of its own cluster's SSE (2.3): $J(c^{(t+1)}, \mu^{(t+1)}) \le J(c^{(t+1)}, \mu^{(t)})$.
Chaining: $J^{(t+1)} \le J^{(t)}$. $J \ge 0$ is bounded below, so the sequence converges. Moreover there are only finitely many assignments ($k^n$), and because $J$ strictly decreases whenever the assignment changes (with a fixed tie rule), no assignment can repeat: **the algorithm stops after a finite number of iterations**, when the assignment no longer changes. It stops at a **local** minimum, not necessarily the global one: this is coordinate descent (m05) on a non-convex problem. The cure is several starts (`n_init`) and a good start (k-means++).
**Cost.** One iteration computes $n \times k$ distances in $d$ dimensions: $O(nkd)$. Linear in $n$, which is why k-means scales to millions of dies.
### 2.5 k-means++ initialisation
Random starting centroids can put two pins in one cluster and none in another. **k-means++** (Arthur & Vassilvitskii 2007) spreads them out:
1. pick the first centroid uniformly at random among the dies;
2. for every die compute $D(x_i)^2$, the squared distance to the nearest centroid already chosen;
3. pick the next centroid with probability $\;P(x_i) = \dfrac{D(x_i)^2}{\sum_l D(x_l)^2}$ (the "$D^2$ sampling": far-away dies are likely);
4. repeat 2-3 until $k$ centroids exist.
Guarantee: the expected SSE of the k-means++ start is at most $8(\ln k + 2)$ times the optimal SSE. sklearn adds a **greedy** refinement: at each step it draws $2 + \lfloor\ln k\rfloor$ candidates by $D^2$ sampling and keeps the one that lowers the total $\sum_i D(x_i)^2$ most.
"""),
code(r"""
rng = np.random.default_rng(3)
C = X[rng.choice(len(X), 4, replace=False)]
J_hist = []
for t in range(6):
    d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1)
    lab = d2.argmin(1)
    J_assign = d2[np.arange(len(X)), lab].sum()
    C = np.array([X[lab == j].mean(0) for j in range(4)])
    J_update = ((X - C[lab]) ** 2).sum()
    J_hist += [J_assign, J_update]
    print(f"iteration {t + 1}: J after assign {J_assign:9.3f}   J after update {J_update:9.3f}")
print("never increases:", bool(np.all(np.diff(J_hist) <= 1e-9)))
m = np.array([0.3, -0.2])
Cj = X[lab == 0]
lhs = ((Cj - m) ** 2).sum()
rhs = ((Cj - Cj.mean(0)) ** 2).sum() + len(Cj) * ((Cj.mean(0) - m) ** 2).sum()
print(f"identity check of 2.3: {lhs:.6f} = {rhs:.6f}")
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Three pieces, each matched to sklearn:
1. `lloyd(X, C0)`: assign / update until the labels stop changing. Given the same starting centroids, `KMeans(init=C0, n_init=1, algorithm="lloyd", tol=0)` must give the same centroids, labels and SSE.
2. `kmeanspp(X, k, seed)`: sklearn's greedy k-means++ with the same random-number calls (`np.random.RandomState(seed)`), so it picks the **same dies** as `sklearn.cluster.kmeans_plusplus`.
3. `silhouette(X, labels)`: the per-die silhouette of Part 4, matched to `silhouette_samples`.
"""),
code(r"""
def assign(X, C):
    d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return d2.argmin(1)
def update(X, labels, k):
    return np.array([X[labels == j].mean(0) for j in range(k)])
def sse(X, labels, C):
    return float(((X - C[labels]) ** 2).sum())
def lloyd(X, C0, max_iter=300):
    C = np.array(C0, dtype=float)
    labels = assign(X, C)
    for it in range(1, max_iter + 1):
        C = update(X, labels, len(C))
        new = assign(X, C)
        if np.array_equal(new, labels):
            break
        labels = new
    return C, labels, it
C0 = X[np.random.default_rng(1).choice(len(X), 4, replace=False)]
C_ours, lab_ours, n_it = lloyd(X, C0)
sk = KMeans(n_clusters=4, init=C0, n_init=1, algorithm="lloyd", tol=0, max_iter=300).fit(X)
print(f"ours: {n_it} iterations, SSE {sse(X, lab_ours, C_ours):.6f};  sklearn: {sk.n_iter_} iterations, inertia_ {sk.inertia_:.6f}")
print("same centroids:", np.allclose(C_ours, sk.cluster_centers_), "  same labels:", np.array_equal(lab_ours, sk.labels_))
"""),
code(r"""
def kmeanspp(X, k, seed=0):
    rs = np.random.RandomState(seed)                      # the legacy generator sklearn uses for random_state=int
    n = len(X)
    n_trials = 2 + int(np.log(k))
    idx = [rs.choice(n, p=np.full(n, 1.0 / n))]
    closest = ((X - X[idx[0]]) ** 2).sum(1)              # D(x)^2 to the nearest chosen centroid
    pot = closest.sum()
    for _ in range(1, k):
        r = rs.uniform(size=n_trials) * pot              # D^2 sampling through the cumulative sum
        cand = np.clip(np.searchsorted(np.cumsum(closest), r), None, n - 1)
        d_c = np.minimum(closest, ((X[None, :, :] - X[cand][:, None, :]) ** 2).sum(-1))
        pots = d_c.sum(1)
        b = int(np.argmin(pots))                           # greedy: keep the candidate that lowers the potential most
        idx.append(int(cand[b]))
        closest, pot = d_c[b], pots[b]
    return X[idx], np.array(idx)
for seed in [0, 1, 2]:
    C_pp, i_pp = kmeanspp(X, 4, seed)
    C_sk, i_sk = kmeans_plusplus(X, 4, random_state=seed)
    print(f"seed {seed}: our dies {i_pp}, sklearn dies {i_sk}, same: {np.array_equal(i_pp, i_sk)}")
"""),
code(r"""
def silhouette(X, labels):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    ks = np.unique(labels)
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        n_own = own.sum()
        if n_own == 1:
            continue                                       # convention: s = 0 for a single-die cluster
        a = D[i, own].sum() / (n_own - 1)                  # mean distance to the other dies of my cluster
        b = min(D[i, labels == j].mean() for j in ks if j != labels[i])   # nearest other cluster
        s[i] = (b - a) / max(a, b)
    return s
s_ours = silhouette(X, km.labels_)
print("max |s ours - silhouette_samples| =", np.abs(s_ours - silhouette_samples(X, km.labels_)).max())
print(f"mean silhouette {s_ours.mean():.4f} vs silhouette_score {silhouette_score(X, km.labels_):.4f}")
"""),
md(r"""
The from-scratch versions reproduce sklearn: identical centroids, labels and SSE for the same start; the same k-means++ dies for the same seed; the same silhouette for every die. From now on we use sklearn.
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 What k-means implicitly assumes
| # | Assumption | In words | If it is wrong |
|---|---|---|---|
| K1 | Spherical clusters | every cluster is a round blob (same spread in every direction) | elongated clusters are cut across (7.2) |
| K2 | Similar spread | all clusters have about the same width | a wide cluster loses its edge dies to a tight neighbour |
| K3 | Similar size | not stated, but SSE favours splitting big clusters | a small population is swallowed (7.3) |
| K4 | Meaningful Euclidean distance | the axes are in comparable units | the column with the largest variance decides alone (Part 5) |
| K5 | Every die belongs to one cluster | hard assignment, no "unsure" | borderline dies are forced into a group; m19 gives probabilities |
In m19 we will see that k-means is the limit of a Gaussian mixture with equal, spherical, vanishing covariances: K1 and K2 are exactly those assumptions.
### 4.2 Choosing $k$: the elbow
$J$ always falls when $k$ grows ($J = 0$ when $k = n$), so the minimum SSE cannot pick $k$. The **elbow** plot (PSDS › Ch. 7 › Selecting the Number of Clusters › p.333-334) shows $J_k$ against $k$: the curve falls steeply while each new centroid splits a real group, then flattens. The bend is the candidate $k$. It is a judgement call, not a test.
### 4.3 The silhouette
For die $i$ with cluster $A$:
$$a(i) = \frac{1}{|A| - 1}\sum_{l \in A,\ l \ne i} \lVert x_i - x_l\rVert,\qquad b(i) = \min_{B \ne A}\frac{1}{|B|}\sum_{l \in B}\lVert x_i - x_l\rVert,\qquad s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1].$$
$s \approx 1$: the die sits deep inside its cluster; $s \approx 0$: on the border; $s < 0$: closer to another cluster than to its own (probably misassigned). The mean silhouette is a score for $k$: pick the $k$ with the largest mean. It is undefined for $k = 1$. Rule of thumb: above 0.5 a clear structure, below 0.25 no real structure.
### 4.4 The gap statistic
Compare $\log J_k$ with what you would get from **structureless** data that fills the same box (Tibshirani, Walther & Hastie 2001). Draw $B$ reference data sets uniformly in the bounding box of the data, cluster each, and define
$$\text{Gap}(k) = \frac{1}{B}\sum_{b=1}^{B}\log J_k^{*(b)} - \log J_k,\qquad s_k = \text{sd}_b\big(\log J_k^{*(b)}\big)\sqrt{1 + 1/B}.$$
Choose the **smallest** $k$ with $\text{Gap}(k) \ge \text{Gap}(k+1) - s_{k+1}$. Unlike the silhouette it can answer $k = 1$ ("no clusters"), which is often the honest answer for parametric test data.
"""),
code(r"""
ks = range(1, 9)
inert, sil = [], []
for k in ks:
    m_ = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    inert.append(m_.inertia_)
    sil.append(silhouette_score(X, m_.labels_) if k > 1 else np.nan)
def gap_statistic(X, ks, B=10, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = X.min(0), X.max(0)
    out = []
    for k in ks:
        logW = np.log(KMeans(n_clusters=k, n_init=5, random_state=0).fit(X).inertia_)
        ref = [np.log(KMeans(n_clusters=k, n_init=5, random_state=0).fit(rng.uniform(lo, hi, X.shape)).inertia_) for _ in range(B)]
        out.append((np.mean(ref) - logW, np.std(ref) * np.sqrt(1 + 1 / B)))
    return np.array(out)
G = gap_statistic(X, ks)
k_gap = next(k for i, k in enumerate(list(ks)[:-1]) if G[i, 0] >= G[i + 1, 0] - G[i + 1, 1])
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(ks, inert, "o-")
axes[0].set(title="elbow: SSE (inertia) vs k", xlabel="k", ylabel="within-cluster SSE")
axes[1].plot(ks, sil, "o-", color="C1")
axes[1].set(title="mean silhouette vs k", xlabel="k", ylabel="mean s")
axes[2].errorbar(ks, G[:, 0], yerr=G[:, 1], fmt="o-", color="C2")
axes[2].set(title=f"gap statistic (chosen k = {k_gap})", xlabel="k", ylabel="Gap(k)")
plt.tight_layout()
plt.show()
print("silhouette picks k =", int(np.nanargmax(sil)) + 1, "; gap picks k =", k_gap)
"""),
md(r"""
### 4.5 Is the clustering stable?
A clustering is a statistic of the sample. Refit on bootstrap resamples and compare each partition with the full-data one using the **adjusted Rand index** (ARI: 1 = identical partition up to renaming, 0 = chance agreement). Stable structure gives ARI near 1 for every resample; a $k$ that carves a single blob gives ARI that jumps around.
"""),
code(r"""
rng = np.random.default_rng(0)
for k in [2, 4, 6]:
    ref = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    aris = []
    for b in range(20):
        idx = rng.integers(0, len(X), len(X))
        mb = KMeans(n_clusters=k, n_init=10, random_state=b).fit(X[idx])
        aris.append(adjusted_rand_score(ref.labels_, mb.predict(X)))
    print(f"k = {k}: bootstrap ARI mean {np.mean(aris):.3f}, min {np.min(aris):.3f}")
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what k-means needs
### 5.1 Scaling decides the answer
Distances add squared differences of every column: $\lVert x - \mu\rVert^2 = \sum_j (x_j - \mu_j)^2$. A column measured in µA with an sd of 200 contributes millions; a column in mA with an sd of 0.1 contributes hundredths. **Without scaling, k-means clusters the column with the largest variance and ignores the rest** (PSDS › Ch. 7 › K-Means Clustering › p.312 recommends standardising). Here `iq_ua` has no site structure at all but a huge spread.
Options: z-scores (`StandardScaler`, default); robust z-scores (median / IQR, `RobustScaler`) when tester outliers are present; or engineering units divided by the spec window (each test expressed as a fraction of its limit range), which keeps a physical meaning.
### 5.2 Outliers drag centroids
A centroid is a mean, so one die at 50 sd pulls it far. Remove or clip gross outliers first (m25), or use a robust alternative (k-medoids). A few contact-fail readings (open = rail value) can even become their own cluster.
### 5.3 Missing values and categories
`KMeans` refuses NaN: impute (median per test) or drop the die, and remember stop-on-fail holes are not random. Categorical columns (tester id, probe card) have no meaningful mean: do not one-hot them into k-means; cluster the parametrics and then cross-tabulate the clusters against the category (Part 8).
### 5.4 Many dimensions
With hundreds of tests, distances between all dies become similar (concentration of distance) and noise tests dilute the signal. Select the tests you care about, or cluster on the first principal components (m22).
"""),
code(r"""
X3 = df[["vos_uv", "idd_ma", "iq_ua"]].to_numpy()
for name, A in [("raw units", X3), ("z-scores", StandardScaler().fit_transform(X3))]:
    lab = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(A)
    print(f"{name:10s}: ARI with the true sites = {adjusted_rand_score(df['site'], lab):.3f}")
print("variance per column (raw):", X3.var(0).round(4))
Xo = X.copy()
Xo[:5] = [12.0, 12.0]                                     # five rail-value contact fails
mo = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Xo)
print("with 5 extreme dies, cluster sizes:", np.bincount(mo.labels_), "-> the outliers take a whole cluster")
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: scikit-learn
### 6.1 `sklearn.cluster.KMeans` (sklearn 1.9)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_clusters` | the number of groups $k$ | from the elbow, silhouette and gap (Part 4) **and** from physics (number of sites, cards, splits) | the algorithm cannot choose $k$ for you |
| `init` | how the starting centroids are chosen: `"k-means++"`, `"random"` (k random dies) or an array | `"k-means++"` | spreads the starts out; fewer bad local minima (2.5) |
| `n_init` | how many independent starts; the one with the lowest SSE is kept | `10` (or `"auto"`: 1 start with k-means++) | PSDS p.316: several starts protect against a bad local minimum; cheap |
| `max_iter` | maximum Lloyd iterations per start | `300` (default) | well-separated data converges in 5-20 iterations; if it hits 300, check scaling |
| `tol` | stop when the centroids move less than this (relative to the data variance) | `1e-4` (default) | `0` runs until the labels stop changing (exact, used in Part 3) |
| `algorithm` | `"lloyd"` (Part 3) or `"elkan"` (same result, uses the triangle inequality to skip distances) | `"lloyd"` | elkan only pays off for well-separated, low-dimensional data and uses more memory |
| `random_state` | seed of the starts | `0` | reproducible clusters |
| `copy_x` | work on a copy of X | `True` | avoids modifying your data |
Fitted attributes: `cluster_centers_` ($\mu_j$, in the **scaled** units: use `scaler.inverse_transform` to read them in mV / mA), `labels_`, `inertia_` ($J$), `n_iter_`. Methods: `predict` (nearest centroid for new dies), `transform` (distance to every centroid: a useful feature), `score` ($-J$ on new data).
### 6.2 `MiniBatchKMeans`
Updates the centroids from random batches of `batch_size` dies (e.g. 1024): much faster for millions of dies (a full product's STDF history), with a slightly higher SSE. Same `n_clusters`, `init`, `n_init`, `random_state`; recommended `batch_size=1024` to `4096`.
"""),
code(r"""
full_ = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
mini_ = MiniBatchKMeans(n_clusters=4, batch_size=256, n_init=10, random_state=0).fit(X)
print(f"KMeans SSE {full_.inertia_:.3f} ({full_.n_iter_} iterations);  MiniBatchKMeans SSE {mini_.inertia_:.3f}")
print("agreement (ARI) between the two:", round(adjusted_rand_score(full_.labels_, mini_.labels_), 4))
for init in ["random", "k-means++"]:
    J1 = [KMeans(n_clusters=4, init=init, n_init=1, random_state=s).fit(X).inertia_ for s in range(30)]
    print(f"init={init:10s}, n_init=1, 30 seeds: SSE min {min(J1):.2f}, max {max(J1):.2f}, share at the best {np.mean(np.isclose(J1, min(J1), rtol=1e-6)):.2f}")
print("centroids back in engineering units (vos uV, idd mA):")
print(scaler.inverse_transform(full_.cluster_centers_).round(3))
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| No scaling | clusters are slices along one test | compare column variances; refit on z-scores (Part 5.1) |
| Elongated / correlated clusters | a clean diagonal population is cut in two | plot the clusters; compare with a full-covariance GMM (m19) (7.1) |
| Unequal sizes or widths | the small population is merged or the wide one is split | cluster sizes vs physical expectation; silhouette per cluster (7.2) |
| Bad local minimum | SSE differs between seeds | many seeds with `n_init=1`; keep `n_init >= 10` (Part 6) |
| Forcing structure | $k$ clusters found in one blob | gap statistic picks $k = 1$; bootstrap ARI low (Part 4) |
| Outliers | one tiny cluster of extreme dies | cluster sizes; robust scaling, remove gross outliers |
### 7.1 Elongated clusters
"""),
code(r"""
rng = np.random.default_rng(5)
A = rng.normal(size=(400, 2)) @ np.array([[3.0, 0.0], [0.0, 0.3]])
Bm = A + np.array([0.0, 2.0])
Xe = np.r_[A, Bm]
ye = np.r_[np.zeros(400), np.ones(400)]
le = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xe)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].scatter(*Xe.T, c=ye, cmap="coolwarm", s=5)
axes[0].set(title="truth: two long parallel populations")
axes[1].scatter(*Xe.T, c=le, cmap="coolwarm", s=5)
axes[1].set(title=f"k-means k=2: ARI = {adjusted_rand_score(ye, le):.2f} (cut across)")
plt.tight_layout()
plt.show()
"""),
md(r"""
### 7.2 Unequal sizes and widths
"""),
code(r"""
rng = np.random.default_rng(6)
Xu = np.r_[rng.normal(0, 1.0, (900, 2)), rng.normal([3.0, 0.0], 0.3, (60, 2))]
yu = np.r_[np.zeros(900), np.ones(60)]
lu = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xu)
print("true sizes 900 / 60; k-means sizes", np.bincount(lu), f"; ARI {adjusted_rand_score(yu, lu):.2f}")
print("the big wide cluster gives its right edge to the small one: SSE prefers equal-width cells")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: hidden tester-site offsets
**Engineering question.** A product's FT `vos` and `idd` distributions look wider than the characterisation data. Is it one population, or several groups that a hidden factor (tester site, contactor, handler lane) shifts? Protocol:
1. take the dies of one test program run, scale the readings, **do not** look at the site column;
2. choose $k$ from the elbow, silhouette and gap;
3. cluster, then cross-tabulate the clusters against site, lot and handler to name the cause;
4. read the centroids back in µV / mA: the offset between groups is the size of the site-to-site correlation error, to compare with the guardband.
"""),
code(r"""
dfa = site_clusters(n=2000, n_sites=4, sep=0.9, seed=11)
XA_raw = dfa[FEATS].to_numpy()
scA = StandardScaler().fit(XA_raw)
XA = scA.transform(XA_raw)
sil_k = {k: silhouette_score(XA, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(XA)) for k in range(2, 8)}
k_best = max(sil_k, key=sil_k.get)
print("mean silhouette by k:", {k: round(v, 3) for k, v in sil_k.items()}, "-> k =", k_best)
kmA = KMeans(n_clusters=k_best, n_init=10, random_state=0).fit(XA)
print(pd.crosstab(dfa["site"], kmA.labels_, rownames=["site"], colnames=["cluster"]))
print(pd.crosstab(dfa["lot"], kmA.labels_, rownames=["lot"], colnames=["cluster"]))
cent = pd.DataFrame(scA.inverse_transform(kmA.cluster_centers_), columns=["vos_uv", "idd_ma"])
cent["dies"] = np.bincount(kmA.labels_)
cent["vos offset vs mean (uV)"] = cent["vos_uv"] - XA_raw[:, 0].mean()
cent["idd offset vs mean (mA)"] = cent["idd_ma"] - XA_raw[:, 1].mean()
display(cent.round(3))
print(f"ARI clusters vs sites: {adjusted_rand_score(dfa['site'], kmA.labels_):.3f};  "
      f"silhouette {silhouette_score(XA, kmA.labels_):.3f}")
sil_i = silhouette_samples(XA, kmA.labels_)
print(f"dies with s < 0 (probably on the wrong side of a border): {(sil_i < 0).sum()} of {len(sil_i)}")
"""),
md(r"""
**How to read it.**
- The cross-table against **site** is almost diagonal (each cluster = one site), while the table against **lot** is flat: the grouping comes from the tester, not from the silicon.
- The centroid table gives the site offsets in engineering units (tens of µV, about 0.1 mA). That is the number to compare with the test guardband and to put into a site-to-site correlation (gauge R&R) request.
- Dies with a negative silhouette sit between two sites' clouds: they cannot be attributed to a site from the readings alone.
**What this result does and does not support.** It supports "the FT readings split into $k$ groups that line up with the tester sites, offset by the amounts in the centroid table". It does **not** support: that the site causes the offset (a site may test a different handler lane or contactor batch: confirm with a site-swap or golden-unit run); that $k$ is "true" (it is a judgement from three diagnostics); centroids read in z-score units as physical offsets (always inverse-transform); or that dies with $s < 0$ belong to any group. If the gap statistic had picked $k = 1$, the honest conclusion would be "no site structure at this sample size".
### Summary
- k-means minimises the within-cluster SSE $J = \sum_i\lVert x_i - \mu_{c(i)}\rVert^2$ by alternating assign (nearest centroid) and update (mean); each step can only lower $J$, so it converges in finitely many steps to a local minimum.
- Use k-means++ starts and `n_init >= 10`; scale the columns first.
- Choose $k$ with the elbow, the silhouette $s = (b - a)/\max(a, b)$ and the gap statistic, plus physics.
- Assumes round, similar-width clusters; fails on elongated or very unequal groups (m19 GMM handles them).
- Read clusters against known factors (site, lot) and the centroids in engineering units.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_samples, silhouette_score, adjusted_rand_score
from dslearn.data import site_clusters
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m18_kmeans")
df = site_clusters(n=900, n_sites=4, seed=7)
Xraw = df[["vos_uv", "idd_ma", "iq_ua"]].to_numpy()
X = StandardScaler().fit_transform(df[["vos_uv", "idd_ma"]].to_numpy())
C0 = X[[0, 1, 2, 3]].copy()            # fixed starting centroids for Tasks 3-4
print(df.head(), "\nshape", X.shape)
"""
TASKS = [
    (r"""**Task 1 (the objective).** Write `sse(X, labels, C)` $= \sum_i \lVert x_i - \mu_{c(i)}\rVert^2$, where `labels[i]` is the cluster of die `i` and `C[j]` is centroid $j$ (Part 2.1).""",
     "def sse(X, labels, C):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def sse(X, labels, C):\n    return float(((X - C[labels]) ** 2).sum())",
     r"""_C = np.array([[0.0, 0.0], [1.0, 1.0]])
_X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 2.0]])
check_function("T1 sse", sse, [((_X, np.array([0, 1, 1]), _C), 1.0 + 1.0 + 2.0), ((_X, np.array([0, 0, 0]), _C), 1.0 + 5.0 + 8.0)])"""),
    (r"""**Task 2 (assign step).** Write `assign(X, C)` returning, for every die, the index of the nearest centroid in squared Euclidean distance (Part 2.2).""",
     "def assign(X, C):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def assign(X, C):\n    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1).argmin(1)",
     r"""_d = ((X[:, None, :] - C0[None]) ** 2).sum(-1).argmin(1)
check_array("T2 assign", assign(X, C0), _d)"""),
    (r"""**Task 3 (update step).** Write `update(X, labels, k)` returning the $k \times d$ array of cluster means (Part 2.3). Then store `C1 = update(X, assign(X, C0), 4)`.""",
     "def update(X, labels, k):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nC1 = None",
     "def update(X, labels, k):\n    return np.array([X[labels == j].mean(0) for j in range(k)])\n\n\nC1 = update(X, assign(X, C0), 4)",
     r"""_l = ((X[:, None, :] - C0[None]) ** 2).sum(-1).argmin(1)
check_array("T3 C1", C1, np.array([X[_l == j].mean(0) for j in range(4)]), tol=1e-9)"""),
    (r"""**Task 4 (Lloyd from scratch).** Write `lloyd(X, C0, max_iter=300)` that repeats assign and update until the labels stop changing and returns `(C, labels)`. Run it from `C0`: `C_ll, lab_ll`. It must match `KMeans(n_clusters=4, init=C0, n_init=1, algorithm="lloyd", tol=0)`. Also store `sse_never_up`: `True` if the SSE after every update step was never larger than after the previous one (record it inside your loop or recompute it).""",
     "def lloyd(X, C0, max_iter=300):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nC_ll, lab_ll = None, None\nsse_never_up = None",
     "def lloyd(X, C0, max_iter=300):\n    C = np.array(C0, dtype=float)\n    lab = assign(X, C)\n    hist = []\n    for _ in range(max_iter):\n        C = update(X, lab, len(C))\n        hist.append(sse(X, lab, C))\n        new = assign(X, C)\n        if np.array_equal(new, lab):\n            break\n        lab = new\n    lloyd.hist = hist\n    return C, lab\n\n\nC_ll, lab_ll = lloyd(X, C0)\nsse_never_up = bool(np.all(np.diff(lloyd.hist) <= 1e-9))",
     r"""_k = KMeans(n_clusters=4, init=C0, n_init=1, algorithm="lloyd", tol=0).fit(X)
check_array("T4 centroids", C_ll, _k.cluster_centers_, tol=1e-8)
check_array("T4 labels", lab_ll, _k.labels_)
check("T4 sse_never_up", sse_never_up, True)"""),
    (r"""**Task 5 (scaling).** Fit `KMeans(n_clusters=4, n_init=10, random_state=0)` on the **raw** three columns `Xraw` and on their z-scores. Store the two adjusted Rand indices against `df["site"]`: `ari_raw`, `ari_z` (Part 5.1).""",
     "ari_raw, ari_z = None, None   # YOUR CODE HERE",
     "ari_raw = adjusted_rand_score(df['site'], KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(Xraw))\nari_z = adjusted_rand_score(df['site'], KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(Xraw)))",
     r"""_r = adjusted_rand_score(df["site"], KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(Xraw))
_z = adjusted_rand_score(df["site"], KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(Xraw)))
check("T5 ari_raw", ari_raw, _r, tol=1e-9)
check("T5 ari_z", ari_z, _z, tol=1e-9)
check("T5 scaling fixes it", bool(ari_z > 0.9 > 0.2 > ari_raw), True)"""),
    (r"""**Task 6 (silhouette of one die).** Write `silhouette_one(X, labels, i)` returning $s(i) = (b - a)/\max(a, b)$ with $a$ = mean distance to the **other** dies of its cluster and $b$ = the smallest mean distance to the dies of another cluster (Part 4.3). Use the labels `lab_ll` of Task 4.""",
     "def silhouette_one(X, labels, i):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def silhouette_one(X, labels, i):\n    d = np.sqrt(((X - X[i]) ** 2).sum(1))\n    own = labels == labels[i]\n    a = d[own].sum() / (own.sum() - 1)\n    b = min(d[labels == j].mean() for j in np.unique(labels) if j != labels[i])\n    return (b - a) / max(a, b)",
     r"""_s = silhouette_samples(X, lab_ll)
check_function("T6 silhouette_one", silhouette_one, [((X, lab_ll, 0), _s[0]), ((X, lab_ll, 17), _s[17]), ((X, lab_ll, 500), _s[500])], tol=1e-9)"""),
    (r"""**Task 7 (elbow).** Store `inertias`, a list of `KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).inertia_` for $k = 1, \dots, 8$ (Part 4.2). Then `inertia_drops_with_k` = `True` if the list never increases.""",
     "inertias = None   # YOUR CODE HERE\ninertia_drops_with_k = None",
     "inertias = [KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 9)]\ninertia_drops_with_k = bool(np.all(np.diff(inertias) <= 1e-9))",
     r"""check_array("T7 inertias", inertias, [KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 9)], tol=1e-8)
check("T7 inertia_drops_with_k", inertia_drops_with_k, True)"""),
    (r"""**Task 8 (choose k by silhouette).** For $k = 2, \dots, 8$ compute the mean silhouette (`silhouette_score`) of `KMeans(n_clusters=k, n_init=10, random_state=0)` and store the best `k_sil` (an int).""",
     "k_sil = None   # YOUR CODE HERE",
     "_sc = {k: silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)) for k in range(2, 9)}\nk_sil = int(max(_sc, key=_sc.get))",
     r"""_sc2 = {k: silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)) for k in range(2, 9)}
check("T8 k_sil", k_sil, int(max(_sc2, key=_sc2.get)))
check("T8 the 4 tester sites are found", k_sil, 4)"""),
    (r"""**Task 9 (site offsets in engineering units).** Fit `km4 = KMeans(n_clusters=4, n_init=10, random_state=0)` on `X`. Store `vos_spread_uv`: the largest minus the smallest centroid of `vos_uv` **in µV** (fit a `StandardScaler` on the two raw columns `df[["vos_uv", "idd_ma"]]` and use its `inverse_transform`; Part 6.1).""",
     "vos_spread_uv = None   # YOUR CODE HERE",
     "_sc_ = StandardScaler().fit(df[['vos_uv', 'idd_ma']].to_numpy())\nkm4 = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)\n_cu = _sc_.inverse_transform(km4.cluster_centers_)\nvos_spread_uv = _cu[:, 0].max() - _cu[:, 0].min()",
     r"""_s_ = StandardScaler().fit(df[["vos_uv", "idd_ma"]].to_numpy())
_c4 = _s_.inverse_transform(KMeans(n_clusters=4, n_init=10, random_state=0).fit(X).cluster_centers_)
check("T9 vos_spread_uv", vos_spread_uv, _c4[:, 0].max() - _c4[:, 0].min(), tol=1e-6)"""),
    (r"""**Task 10 (interpretation).** Answer with `True` / `False`:
- `kmeans_needs_scaling`: should readings in different units be scaled before k-means?
- `lowest_sse_picks_k`: is the $k$ with the lowest SSE the right number of clusters?
- `finds_global_minimum`: is one run of Lloyd's algorithm guaranteed to find the global minimum of the SSE?
- `cluster_id_is_site_id`: does cluster number 2 mean tester site 2?""",
     "kmeans_needs_scaling = None  # YOUR CODE HERE\nlowest_sse_picks_k = None\nfinds_global_minimum = None\ncluster_id_is_site_id = None",
     "kmeans_needs_scaling = True\nlowest_sse_picks_k = False\nfinds_global_minimum = False\ncluster_id_is_site_id = False",
     r"""check("T10 kmeans_needs_scaling", kmeans_needs_scaling, True)
check("T10 lowest_sse_picks_k", lowest_sse_picks_k, False)
check("T10 finds_global_minimum", finds_global_minimum, False)
check("T10 cluster_id_is_site_id", cluster_id_is_site_id, False)"""),
]
def build(kind: str):
    head = (f"# m18 k-means: {kind}\n\n"
            "Data: 900 dies tested on a 4-site tester (`df`, from `site_clusters`). `X` = z-scores of `vos_uv` and "
            "`idd_ma`; `Xraw` = the raw `vos_uv`, `idd_ma`, `iq_ua`; `C0` = four fixed starting centroids. "
            "The site column is only used to judge the clusters. Write your code in the cells marked "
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
