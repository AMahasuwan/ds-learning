"""Generate the m21 DBSCAN notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m21.py
Idempotent: overwrites the three notebooks in modules/b3_unsupervised/m21_dbscan/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m15.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b3_unsupervised" / "m21_dbscan"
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
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score
from dslearn.data import wafer_defect_map
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m21_dbscan")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m21 DBSCAN (density-based clustering): lesson
**Question the model answers:** *"Where are the defective dies crowded together, and which ones are isolated?"* DBSCAN (Density-Based Spatial Clustering of Applications with Noise) defines a cluster as a region where points are **dense**, of any shape, and labels everything else as **noise**. It does not need the number of clusters, and it is allowed to say "this point belongs to no cluster", which k-means (m18), GMM (m19) and hierarchical clustering (m20) cannot.
The test-engineering use is the wafer map: random point defects (particles) are scattered and isolated; systematic defects (a scratch, a contamination spot, a probe-card or litho hot spot) form dense groups of any shape. Separating the two tells you whether a yield loss is random (D0, Poisson yield models) or has a cause you can find, and the dense regions are where **good dies in a bad neighbourhood** (GDBN) are at risk.
| Part | Content |
|---|---|
| 1 | How it thinks: neighbours within a radius $\varepsilon$, core / border / noise points, chains of core points |
| 2 | The math: $\varepsilon$-neighbourhood, density-reachable and density-connected, link to single linkage, the k-distance |
| 3 | Build it from scratch in NumPy, matching sklearn label by label |
| 4 | Statistics: the random-defect null (Poisson neighbour counts), choosing `min_samples` from it, choosing $\varepsilon$ from the k-distance plot |
| 5 | Data: units and scaling, duplicates, dimension, size |
| 6 | Library: `sklearn.cluster.DBSCAN` and `HDBSCAN` (every parameter), HDBSCAN conceptually (mutual reachability) |
| 7 | Failure modes, each with a check: wrong $\varepsilon$, varying density, bridging, border ambiguity, high dimension |
| 8 | Apply to test data: random vs systematic defects, scratch vs blob by shape, GDBN candidates, validated on 20 wafers |
**Prerequisites:** m13 (neighbours and distances), m18 (k-means, for the contrast), m20 (single linkage, minimum spanning tree), m03 (Poisson distribution).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 7. Unsupervised Learning › Hierarchical Clustering / Measures of Dissimilarity › p.327 (single linkage is greedy and chains: the same mechanism makes DBSCAN follow arbitrary shapes); › Model-Based Clustering › p.329 (heuristic clustering vs probability models); › Summary › p.344 (with noisy data, methods give very different solutions; choose by data size and goal). The book does not cover DBSCAN itself; the definitions below follow the original DBSCAN paper (Ester, Kriegel, Sander & Xu, KDD 1996) and the sklearn documentation.
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Draw a circle of radius $\varepsilon$ (eps) around every point and count the points inside, **including the point itself**.
- **Core point:** at least `min_samples` points in its circle. It sits inside a crowd.
- **Border point:** fewer than `min_samples` in its own circle, but it lies inside the circle of some core point. It is on the edge of a crowd.
- **Noise point:** neither. It is isolated.
A cluster grows like a rumour passed between neighbours: start at any core point, add everything in its circle, and keep expanding from every **core** point you reach. Border points join but do not pass the rumour on. The cluster stops where the density drops. Because it follows chains of dense neighbours, a cluster can be a line, a ring, a crescent: any shape.
**Analogy:** people at a fab open day. A group is people standing within arm's length of several others; a person at the edge of a group belongs to it; somebody alone at the coffee machine belongs to no group. You never had to say how many groups there would be.
"""),
code(r"""
Xm, ym = make_moons(300, noise=0.06, random_state=0)
rng = np.random.default_rng(0)
Xm = np.r_[Xm, rng.uniform([-1.5, -1], [2.5, 1.5], (30, 2))]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, lab) in zip(axes, [("k-means, k = 2", KMeans(2, n_init=10, random_state=0).fit_predict(Xm)),
                                  ("single linkage, k = 2", fcluster(linkage(Xm, "single"), 2, "maxclust")),
                                  ("DBSCAN eps = 0.15, min_samples = 5", DBSCAN(eps=0.15, min_samples=5).fit_predict(Xm))]):
    ax.scatter(Xm[:, 0], Xm[:, 1], c=lab, cmap="tab10", s=12)
    if "DBSCAN" in name:
        ax.scatter(Xm[lab == -1, 0], Xm[lab == -1, 1], c="k", marker="x", s=25, label="noise (-1)")
        ax.legend()
    ax.set_title(name)
plt.tight_layout()
plt.show()
"""),
md(r"""
**How to read it.** k-means cuts the two moons with a straight line (it can only make convex, round groups) and forces the 30 scattered points into a moon. Single linkage follows the shapes but one stray point can bridge the moons, and every point must belong somewhere. DBSCAN follows both moons and labels the scattered points as noise (black crosses).
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math
### 2.1 Definitions
Data $\mathcal D = \{\mathbf x_1,\dots,\mathbf x_n\}$, a distance $d$ (Euclidean here), two parameters $\varepsilon > 0$ and $m$ = `min_samples`.
- $\varepsilon$-neighbourhood: $N_\varepsilon(\mathbf p) = \{\mathbf q\in\mathcal D : d(\mathbf p,\mathbf q) \le \varepsilon\}$ (contains $\mathbf p$ itself).
- Core point: $\lvert N_\varepsilon(\mathbf p)\rvert \ge m$.
- $\mathbf q$ is **directly density-reachable** from $\mathbf p$ if $\mathbf p$ is core and $\mathbf q\in N_\varepsilon(\mathbf p)$. Not symmetric: a border point is reachable from a core point, not the reverse.
- $\mathbf q$ is **density-reachable** from $\mathbf p$ if there is a chain $\mathbf p = \mathbf p_1,\dots,\mathbf p_k = \mathbf q$ with each $\mathbf p_{i+1}$ directly density-reachable from $\mathbf p_i$ (so $\mathbf p_1..\mathbf p_{k-1}$ are all core).
- $\mathbf p$ and $\mathbf q$ are **density-connected** if both are density-reachable from some point $\mathbf o$. This relation is symmetric.
- A **cluster** $C$ is a non-empty set that is maximal (if $\mathbf p \in C$ and $\mathbf q$ is density-reachable from $\mathbf p$, then $\mathbf q\in C$) and connected (all pairs in $C$ are density-connected). **Noise** = points in no cluster.
The core points and their clusters are uniquely defined. A border point within $\varepsilon$ of cores of two clusters belongs to both by the definition; implementations give it to the cluster that reaches it first, so border labels can depend on the order of the data.
### 2.2 Link to single linkage (m20)
Build a graph on the **core** points only, with an edge when $d(\mathbf p,\mathbf q)\le\varepsilon$. The DBSCAN clusters of the core points are the **connected components** of this graph. Connected components of "distance $\le \varepsilon$" are exactly the clusters of **single linkage cut at height $\varepsilon$** (single linkage joins two groups as soon as one pair is within the height). So:
$$\text{DBSCAN core clusters}(\varepsilon, m) = \text{single linkage on the core points, cut at } h = \varepsilon .$$
DBSCAN = single linkage + a density filter that removes the low-density points that would otherwise build chains and bridges.
### 2.3 The k-distance
Let $d_k(\mathbf p)$ = distance from $\mathbf p$ to its $k$-th nearest point in $\mathcal D$, **counting $\mathbf p$ itself as the first** ($d_1 = 0$). Then
$$\mathbf p \text{ is core} \iff \lvert N_\varepsilon(\mathbf p)\rvert \ge m \iff d_m(\mathbf p) \le \varepsilon .$$
Sort $d_m$ over all points: the **k-distance plot**. For any $\varepsilon$, the share of points left of where the curve crosses $\varepsilon$ is the share of core points. Points inside clusters have small $d_m$; noise has large $d_m$; the **knee** where the curve bends upward is a natural $\varepsilon$.
"""),
code(r"""
wd = wafer_defect_map(seed=11)
P = wd.loc[wd.defect, ["x", "y"]].to_numpy()
src = wd.loc[wd.defect, "source"].to_numpy()
print("dies on the wafer:", len(wd), " defective dies:", len(P), " by source:", pd.Series(src).value_counts().to_dict())
D = squareform(pdist(P))
eps, m = 1.5, 4
count = (D <= eps).sum(1)
core = count >= m
dm = np.sort(D, axis=1)[:, m - 1]          # m-th nearest, self included as the 1st
print("core via counts == core via k-distance:", np.array_equal(core, dm <= eps))
lab = DBSCAN(eps=eps, min_samples=m).fit_predict(P)
cores_sl = fcluster(linkage(P[core], "single"), eps, "distance")
print("DBSCAN core clusters == single linkage on cores cut at eps (ARI):", adjusted_rand_score(lab[core], cores_sl))
"""),
md(r"""
Both identities hold exactly. A note on the wafer grid: with die pitch 1, the 8 neighbours of a die are at distances 1 (4 dies) and $\sqrt2 \approx 1.41$ (4 diagonal dies), so $\varepsilon = 1.5$ means "the 3 x 3 block around the die" (9 dies including itself). $\varepsilon = 1$ means the 4-neighbourhood (a "+"), $\varepsilon = 2$ adds the 4 dies two steps away in a straight line (13 dies).
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
The algorithm (the same as sklearn's inner loop): compute every neighbourhood; mark the core points; visit the points in index order; each unlabelled **core** point starts a new cluster, and a stack (depth-first search) spreads the label to all points reachable through core points.
"""),
code(r"""
def my_dbscan(X, eps, min_samples):
    X = np.asarray(X, float)
    n = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    neigh = [np.flatnonzero(D[i] <= eps) for i in range(n)]
    is_core = np.array([len(v) >= min_samples for v in neigh])
    labels = np.full(n, -1)
    c = 0
    for i in range(n):
        if labels[i] != -1 or not is_core[i]:
            continue
        stack, j = [], i
        while True:
            if labels[j] == -1:
                labels[j] = c
                if is_core[j]:
                    stack.extend(v for v in neigh[j] if labels[v] == -1)
            if not stack:
                break
            j = stack.pop()
        c += 1
    return labels, is_core
def point_type(labels, is_core):
    return np.where(is_core, "core", np.where(labels >= 0, "border", "noise"))
rows = []
for e_, m_ in [(1.0, 3), (1.5, 4), (2.0, 5), (3.0, 4)]:
    ours, ic = my_dbscan(P, e_, m_)
    sk = DBSCAN(eps=e_, min_samples=m_).fit(P)
    skc = np.zeros(len(P), bool)
    skc[sk.core_sample_indices_] = True
    rows.append({"eps": e_, "min_samples": m_, "labels identical": bool(np.array_equal(ours, sk.labels_)),
                 "cores identical": bool(np.array_equal(ic, skc)), "clusters": int(ours.max() + 1),
                 "noise": int((ours == -1).sum()), "border": int(((ours >= 0) & ~ic).sum())})
display(pd.DataFrame(rows))
ours_m, _ = my_dbscan(Xm, 0.15, 5)
print("moons: identical to sklearn:", np.array_equal(ours_m, DBSCAN(eps=0.15, min_samples=5).fit_predict(Xm)))
"""),
md(r"""
Our labels equal sklearn's **exactly** (same numbering, same border assignment), because we visit points in the same order with the same depth-first stack.
**Cost.** The full distance matrix is $O(n^2)$ time and memory, fine for one wafer (hundreds of defects). sklearn finds the neighbourhoods with a k-d tree or ball tree: about $O(n\log n)$ for low dimensions and small $\varepsilon$, so a million dies is feasible, unlike m20.
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
### 4.1 The null: random defects (complete spatial randomness)
If defects were purely random with density $\lambda$ (defects per die), the number of **other** defects among the $g$ grid dies within $\varepsilon$ of a defective die is $\mathrm{Binomial}(g, \lambda) \approx \mathrm{Poisson}(\lambda g)$. With $\varepsilon = 1.5$, $g = 8$. A random defect becomes a **core** point when $1 + K \ge m$, i.e. $K \ge m-1$:
$$P(\text{random defect is core}) = P(K \ge m-1) = 1 - \sum_{k=0}^{m-2} \frac{(\lambda g)^k e^{-\lambda g}}{k!}.$$
This is the false-alarm rate of DBSCAN on a wafer. Choose `min_samples` so that it is small for the defect density you see.
"""),
code(r"""
lam = len(P) / len(wd)
g = 8
print(f"defect density lambda = {lam:.4f} per die, expected other defects in the 3x3 block = {lam * g:.3f}")
for m_ in [2, 3, 4, 5]:
    p_core = stats.poisson.sf(m_ - 2, lam * g)
    sims = []
    sim_rng = np.random.default_rng(0)
    xy = wd[["x", "y"]].to_numpy()       # random wafers: same number of defects, uniformly placed
    for _ in range(200):
        pick = xy[sim_rng.choice(len(xy), len(P), replace=False)]
        ic = (squareform(pdist(pick)) <= 1.5).sum(1) >= m_      # core test only (no clustering needed)
        sims.append(ic.mean())
    print(f"min_samples = {m_}: P(random defect is core) Poisson = {p_core:.4f}, simulated on random wafers = {np.mean(sims):.4f}")
"""),
md(r"""
**Reading it.** With about 10 % of dies defective, `min_samples = 2` would make about half of the random defects "core" (any one neighbour suffices): DBSCAN would report random pairs as clusters. At `min_samples = 4` (the die plus 3 defective neighbours in its 3 x 3 block) the false-alarm rate is about 5 % by the formula (3.5 % in the simulation, because edge dies have fewer neighbours); at 5 it is about 1 %. The Poisson formula matches the simulation, so you can set `min_samples` **before** looking at the clusters, from the defect density alone (the same logic as setting a test limit from a false-reject rate).
### 4.2 Choosing $\varepsilon$: the k-distance plot
"""),
code(r"""
kd = np.sort(np.sort(D, axis=1)[:, m - 1])
idx = np.arange(len(kd))
line = kd[0] + (kd[-1] - kd[0]) * idx / (len(kd) - 1)
knee = int(np.argmax(line - kd))          # largest gap below the chord = the bend
fig, ax = new_figure(f"k-distance plot, k = min_samples = {m} (self counted)", "defective dies sorted by k-distance", f"distance to the {m}-th nearest defect (dies)")
ax.plot(idx, kd, ".-")
ax.plot(idx, line, ":", c="grey", label="chord")
ax.axhline(1.5, c="r", ls="--", label=r"$\varepsilon = 1.5$")
ax.plot(knee, kd[knee], "k*", ms=14, label=f"knee: {kd[knee]:.2f}")
ax.legend()
plt.show()
print("share of defects with k-distance <= 1.5 (core share):", (kd <= 1.5).mean().round(3))
"""),
md(r"""
**How to read it.** The flat low part (k-distance 1 to 1.5) is the dies inside the scratch and the blob; the steep right part is isolated random defects whose 4th nearest defect is several dies away. The knee is where the curve leaves the flat part; any $\varepsilon$ in the flat-to-bend region gives similar clusters. On a grid the curve is a staircase (only distances $1, \sqrt2, 2, \sqrt5, \dots$ exist), so the knee is a range, not a point: here it says "use the 3 x 3 block".
### 4.3 What DBSCAN does not give
No likelihood, no probabilities of membership (compare m19), and no test of "is this cluster real". The Poisson null of 4.1 is the closest thing to a significance statement: under random defects, how many core points would you expect? Compare it with what you found.
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what the model needs
- **Units.** $\varepsilon$ is a distance in the units of the data. On a wafer map use die coordinates (pitch 1) or millimetres, but never mix: if x is in die columns and y in mm, the circle becomes an ellipse. For parametric features (vref, Iq, leakage), z-score first (m13), or $\varepsilon$ is dominated by the large-spread test.
- **Duplicates and ties.** Many points at the same location (retested dies, integer readings) all count in the neighbourhood; deduplicate if duplicates are not real repeated events.
- **Dimension.** In high dimension all distances become similar and the k-distance plot has no knee. DBSCAN works best in 2-10 dimensions; reduce first (m22 PCA) for wide parametric tables.
- **Size.** With a tree index, $10^5$-$10^6$ points are fine; the memory cost is the neighbourhood lists, which grow with $\varepsilon$.
- **Missing values.** Not allowed: a die without coordinates (or with a NaN reading) has no distance. Drop or impute before clustering.
- **What you feed in decides what a cluster means.** Here: only the **defective** dies. Clusters are then groups of defects; the good dies are added back afterwards (Part 8, GDBN).
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version
### `sklearn.cluster.DBSCAN(eps=0.5, min_samples=5, metric="euclidean", algorithm="auto", leaf_size=30, p=None, n_jobs=None)`
- `eps`: the neighbourhood radius in data units. Default 0.5 is meaningless for your data: always set it. Recommended: from the k-distance knee (4.2), or a physical reason (1.5 = the 3 x 3 die block).
- `min_samples`: points needed in the neighbourhood (**including the point itself**) to be core. Recommended: the smallest value with a low random-core rate from the Poisson null (4.1); a common rule of thumb is 2 x the number of dimensions (4 on a 2-D map). Larger = fewer, denser clusters and more noise.
- `metric`: distance. `"euclidean"` for maps and z-scored features; `"manhattan"` for grid steps; `"precomputed"` to pass your own square distance matrix.
- `algorithm`, `leaf_size`: how neighbours are searched (`"auto"` picks a k-d tree / ball tree / brute force). Only speed changes, never the result. Leave at defaults.
- `n_jobs`: CPU cores for the neighbour search; `-1` = all. Speed only.
- After fitting: `labels_` (cluster id, $-1$ = noise), `core_sample_indices_` (indices of core points), `components_` (their coordinates).
- There is no `predict`: DBSCAN does not define how to label new points. To label a new wafer, refit on it.
### `sklearn.cluster.HDBSCAN(min_cluster_size=5, min_samples=None, cluster_selection_epsilon=0.0, metric="euclidean", allow_single_cluster=False, copy=False)`
HDBSCAN (Campello, Moulavit & Sander 2013) removes the need for $\varepsilon$. Conceptually:
1. **Core distance** $c_k(\mathbf p) = d_k(\mathbf p)$ (the k-distance, $k$ = `min_samples`).
2. **Mutual reachability distance** $d_{\text{mreach}}(\mathbf p,\mathbf q) = \max\{c_k(\mathbf p),\ c_k(\mathbf q),\ d(\mathbf p,\mathbf q)\}$: in sparse regions points are pushed apart, in dense regions nothing changes.
3. **Single linkage** (m20) on $d_{\text{mreach}}$: cutting this tree at height $\varepsilon$ gives DBSCAN* (DBSCAN without border points) for **every** $\varepsilon$ at once.
4. **Condense** the tree: walking down from the top, a split counts only if both sides have at least `min_cluster_size` points; smaller pieces "fall out" as noise.
5. **Select** the clusters that persist over the widest range of density (the largest "stability" $\sum_{\mathbf p}(\lambda_{\mathbf p} - \lambda_{\text{birth}})$, with $\lambda = 1/\text{height}$).
Parameters: `min_cluster_size` = the smallest group you would call a cluster (recommended: the smallest systematic pattern you care about, e.g. 8-10 dies); `min_samples` = the $k$ of the core distance (default = `min_cluster_size`; smaller = less noise); `cluster_selection_epsilon` = merge clusters closer than this (keeps a scratch with a gap in one piece); `allow_single_cluster` = allow the answer "one cluster" (off by default); `copy=True` avoids modifying your array in place (set it explicitly). Outputs: `labels_` and `probabilities_` (strength of membership, 0 for noise).
"""),
code(r"""
core_k = np.sort(D, axis=1)[:, m - 1]
Mr = np.maximum(np.maximum(core_k[:, None], core_k[None, :]), D)
np.fill_diagonal(Mr, 0)
dstar = fcluster(linkage(squareform(Mr, checks=False), "single"), 1.5, "distance")
ours, ic = my_dbscan(P, 1.5, m)
core_mask = ic
print("single linkage on mutual reachability, cut at eps = 1.5, restricted to core points == DBSCAN core clusters (ARI):",
      adjusted_rand_score(dstar[core_mask], ours[core_mask]))
hdb = HDBSCAN(min_cluster_size=8, copy=True).fit(P)
print("HDBSCAN clusters:", hdb.labels_.max() + 1, " noise:", (hdb.labels_ == -1).sum())
display(pd.crosstab(pd.Series(src, name="true source"), pd.Series(hdb.labels_, name="HDBSCAN label")))
display(pd.crosstab(pd.Series(src, name="true source"), pd.Series(ours, name="DBSCAN label (eps 1.5, m 4)")))
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check
**7.1 $\varepsilon$ too small or too large.** Too small: everything is noise or tiny clusters. Too large: the scratch, the blob and nearby random defects merge into one cluster (bridging). Check: sweep $\varepsilon$ and watch the number of clusters and the noise share; a stable plateau is a good sign.
"""),
code(r"""
sweep = []
for e_ in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
    l_, _ = my_dbscan(P, e_, 4)
    sweep.append({"eps": e_, "clusters": int(l_.max() + 1), "noise share": round(float((l_ == -1).mean()), 3),
                  "random defects in clusters": int(((l_ >= 0) & (src == "random")).sum())})
display(pd.DataFrame(sweep))
"""),
md(r"""
**7.2 Clusters of different density.** One $\varepsilon$ cannot fit a dense blob and a sparse haze at once. Check: the k-distance plot has two flat steps instead of one; use HDBSCAN.
"""),
code(r"""
r2 = np.random.default_rng(3)
two = np.r_[r2.normal([0, 0], 0.3, (100, 2)), r2.normal([5, 0], 1.2, (100, 2))]
for e_ in [0.3, 0.8]:
    print(f"DBSCAN eps = {e_}: clusters", DBSCAN(eps=e_, min_samples=5).fit_predict(two).max() + 1,
          " noise", (DBSCAN(eps=e_, min_samples=5).fit_predict(two) == -1).sum())
h2 = HDBSCAN(min_cluster_size=15, copy=True).fit_predict(two)
print("HDBSCAN: clusters", h2.max() + 1, " noise", (h2 == -1).sum(), " ARI vs truth", round(adjusted_rand_score(np.r_[np.zeros(100), np.ones(100)][h2 >= 0], h2[h2 >= 0]), 3))
"""),
md(r"""
With a small $\varepsilon$ the sparse cluster dissolves into noise; with a large one it is found but the noise vanishes. HDBSCAN finds both groups with one setting.
**7.3 Border points depend on order.** A border point within $\varepsilon$ of two clusters goes to the first one found. Check: shuffle the rows, refit, compare the core labels (always identical) and the border labels (may change).
"""),
code(r"""
perm = np.random.default_rng(1).permutation(len(P))
l1, c1 = my_dbscan(P, 2.0, 5)
l2p, _ = my_dbscan(P[perm], 2.0, 5)
l2 = np.empty_like(l2p)
l2[perm] = l2p
print("core partition identical after shuffling (ARI):", adjusted_rand_score(l1[c1], l2[c1]))
print("all points (incl. border) ARI:", round(adjusted_rand_score(l1, l2), 4))
"""),
md(r"""
**7.4 High dimension.** Check: the ratio of the largest to the smallest k-distance; near 1 means every point looks equally far and density has no meaning.
**7.5 Treating noise as "good".** Noise means "not in a dense group", not "not defective". On a wafer the noise points are still failing dies: they are the random-defect population.
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: spatial defect clusters on wafer maps
Pipeline for one wafer: (1) take the dies that fail WS (any fail bin, or one bin of interest); (2) DBSCAN on their (x, y) with $\varepsilon = 1.5$ (3 x 3 block) and `min_samples = 4` (Poisson false-core rate about 3 %); (3) label each cluster by **shape**; (4) flag the good dies inside the clusters' neighbourhoods (GDBN candidates).
**Shape.** For the coordinates of one cluster, the covariance matrix has eigenvalues $\ell_1 \ge \ell_2$ (m22 previews this). Linearity $= 1 - \ell_2/\ell_1$: near 1 for a line (scratch), near 0 for a round blob.
"""),
code(r"""
def cluster_table(P, labels):
    rows = []
    for c in range(labels.max() + 1):
        Q = P[labels == c]
        ev = np.sort(np.linalg.eigvalsh(np.cov(Q.T)))[::-1] if len(Q) > 2 else np.array([1.0, 1.0])
        lin = 1 - ev[1] / ev[0]
        rows.append({"cluster": c, "dies": len(Q), "linearity": round(float(lin), 3),
                     "length (dies)": round(float(4 * np.sqrt(ev[0])), 1), "shape": "scratch (line)" if lin > 0.85 else "blob / spot"})
    return pd.DataFrame(rows)
labels, is_core = my_dbscan(P, 1.5, 4)
ct = cluster_table(P, labels)
display(ct)
display(pd.crosstab(pd.Series(src, name="true source"), pd.Series(labels, name="DBSCAN cluster (-1 = noise)")))
xy_all = wd[["x", "y"]].to_numpy()
good = ~wd["defect"].to_numpy()
Dg = np.sqrt(((xy_all[good][:, None, :] - P[None, is_core, :]) ** 2).sum(-1))
gdbn = Dg.min(1) <= 1.5
Dr = np.sqrt(((xy_all[good][:, None, :] - P[None, labels == -1, :]) ** 2).sum(-1))
near_noise = (Dr.min(1) <= 1.5) & ~gdbn
print(f"good dies next to a cluster core (GDBN candidates): {gdbn.sum()} of {good.sum()} good dies")
print(f"good dies next to a random (noise) defect only    : {near_noise.sum()}")
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(xy_all[good, 0], xy_all[good, 1], s=14, c="#e5e5e5", marker="s", label="good die")
ax.scatter(xy_all[good][gdbn, 0], xy_all[good][gdbn, 1], s=14, c="#E69F00", marker="s", label="GDBN candidate (good)")
for c in range(labels.max() + 1):
    sel = labels == c
    ax.scatter(P[sel, 0], P[sel, 1], s=22, marker="s", label=f"cluster {c}: {ct.loc[c, 'shape']}")
ax.scatter(P[labels == -1, 0], P[labels == -1, 1], s=30, c="k", marker="x", label="noise = random defect")
ax.set_aspect("equal")
ax.set_title("Wafer map: DBSCAN (eps 1.5, min_samples 4) on the failing dies")
ax.legend(fontsize=8, loc="upper right")
plt.show()
"""),
md(r"""
**How to read it.** Grey squares pass, coloured squares are failing dies in a DBSCAN cluster, black crosses are failing dies labelled noise. The scratch comes out as one long cluster with linearity near 1, the contamination spot as one round cluster, and most random defects as noise. Orange squares are good dies within one die step of a cluster's core: they passed WS but sit inside a systematic defect region, the classic GDBN screen population.
**Validation on wafers the parameters were not tuned on.** $\varepsilon$ and `min_samples` were fixed from the grid geometry and the Poisson null, not by looking at the truth. Below: 20 new wafers (seeds 100-119), each with its own scratch and blobs.
"""),
code(r"""
val = []
for s in range(100, 120):
    w = wafer_defect_map(seed=s)
    Pw = w.loc[w.defect, ["x", "y"]].to_numpy()
    sw = w.loc[w.defect, "source"].to_numpy()
    lw, _ = my_dbscan(Pw, 1.5, 4)
    sysm = sw != "random"
    val.append({"wafer": s, "defects": len(Pw), "systematic in a cluster": (lw[sysm] >= 0).mean(),
                "random labelled noise": (lw[~sysm] == -1).mean(), "clusters": lw.max() + 1})
val = pd.DataFrame(val)
display(val.describe().loc[["mean", "min", "max"]].round(3))
"""),
md(r"""
**What this does and does not support.** It supports: "on synthetic maps with about 10 % failing dies, DBSCAN($\varepsilon$ = 1.5, $m$ = 4) puts almost all systematic defects in clusters and labels most random defects as noise, on wafers not used to set the parameters" (see the min row for the worst wafer). It does **not** support: (1) that a cluster is a *cause* (a dense group can be a probe-card issue, a reticle field, an edge effect: join it to the process history); (2) that GDBN candidates will fail FT or in the field (that needs FT / reliability data: it is a *screen proposal* to be judged by capture, overkill and escapes per lot, m15); (3) the same parameters at a very different defect density (re-derive `min_samples` from the Poisson null: at 30 % failing dies random defects are dense too); (4) that one blob is one cause (blobs that touch merge, and a scratch with a gap splits: check the cluster count with HDBSCAN or a small `cluster_selection_epsilon`).
### Summary
- DBSCAN: core = $\lvert N_\varepsilon(\mathbf p)\rvert \ge m$ (self included); clusters = core points connected through $\varepsilon$-steps plus their border points; the rest is noise.
- Core clusters = single linkage on the core points cut at $\varepsilon$; core $\iff d_m(\mathbf p) \le \varepsilon$ (k-distance).
- Choose `min_samples` from the random-defect null $P(\text{core}) = P(\mathrm{Poisson}(\lambda g) \ge m-1)$, and $\varepsilon$ from the k-distance knee or the die geometry.
- Any shape, explicit noise, no number of clusters; but one global density: use HDBSCAN (single linkage on the mutual reachability distance $\max\{c_k(\mathbf p), c_k(\mathbf q), d(\mathbf p,\mathbf q)\}$) when densities differ.
- On wafer maps: random vs systematic defects, scratch vs blob by linearity, and GDBN candidates around cluster cores.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score
from dslearn.data import wafer_defect_map
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m21_dbscan")
wd = wafer_defect_map(seed=7)
P = wd.loc[wd.defect, ["x", "y"]].to_numpy()
src = wd.loc[wd.defect, "source"].to_numpy()
print(len(wd), "dies,", len(P), "defective:", pd.Series(src).value_counts().to_dict())
"""
TASKS = [
    (r"""**Task 1 (neighbour counts).** Write `neighbour_counts(X, eps)`: for every point the number of points within distance $\le \varepsilon$, **including itself** (Part 2.1). Then `n_nb` = the counts for `P` with $\varepsilon = 1.5$.""",
     "def neighbour_counts(X, eps):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nn_nb = None",
     "def neighbour_counts(X, eps):\n    D = squareform(pdist(np.asarray(X, float)))\n    return (D <= eps).sum(1)\n\n\nn_nb = neighbour_counts(P, 1.5)",
     r"""_D = squareform(pdist(P))
check_array("T1 n_nb", n_nb, (_D <= 1.5).sum(1))
check_function("T1 neighbour_counts on a 3-point line", lambda e: list(neighbour_counts(np.array([[0, 0], [1, 0], [3, 0]]), e)), [((1.0,), [2, 2, 1]), ((2.0,), [2, 3, 2])])"""),
    (r"""**Task 2 (point types).** With $\varepsilon = 1.5$ and `min_samples` $= 4$: `is_core` (bool array). Then, using sklearn `DBSCAN(eps=1.5, min_samples=4)`, `n_core`, `n_border` (in a cluster but not core) and `n_noise` (label $-1$).""",
     "is_core = None   # YOUR CODE HERE\nn_core, n_border, n_noise = None, None, None",
     "is_core = n_nb >= 4\n_lab = DBSCAN(eps=1.5, min_samples=4).fit_predict(P)\nn_core = int(is_core.sum())\nn_border = int(((_lab >= 0) & ~is_core).sum())\nn_noise = int((_lab == -1).sum())",
     r"""_sk = DBSCAN(eps=1.5, min_samples=4).fit(P)
_c = np.zeros(len(P), bool)
_c[_sk.core_sample_indices_] = True
check_array("T2 is_core", is_core, _c)
check("T2 n_core", n_core, int(_c.sum()))
check("T2 n_border", n_border, int(((_sk.labels_ >= 0) & ~_c).sum()))
check("T2 n_noise", n_noise, int((_sk.labels_ == -1).sum()))"""),
    (r"""**Task 3 (DBSCAN from scratch).** Write `my_dbscan(X, eps, min_samples)` returning the label array (noise $= -1$, clusters $0, 1, \dots$). Visit points in index order; every unlabelled core point starts a new cluster that is expanded with a stack through core points (Part 3). Your labels must equal sklearn's exactly.""",
     "def my_dbscan(X, eps, min_samples):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def my_dbscan(X, eps, min_samples):\n    D = squareform(pdist(np.asarray(X, float)))\n    neigh = [np.flatnonzero(D[i] <= eps) for i in range(len(X))]\n    core = np.array([len(v) >= min_samples for v in neigh])\n    lab = np.full(len(X), -1)\n    c = 0\n    for i in range(len(X)):\n        if lab[i] != -1 or not core[i]:\n            continue\n        stack, j = [], i\n        while True:\n            if lab[j] == -1:\n                lab[j] = c\n                if core[j]:\n                    stack.extend(v for v in neigh[j] if lab[v] == -1)\n            if not stack:\n                break\n            j = stack.pop()\n        c += 1\n    return lab",
     r"""for _e, _m in [(1.0, 3), (1.5, 4), (2.0, 5), (3.0, 6)]:
    check_array(f"T3 labels eps={_e} min_samples={_m}", my_dbscan(P, _e, _m), DBSCAN(eps=_e, min_samples=_m).fit_predict(P))"""),
    (r"""**Task 4 (k-distance).** `kdist` = for every point of `P` the distance to its 4th nearest point, counting the point itself as the 1st (Part 2.3), sorted ascending. `core_share_15` = the share of points with k-distance $\le 1.5$ (it must equal the share of core points of Task 2).""",
     "kdist = None   # YOUR CODE HERE\ncore_share_15 = None",
     "kdist = np.sort(np.sort(squareform(pdist(P)), axis=1)[:, 3])\ncore_share_15 = float((kdist <= 1.5).mean())",
     r"""from sklearn.neighbors import NearestNeighbors
_kd = np.sort(NearestNeighbors(n_neighbors=4).fit(P).kneighbors(P)[0][:, -1])
check_array("T4 kdist", kdist, _kd, tol=1e-9)
check("T4 core_share_15", core_share_15, float(is_core.mean()), tol=1e-12)"""),
    (r"""**Task 5 (the random-defect null).** `lam` = defects per die on this wafer (`len(P) / len(wd)`). With $g = 8$ neighbours in the 3 x 3 block, `p_core` = dictionary `{m: P(Poisson(lam * g) >= m - 1)}` for $m = 2, \dots, 6$ (Part 4.1). `m_min` = the smallest $m$ with `p_core[m] < 0.05`.""",
     "lam, p_core, m_min = None, None, None   # YOUR CODE HERE",
     "lam = len(P) / len(wd)\np_core = {m: float(stats.poisson.sf(m - 2, lam * 8)) for m in range(2, 7)}\nm_min = min(m for m in p_core if p_core[m] < 0.05)",
     r"""_l = len(P) / len(wd)
check("T5 lam", lam, _l, tol=1e-12)
for _m in range(2, 7):
    check(f"T5 p_core[{_m}]", p_core[_m], 1 - stats.poisson.cdf(_m - 2, _l * 8), tol=1e-9)
check("T5 m_min", m_min, min(m for m in range(2, 7) if 1 - stats.poisson.cdf(m - 2, _l * 8) < 0.05))"""),
    (r"""**Task 6 (random vs systematic).** With `labels = my_dbscan(P, 1.5, 4)`: `random_as_noise` = share of the `src == "random"` defects labelled $-1$; `systematic_in_cluster` = share of the other defects (cluster or scratch) with a label $\ge 0$.""",
     "labels = None   # YOUR CODE HERE\nrandom_as_noise, systematic_in_cluster = None, None",
     "labels = my_dbscan(P, 1.5, 4)\nrandom_as_noise = float((labels[src == \"random\"] == -1).mean())\nsystematic_in_cluster = float((labels[src != \"random\"] >= 0).mean())",
     r"""_lb = DBSCAN(eps=1.5, min_samples=4).fit_predict(P)
check("T6 random_as_noise", random_as_noise, float((_lb[src == "random"] == -1).mean()), tol=1e-12)
check("T6 systematic_in_cluster", systematic_in_cluster, float((_lb[src != "random"] >= 0).mean()), tol=1e-12)
check("T6 DBSCAN separates them well (both > 0.8)", bool(random_as_noise > 0.8 and systematic_in_cluster > 0.8), True)"""),
    (r"""**Task 7 (scratch by shape).** For every cluster in `labels` compute the linearity $1 - \ell_2/\ell_1$ of the covariance matrix of its coordinates (`np.linalg.eigvalsh(np.cov(Q.T))`, $\ell_1 \ge \ell_2$). `linearity` = list in cluster order; `scratch_id` = the cluster with the largest linearity; `scratch_purity` = share of its dies whose `src` is `"scratch"`.""",
     "linearity, scratch_id, scratch_purity = None, None, None   # YOUR CODE HERE",
     "linearity = []\nfor c in range(labels.max() + 1):\n    ev = np.sort(np.linalg.eigvalsh(np.cov(P[labels == c].T)))[::-1]\n    linearity.append(float(1 - ev[1] / ev[0]))\nscratch_id = int(np.argmax(linearity))\nscratch_purity = float((src[labels == scratch_id] == \"scratch\").mean())",
     r"""_lin = []
for _k in range(_lb.max() + 1):
    _ev = np.sort(np.linalg.eigvalsh(np.cov(P[_lb == _k].T)))[::-1]
    _lin.append(1 - _ev[1] / _ev[0])
check_array("T7 linearity", np.array(linearity), np.array(_lin), tol=1e-9)
check("T7 scratch_id", scratch_id, int(np.argmax(_lin)))
check("T7 scratch_purity", scratch_purity, float((src[_lb == int(np.argmax(_lin))] == "scratch").mean()), tol=1e-12)"""),
    (r"""**Task 8 (GDBN candidates).** `n_gdbn` = the number of **good** dies of `wd` (not defective) within distance $\le 1.5$ of at least one **core** defect (`is_core` from Task 2) (Part 8).""",
     "n_gdbn = None   # YOUR CODE HERE",
     "_G = wd.loc[~wd.defect, [\"x\", \"y\"]].to_numpy()\n_dd = np.sqrt(((_G[:, None, :] - P[None, is_core, :]) ** 2).sum(-1))\nn_gdbn = int((_dd.min(1) <= 1.5).sum())",
     r"""from scipy.spatial.distance import cdist
_G2 = wd.loc[~wd.defect, ["x", "y"]].to_numpy()
check("T8 n_gdbn", n_gdbn, int((cdist(_G2, P[(squareform(pdist(P)) <= 1.5).sum(1) >= 4]).min(1) <= 1.5).sum()))"""),
    (r"""**Task 9 (HDBSCAN idea: mutual reachability).** With $k = 4$: `core_d` = the k-distance of every point in the original order (self counted, as in Task 4 but unsorted), and `Mr` = the mutual reachability matrix $\max\{c_k(\mathbf p), c_k(\mathbf q), d(\mathbf p,\mathbf q)\}$ with a zero diagonal. Then `n_hdb` = number of clusters found by `HDBSCAN(min_cluster_size=8, copy=True)` on `P`.""",
     "core_d, Mr, n_hdb = None, None, None   # YOUR CODE HERE",
     "_D9 = squareform(pdist(P))\ncore_d = np.sort(_D9, axis=1)[:, 3]\nMr = np.maximum(np.maximum(core_d[:, None], core_d[None, :]), _D9)\nnp.fill_diagonal(Mr, 0)\nn_hdb = int(HDBSCAN(min_cluster_size=8, copy=True).fit_predict(P).max() + 1)",
     r"""from sklearn.neighbors import NearestNeighbors
_cd = NearestNeighbors(n_neighbors=4).fit(P).kneighbors(P)[0][:, -1]
check_array("T9 core_d", core_d, _cd, tol=1e-9)
_M = np.maximum(np.maximum(_cd[:, None], _cd[None, :]), squareform(pdist(P)))
np.fill_diagonal(_M, 0)
check_array("T9 Mr", Mr, _M, tol=1e-9)
check("T9 n_hdb", n_hdb, int(HDBSCAN(min_cluster_size=8, copy=True).fit_predict(P).max() + 1))"""),
    (r"""**Task 10 (concepts).** `True` or `False`: `needs_n_clusters` (DBSCAN needs the number of clusters in advance), `noise_means_good` (a noise point on a defect map is a good die), `eps_depends_on_units` ($\varepsilon$ changes meaning if coordinates change from die units to mm), `one_eps_fits_all_densities` (a single $\varepsilon$ handles clusters of very different density).""",
     "needs_n_clusters = None  # YOUR CODE HERE\nnoise_means_good = None\neps_depends_on_units = None\none_eps_fits_all_densities = None",
     "needs_n_clusters = False\nnoise_means_good = False\neps_depends_on_units = True\none_eps_fits_all_densities = False",
     r"""check("T10 needs_n_clusters", needs_n_clusters, False)
check("T10 noise_means_good", noise_means_good, False)
check("T10 eps_depends_on_units", eps_depends_on_units, True)
check("T10 one_eps_fits_all_densities", one_eps_fits_all_densities, False)"""),
]
def build(kind: str):
    head = (f"# m21 DBSCAN: {kind}\n\n"
            "Data: one synthetic wafer map `wd` (columns x, y, defect, source, blob); `P` = coordinates of the "
            "defective dies (die pitch 1); `src` = the true defect source (random / cluster / scratch), used only to "
            "score. Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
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
