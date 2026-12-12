"""Generate the m20 hierarchical-clustering notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m20.py
Idempotent: overwrites the three notebooks in modules/b3_unsupervised/m20_hierarchical_clustering/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m15.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b3_unsupervised" / "m20_hierarchical_clustering"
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
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, cophenet, leaves_list
from scipy.spatial.distance import pdist, squareform, mahalanobis
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.linear_model import LinearRegression
from dslearn.data import lot_fingerprints, ws_ft_wide
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m20_hierarchical_clustering")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
TESTS = ["vref_mv", "iq_ua", "ileak_na", "vos_uv", "fosc_khz", "rdson_mohm"]
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m20 Hierarchical clustering: lesson
**Question the model answers:** *"Which lots (or which tests) are alike, how alike, and at what level of detail do natural groups appear?"* There is **no label** here: no FT bin, no pass/fail. Hierarchical clustering only looks at distances between records and builds a **tree of merges** (the dendrogram). You read the groups off the tree afterwards, at whatever level of detail you need.
Two test-engineering uses drive this module:
- **Redundant tests:** 30 WS tests that are really 6 circuit blocks measured at 5 conditions. Clustering the *tests* (columns) by correlation shows which ones carry the same information, so one per group can stay in the program (test-time reduction).
- **Lot fingerprints:** the median of 6 WS tests per lot. Clustering the *lots* (rows) shows which lots share a process signature (a fab line, a tool set, a recipe change) before you know any cause.
| Part | Content |
|---|---|
| 1 | How it thinks: merge the two closest groups, again and again; the dendrogram |
| 2 | The math: distances (Euclidean, Mahalanobis, correlation), linkages (single, complete, average, Ward), the Ward $\Delta\mathrm{SSE}$ derived, Lance-Williams, cophenetic correlation |
| 3 | Build it from scratch in NumPy: the agglomerative loop, the cut, the cophenetic distance; matched to scipy and sklearn |
| 4 | Statistics: a dendrogram always exists (the null), choosing the cut, stability by bootstrap |
| 5 | Data: scaling, Mahalanobis, missing values, outliers, the $O(n^2)$ memory and time cost |
| 6 | Library: `scipy.cluster.hierarchy.linkage / fcluster / dendrogram` and `sklearn AgglomerativeClustering` (every parameter) |
| 7 | Failure modes, each with a check: structure from noise, chaining, scale domination, unstable cut, Ward with a non-Euclidean metric |
| 8 | Apply to test data: redundant-test groups (test-time reduction) and lot fingerprint families |
**Prerequisites:** m01 (vectors, norms, covariance matrix), m04 (correlation), m13 (distance metrics, scaling), m18 (k-means and the within-cluster sum of squares).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 7. Unsupervised Learning › Hierarchical Clustering › p.322 (distance vs dissimilarity; does not scale to large $n$); › Hierarchical Clustering / A Simple Example › p.323 (works on the pairwise distances, not the data); › Hierarchical Clustering / The Dendrogram › p.324 (cutting with a horizontal line, `fcluster`); › Hierarchical Clustering / The Agglomerative Algorithm › p.326 (the merge loop, complete linkage); › Hierarchical Clustering / Measures of Dissimilarity › p.327 (single, complete, average, Ward; single linkage is greedy and chains); › Scaling and Categorical Variables / Categorical Data and Gower's Distance › p.341 (mixed data types).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Start with every lot as its own group. Find the two groups that are **closest**, merge them, and write down *how far apart they were* when they merged. Repeat until one group is left. That is the whole algorithm (agglomerative = "gathering together").
The record of merges is a tree, the **dendrogram**: the leaves at the bottom are the lots, every horizontal bar is one merge, and its **height** is the distance at which the two groups joined. Low bars = very similar lots; tall bars = groups that are only joined because the algorithm must end with one group.
**Analogy:** a family tree read backwards. Siblings join first (very similar), then cousins, then the whole family. Or, in the fab: wafers of one lot join first, then lots of one tool, then lots of one fab line.
To get groups you **cut** the tree with a horizontal line at height $h$: every branch crossing the line is one cluster. A big vertical gap between two consecutive merge heights says "the groups below this gap are real; joining them costs a lot more". Unlike k-means (m18) you do not choose the number of clusters before fitting: you choose it by reading the tree.
"""),
code(r"""
rng = np.random.default_rng(1)
toy = np.r_[rng.normal([0, 0], 0.35, (4, 2)), rng.normal([3, 0.5], 0.35, (3, 2)), rng.normal([1.5, 3], 0.35, (3, 2))]
Zt = linkage(toy, "average")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(toy[:, 0], toy[:, 1], s=60)
for i, (a, b) in enumerate(toy):
    axes[0].annotate(str(i), (a, b), xytext=(4, 4), textcoords="offset points")
axes[0].set(title="10 toy lots in 2 tests", xlabel="test 1 (z)", ylabel="test 2 (z)")
dendrogram(Zt, ax=axes[1], color_threshold=1.5)
axes[1].axhline(1.5, ls="--", c="k")
axes[1].set(title="Dendrogram (average linkage); dashed line = cut at h = 1.5", ylabel="merge height (distance)")
plt.tight_layout()
plt.show()
print("merge table Z (child a, child b, height, size of the new group):")
print(Zt)
print("clusters at the cut:", fcluster(Zt, 1.5, criterion="distance"))
"""),
md(r"""
**How to read it.** Each row of `Z` is one merge: the ids of the two groups joined (ids $0..n-1$ are the original points, id $n+k$ is the group created by row $k$), the height, and the size of the new group. Leaves 0-3, 4-6 and 7-9 join at low heights; the three groups then join far higher. The cut at $h = 1.5$ crosses three vertical lines, so it gives three clusters, the same ones your eye sees on the scatter.
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math
### 2.1 Distance between two records
Two records $\mathbf x, \mathbf y \in \mathbb R^p$ (a lot's 6 medians, or a test's 240 die readings).
- **Euclidean:** $d_E(\mathbf x,\mathbf y) = \sqrt{\sum_{j=1}^p (x_j-y_j)^2} = \lVert \mathbf x-\mathbf y\rVert_2$.
- **Standardised Euclidean:** the same on $z_j = (x_j-\bar x_j)/s_j$, so every test counts in units of its own spread. Without it, a test with sd 40 µV outweighs a test with sd 0.2 nA by a factor $200^2$ in $d^2$.
- **Mahalanobis:** $d_M(\mathbf x,\mathbf y) = \sqrt{(\mathbf x-\mathbf y)^\top \mathbf S^{-1} (\mathbf x-\mathbf y)}$ with $\mathbf S$ the covariance matrix. It also removes correlation between tests: two correlated tests that move together count once, not twice. With $\mathbf S = \mathbf L\mathbf L^\top$ (Cholesky), $d_M(\mathbf x,\mathbf y) = \lVert \mathbf L^{-1}(\mathbf x-\mathbf y)\rVert_2$: Mahalanobis is Euclidean after **whitening**.
- **Correlation distance** (for clustering *tests*): $d_r(\mathbf x,\mathbf y) = 1 - r_{xy}$, with $r$ the Pearson correlation. It ignores offset and scale: two tests that move together are close even if one is in mV and the other in µA. Use $1-|r|$ when a negative correlation also means redundancy (a test and its inverse carry the same information).
**Link between correlation and Euclidean.** z-score each vector with the population sd ($\frac1p\sum z_j^2 = 1$). Then
$$\lVert \mathbf z_x - \mathbf z_y \rVert^2 = \sum z_{x,j}^2 + \sum z_{y,j}^2 - 2\sum z_{x,j}z_{y,j} = p + p - 2p\,r_{xy} = 2p\,(1-r_{xy}).$$
So correlation distance is (half the squared) Euclidean distance between standardised profiles.
"""),
code(r"""
a, b = rng.normal(size=50), rng.normal(size=50)
b = 0.7 * a + 0.3 * b
za, zb = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
r = np.corrcoef(a, b)[0, 1]
print("1 - r                    :", 1 - r)
print("scipy 'correlation'      :", pdist(np.c_[a, b].T, "correlation")[0])
print("||za - zb||^2 / (2p)     :", np.sum((za - zb) ** 2) / (2 * 50))
X2 = rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], 400)
S = np.cov(X2.T)
L = np.linalg.cholesky(S)
u, v = X2[0], X2[1]
print("Mahalanobis (formula)    :", np.sqrt((u - v) @ np.linalg.solve(S, u - v)))
print("scipy mahalanobis        :", mahalanobis(u, v, np.linalg.inv(S)))
print("Euclidean after whitening:", np.linalg.norm(np.linalg.solve(L, u - v)))
"""),
md(r"""
### 2.2 Distance between two groups: the linkage
For groups $A$ and $B$ with member distances $d(a,b)$:
| linkage | $D(A,B)$ | in words | typical shape |
|---|---|---|---|
| single | $\min_{a\in A,b\in B} d(a,b)$ | closest pair | long chains, follows any path of close points |
| complete | $\max_{a\in A,b\in B} d(a,b)$ | farthest pair | compact groups of similar diameter |
| average (UPGMA) | $\frac{1}{n_An_B}\sum_{a\in A}\sum_{b\in B} d(a,b)$ | mean over all pairs | a compromise; works with any distance |
| Ward | $\sqrt{2\,\Delta\mathrm{SSE}(A,B)}$ | increase in within-group scatter | round, similar-size groups, like k-means |
### 2.3 Ward's criterion, derived
The within-group sum of squares of a group $C$ with centroid $\mathbf c = \frac1{n_C}\sum_{i\in C}\mathbf x_i$:
$$\mathrm{SSE}(C) = \sum_{i\in C}\lVert \mathbf x_i-\mathbf c\rVert^2 = \sum_{i\in C}\lVert \mathbf x_i\rVert^2 - n_C\lVert \mathbf c\rVert^2.$$
(Expand the square: $\sum\lVert\mathbf x_i\rVert^2 - 2\mathbf c^\top\sum\mathbf x_i + n_C\lVert\mathbf c\rVert^2$ and use $\sum\mathbf x_i = n_C\mathbf c$.) Merging $A$ and $B$ gives the centroid $\mathbf c_{AB} = \frac{n_A\mathbf c_A + n_B\mathbf c_B}{n_A+n_B}$. The $\sum\lVert\mathbf x_i\rVert^2$ terms cancel in the difference:
$$\Delta\mathrm{SSE} = \mathrm{SSE}(A\cup B)-\mathrm{SSE}(A)-\mathrm{SSE}(B) = n_A\lVert\mathbf c_A\rVert^2 + n_B\lVert\mathbf c_B\rVert^2 - (n_A+n_B)\lVert\mathbf c_{AB}\rVert^2 .$$
Substitute $\mathbf c_{AB}$ and multiply out with $N = n_A+n_B$:
$$(n_A+n_B)\lVert\mathbf c_{AB}\rVert^2 = \frac{n_A^2\lVert\mathbf c_A\rVert^2 + 2n_An_B\,\mathbf c_A^\top\mathbf c_B + n_B^2\lVert\mathbf c_B\rVert^2}{N},$$
$$\Delta\mathrm{SSE} = \frac{n_An_B\lVert\mathbf c_A\rVert^2 + n_An_B\lVert\mathbf c_B\rVert^2 - 2n_An_B\,\mathbf c_A^\top\mathbf c_B}{N} = \boxed{\frac{n_An_B}{n_A+n_B}\,\lVert\mathbf c_A-\mathbf c_B\rVert^2}.$$
Ward merges the pair with the smallest $\Delta\mathrm{SSE}$: at each step it loses as little "compactness" as possible, which is the k-means objective applied greedily. Two single points give $\Delta\mathrm{SSE} = \frac12 d^2$, so scipy reports the Ward height as $\sqrt{2\,\Delta\mathrm{SSE}}$ (equal to the plain distance for two points). Ward needs **Euclidean** geometry: centroids and squared norms have no meaning for a correlation or Manhattan distance.
"""),
code(r"""
XA, XB = rng.normal(0, 1, (5, 3)), rng.normal(2, 1, (3, 3))
sse = lambda M: ((M - M.mean(0)) ** 2).sum()
direct = sse(np.r_[XA, XB]) - sse(XA) - sse(XB)
formula = len(XA) * len(XB) / (len(XA) + len(XB)) * np.sum((XA.mean(0) - XB.mean(0)) ** 2)
print("Delta SSE direct :", direct)
print("Delta SSE formula:", formula)
two = rng.normal(size=(2, 3))
print("scipy Ward height for 2 points:", linkage(two, "ward")[0, 2], " sqrt(2*dSSE):", np.sqrt(2 * sse(two)), " distance:", np.linalg.norm(two[0] - two[1]))
"""),
md(r"""
### 2.4 Updating distances after a merge: Lance-Williams
Recomputing $D(A,B)$ from all member pairs at every step is wasteful. All four linkages can be updated from the old group distances only. After merging $i$ and $j$, the distance from any other group $k$ to the new group is
$$D(k, i\cup j) = \alpha_i D(k,i) + \alpha_j D(k,j) + \beta D(i,j) + \gamma\,\lvert D(k,i)-D(k,j)\rvert$$
| linkage | $\alpha_i$ | $\alpha_j$ | $\beta$ | $\gamma$ |
|---|---|---|---|---|
| single | $\frac12$ | $\frac12$ | 0 | $-\frac12$ |
| complete | $\frac12$ | $\frac12$ | 0 | $+\frac12$ |
| average | $\frac{n_i}{n_i+n_j}$ | $\frac{n_j}{n_i+n_j}$ | 0 | 0 |
| Ward (on $D^2$) | $\frac{n_i+n_k}{T}$ | $\frac{n_j+n_k}{T}$ | $-\frac{n_k}{T}$ | 0 |
with $T = n_i+n_j+n_k$. Check single: $\frac12(a+b) - \frac12|a-b| = \min(a,b)$; complete: $\frac12(a+b)+\frac12|a-b| = \max(a,b)$. For Ward the update is applied to the squared heights.
### 2.5 Monotone heights and the cophenetic distance
For these four linkages the merge heights never decrease ($h_1 \le h_2 \le \dots$): the dendrogram has no "inversions" (centroid and median linkage can have them, which is why they are rarely used). The **cophenetic distance** $c(i,j)$ is the height at which $i$ and $j$ first fall into the same group. The **cophenetic correlation** measures how faithfully the tree keeps the original distances:
$$r_c = \mathrm{corr}\big(\{d(i,j)\}_{i<j},\ \{c(i,j)\}_{i<j}\big).$$
Values above about 0.75 mean the tree is a fair summary of the distance matrix; low values mean the tree forces a hierarchy the data do not have.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
The loop: keep a matrix $D$ of group distances; find the smallest off-diagonal entry; record the merge; replace the two rows by one row using Lance-Williams; repeat $n-1$ times. We write the result in scipy's format so the two can be compared row by row.
"""),
code(r"""
def my_linkage(D, method="average"):
    # D: (n, n) symmetric distance matrix. Returns Z in scipy format (n-1, 4).
    n = D.shape[0]
    M = np.array(D, dtype=float)
    np.fill_diagonal(M, np.inf)
    ids = list(range(n))            # cluster id held by each row
    size = np.ones(n)
    alive = np.ones(n, bool)
    Z = np.zeros((n - 1, 4))
    for step in range(n - 1):
        sub = np.where(alive[:, None] & alive[None, :], M, np.inf)
        a, b = np.unravel_index(np.argmin(sub), sub.shape)
        h, na, nb = sub[a, b], size[a], size[b]
        for k in np.flatnonzero(alive):
            if k == a or k == b:
                continue
            dak, dbk, nk = M[a, k], M[b, k], size[k]
            if method == "single":
                d = min(dak, dbk)
            elif method == "complete":
                d = max(dak, dbk)
            elif method == "average":
                d = (na * dak + nb * dbk) / (na + nb)
            elif method == "ward":
                T = na + nb + nk
                d = np.sqrt(((na + nk) * dak ** 2 + (nb + nk) * dbk ** 2 - nk * h ** 2) / T)
            else:
                raise ValueError(method)
            M[a, k] = M[k, a] = d
        Z[step] = [min(ids[a], ids[b]), max(ids[a], ids[b]), h, na + nb]
        ids[a], size[a] = n + step, na + nb
        alive[b] = False
    return Z
df = lot_fingerprints(36, n_families=3, seed=0)
X = df[TESTS].to_numpy()
Xz = (X - X.mean(0)) / X.std(0, ddof=1)
D = squareform(pdist(Xz))
rows = []
for m in ["single", "complete", "average", "ward"]:
    Zm, Zs = my_linkage(D, m), linkage(Xz, m)
    sk = AgglomerativeClustering(n_clusters=3, linkage=m).fit_predict(Xz)
    rows.append({"linkage": m, "max |height ours - scipy|": np.abs(np.sort(Zm[:, 2]) - np.sort(Zs[:, 2])).max(),
                 "ARI(ours, scipy) at k=3": adjusted_rand_score(fcluster(Zm, 3, "maxclust"), fcluster(Zs, 3, "maxclust")),
                 "ARI(sklearn, scipy) at k=3": adjusted_rand_score(sk, fcluster(Zs, 3, "maxclust")),
                 "ARI vs hidden family": adjusted_rand_score(df["family"], fcluster(Zs, 3, "maxclust"))})
display(pd.DataFrame(rows).round(6))
"""),
md(r"""
**What the table shows.** For all four linkages our heights equal scipy's to machine precision, and the clusters at $k=3$ agree perfectly with scipy and with sklearn (adjusted Rand index ARI = 1: identical partitions up to relabelling). The last column compares with the hidden process family (unknown in real life): complete, average and Ward find it exactly; single linkage does not (it chains, Part 7).
**Cutting the tree from scratch.** Cutting at height $h$ = performing only the merges with height $\le h$. Walk the rows of $Z$ in order, join with a union-find, stop at the first height above $h$. Cutting into $k$ clusters = performing the first $n-k$ merges.
"""),
code(r"""
def my_cut(Z, n, h=None, k=None):
    parent = list(range(2 * n - 1))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    n_merge = int(np.sum(Z[:, 2] <= h)) if h is not None else n - k
    for s in range(n_merge):
        a, b = int(Z[s, 0]), int(Z[s, 1])
        parent[find(a)] = n + s
        parent[find(b)] = n + s
    roots = [find(i) for i in range(n)]
    _, lab = np.unique(roots, return_inverse=True)
    return lab + 1
Zw = linkage(Xz, "ward")
for h in [2.0, 4.0, 8.0]:
    print(f"h = {h}: clusters ours {my_cut(Zw, len(Xz), h=h).max()}, scipy {fcluster(Zw, h, 'distance').max()}, "
          f"same partition: {adjusted_rand_score(my_cut(Zw, len(Xz), h=h), fcluster(Zw, h, 'distance')) == 1.0}")
"""),
code(r"""
def my_cophenetic(Z, n):
    C = np.zeros((n, n))
    members = {i: [i] for i in range(n)}
    for s in range(n - 1):
        A, B = members.pop(int(Z[s, 0])), members.pop(int(Z[s, 1]))
        C[np.ix_(A, B)] = Z[s, 2]
        C[np.ix_(B, A)] = Z[s, 2]
        members[n + s] = A + B
    return C
for m in ["single", "complete", "average", "ward"]:
    Zs = linkage(Xz, m)
    C = my_cophenetic(Zs, len(Xz))
    ours = np.corrcoef(squareform(C, checks=False), pdist(Xz))[0, 1]
    print(f"{m:9s} cophenetic correlation ours {ours:.6f}  scipy {cophenet(Zs, pdist(Xz))[0]:.6f}")
"""),
md(r"""
Average linkage usually has the highest cophenetic correlation: it is the linkage that best preserves the average pairwise distances, by construction. A high $r_c$ is not the same as "the right clusters"; Ward has a slightly lower $r_c$ here but recovers the families perfectly.
**Cost.** The distance matrix has $n(n-1)/2$ entries: memory $O(n^2)$. The naive loop above scans the matrix at every one of $n-1$ steps: $O(n^3)$ time. scipy uses smarter algorithms (nearest-neighbour chains for Ward/complete/average, minimum spanning tree for single) that run in $O(n^2)$ time, but the $O(n^2)$ memory remains: 20 000 dies need $2\times10^8$ distances, about 1.6 GB in float64.
"""),
code(r"""
for n_ in [250, 500, 1000, 2000]:
    P = rng.normal(size=(n_, 6))
    t0 = time.perf_counter()
    linkage(P, "ward")
    dt = time.perf_counter() - t0
    print(f"n = {n_:5d}: {n_ * (n_ - 1) // 2:>9d} pairs, {n_ * (n_ - 1) / 2 * 8 / 1e6:7.1f} MB, scipy ward {dt * 1000:7.1f} ms")
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
Hierarchical clustering has **no probability model and no likelihood** (compare m19 GMM). It is a deterministic summary of a distance matrix. Three statistical questions remain.
### 4.1 The null: a dendrogram always exists
Feed it pure noise and you still get a tree and you can still cut it into $k$ groups. So the tree itself is never evidence of structure. A useful reference is the tree of the same data with the columns **permuted independently** (keeps every test's distribution, destroys any joint structure). Compare the largest relative gap in merge heights, and the silhouette (m18), with that null.
"""),
code(r"""
Zw = linkage(Xz, "ward")
hs = Zw[::-1, 2]                      # merge heights from the top: hs[0] = last merge (k=2 -> 1)
ratio = hs[:-1] / hs[1:]              # ratio[k-2]: jump of the merge that goes from k to k-1 clusters
print("top 6 Ward merge heights:", hs[:6].round(3))
print("height jump per k       :", {k: round(float(ratio[k - 2]), 2) for k in range(2, 7)})
print("silhouette per k        :", {k: round(float(silhouette_score(Xz, fcluster(Zw, k, 'maxclust'))), 3) for k in range(2, 7)})
g_ = np.random.default_rng(1)
null3 = []
for _ in range(200):
    Xp = np.column_stack([g_.permutation(c) for c in Xz.T])
    hp = linkage(Xp, "ward")[::-1, 2]
    null3.append(hp[1] / hp[2])
null3 = np.array(null3)
obs3 = hs[1] / hs[2]
print(f"jump at k=3 (h of the 3->2 merge / h of the 4->3 merge): observed {obs3:.2f}; "
      f"permutation null 95th pct {np.quantile(null3, 0.95):.2f}; p = {(1 + (null3 >= obs3).sum()) / 201:.3f}")
"""),
md(r"""
**Reading it.** The null hypothesis is "the 6 tests are independent and there are no lot families". With $n = 36$ lots and 200 permutations, the observed jump in Ward heights at three clusters (about 2) is far outside the permutation distribution (95th percentile about 1.3; p is the smallest a 200-permutation test can give): the three groups are not an artefact of cutting. Note that the silhouette is slightly higher at $k = 2$ than at $k = 3$: two families are closer to each other than to the third, and the silhouette rewards the coarser split. Different criteria can disagree; that is why the cut is a decision you justify, not a number the algorithm hands you. On noise data the same numbers sit inside the null band.
### 4.2 Choosing the cut
There is no single rule. Practical evidence, in order of strength: (1) a domain reason (three fab lines, two tool sets); (2) a large gap in merge heights, beyond the permutation null; (3) a silhouette peak; (4) stability under resampling (4.3). Report the cut you chose and why, as you would a test limit.
### 4.3 Stability by bootstrap
Resample the lots with replacement, recluster, and measure the ARI between the clusters of the original lots in the full fit and in the resample. ARI near 1 across resamples = stable groups; widely varying ARI = the cut is fragile.
"""),
code(r"""
def boot_ari(Xs, method, k, B=100, seed=0):
    g = np.random.default_rng(seed)
    full = fcluster(linkage(Xs, method), k, "maxclust")
    out = []
    for _ in range(B):
        idx = np.unique(g.integers(0, len(Xs), len(Xs)))
        lab = fcluster(linkage(Xs[idx], method), k, "maxclust")
        out.append(adjusted_rand_score(full[idx], lab))
    return np.array(out)
for m in ["single", "complete", "average", "ward"]:
    a_ = boot_ari(Xz, m, 3)
    print(f"{m:9s} bootstrap ARI at k=3: median {np.median(a_):.3f}, 5th pct {np.quantile(a_, 0.05):.3f}")
"""),
md(r"""
### 4.4 What explains a cluster
Once groups exist, describe them in test units: the per-cluster median of each test, and a standardised difference (cluster mean minus overall mean, in sd). That turns "cluster 2" into "lots with high vref and high Iq, low Rdson", which is the sentence a process engineer can act on. Clustering does **not** say why; it only says which lots look alike.
"""),
code(r"""
lab3 = fcluster(linkage(Xz, "ward"), 3, "maxclust")
prof = pd.DataFrame(Xz, columns=TESTS).groupby(lab3).mean().round(2)
prof["lots"] = np.bincount(lab3)[1:]
display(prof)
display(pd.crosstab(pd.Series(lab3, name="cluster"), df["family"]))
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what the model needs
- **Numbers on a common scale.** Euclidean and Ward distances add squared differences across tests. A test with sd 40 µV and a test with sd 0.2 nA cannot be added raw: z-score each test ($z = (x-\bar x)/s$), or use a robust version (median and MAD/IQR, m04) when outliers are present. Correlation distance needs no scaling (it is scale-free by construction).
- **Correlated tests.** Five readings of the same block count five times in the Euclidean distance. Either keep one per block (Part 8a does exactly this), or use the Mahalanobis distance (= Euclidean after whitening with $\mathbf S^{-1/2}$), which needs $n \gg p$ to estimate $\mathbf S$ reliably.
- **Missing values.** The distance needs every pair. Options: drop the test, impute (median per test), or, for correlation between tests, use pairwise-complete correlations (`df.corr()` does this) and accept that each $r$ rests on a different number of dies.
- **Outliers.** One extreme lot sits alone at the top of the tree (single and average linkage) or drags a Ward centroid. Robust scaling and a look at the leaves that join last are the checks.
- **Categorical data.** Use Gower's distance (Practical Statistics, Ch. 7, Gower's Distance, p.341) and average or complete linkage (never Ward).
- **Size.** $O(n^2)$ memory: fine for lots (tens to thousands) and tests (hundreds), not for all dies of a product (millions). For dies, cluster lot or wafer summaries, sample, or use k-means / DBSCAN (m18, m21).
"""),
code(r"""
Zraw, Zz = linkage(X, "ward"), linkage(Xz, "ward")
print("Ward on raw units : ARI vs family =", round(adjusted_rand_score(df["family"], fcluster(Zraw, 3, "maxclust")), 3))
print("Ward on z-scores  : ARI vs family =", round(adjusted_rand_score(df["family"], fcluster(Zz, 3, "maxclust")), 3))
share = X.var(0, ddof=1) / X.var(0, ddof=1).sum()
print("share of the raw squared distance per test:", dict(zip(TESTS, share.round(4))))
S = np.cov(Xz.T)
Lw = np.linalg.cholesky(S)
Xw = np.linalg.solve(Lw, Xz.T).T          # whitened: Euclidean here = Mahalanobis on Xz
Dm = pdist(Xz, "mahalanobis", VI=np.linalg.inv(S))
print("Mahalanobis via whitening equals scipy:", np.allclose(pdist(Xw), Dm))
print("average linkage on Mahalanobis: ARI vs family =", round(adjusted_rand_score(df["family"], fcluster(linkage(Dm, "average"), 3, "maxclust")), 3))
"""),
md(r"""
**Reading it.** On raw units vos (sd 40 µV) holds almost all of the squared distance, so the tree is a tree of vos and the families are only partly recovered. After z-scoring every test counts and Ward recovers the families. Note the trap on the Mahalanobis line: $\mathbf S$ was estimated on lots that **include** the family differences, so whitening removes the very signal we want to find: the ARI drops to about 0. Mahalanobis is best when $\mathbf S$ comes from within-group (e.g. within-lot die-to-die) variation.
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version
### `scipy.cluster.hierarchy.linkage(y, method, metric, optimal_ordering)`
- `y`: either the data matrix $(n, p)$ or a **condensed** distance vector from `pdist` (length $n(n-1)/2$). Pass a condensed vector when you use your own distance (e.g. $1-|r|$); convert a square matrix with `squareform(D, checks=False)`.
- `method`: the linkage. Recommended: **`"ward"`** for z-scored numeric data (compact groups, closest to k-means); **`"average"`** for any non-Euclidean distance (correlation, Gower); `"complete"` when every member must be close to every other (tight groups); `"single"` only to find chains / connected structures (it is the minimum spanning tree).
- `metric`: used only when `y` is the data matrix, default `"euclidean"`. `"correlation"` gives $1-r$, `"mahalanobis"` needs `VI` via `pdist`. Ward / centroid / median require Euclidean.
- `optimal_ordering=False`: if True, reorders the leaves so neighbours in the dendrogram are as similar as possible. Same clusters, nicer heat maps, slower. Recommended: True for figures of under a few hundred leaves.
### `fcluster(Z, t, criterion)`
- `criterion="distance"`: cut at height `t` (the horizontal line). `criterion="maxclust"`: the smallest height giving at most `t` clusters (choose $k$). Recommended: `"distance"` when the height has a physical meaning (e.g. $1-|r| = 0.5$ means $|r| \ge 0.5$ within a group under average linkage); `"maxclust"` when the number of groups is given.
### `dendrogram(Z, labels, color_threshold, truncate_mode, p)`
- `color_threshold`: branches below it are coloured per cluster; set it to your cut height. `truncate_mode="lastp", p=30`: show only the last 30 merges for large $n$.
### `cophenet(Z, y)` returns $(r_c, \text{cophenetic distances})$.
### `sklearn.cluster.AgglomerativeClustering`
- `n_clusters=2` / `distance_threshold=None`: give exactly one of them. With `distance_threshold` set, `n_clusters=None` and the tree is cut at that height.
- `linkage="ward"`: as in scipy (`"ward"`, `"complete"`, `"average"`, `"single"`).
- `metric="euclidean"`: `"precomputed"` lets you pass your own square distance matrix (not with Ward).
- `connectivity=None`: a sparse neighbour graph; only neighbours may merge. Useful on a wafer map (only adjacent dies merge), it also makes large $n$ feasible.
- `compute_distances=False`: set True to get `distances_` (the merge heights) for a dendrogram.
sklearn is convenient inside a pipeline (`fit_predict`); scipy gives the full tree, the dendrogram and the cophenetic correlation. Below: both, on the same data, match our implementation.
"""),
code(r"""
sk = AgglomerativeClustering(n_clusters=None, distance_threshold=4.0, linkage="ward", compute_distances=True).fit(Xz)
print("sklearn clusters at h = 4:", sk.n_clusters_, " scipy:", fcluster(Zz, 4.0, "distance").max(), " ours:", my_cut(my_linkage(D, "ward"), len(Xz), h=4.0).max())
print("sklearn merge heights equal scipy:", np.allclose(np.sort(sk.distances_), np.sort(Zz[:, 2])))
pre = AgglomerativeClustering(n_clusters=3, metric="precomputed", linkage="average").fit_predict(D)
print("precomputed average vs scipy average ARI:", adjusted_rand_score(pre, fcluster(linkage(Xz, "average"), 3, "maxclust")))
fig, ax = plt.subplots(figsize=(12, 4))
dendrogram(Zz, labels=df["lot"].to_list(), color_threshold=4.0, ax=ax, leaf_font_size=8)
ax.axhline(4.0, ls="--", c="k")
ax.set(title="Ward dendrogram of 36 lot fingerprints (z-scored); dashed = cut at h = 4", ylabel="Ward height")
plt.show()
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check
**7.1 Clusters from noise.** Check: the permutation null of Part 4.1 on your own data; a silhouette below about 0.25 at every $k$ is a warning.
"""),
code(r"""
noise = rng.normal(size=(36, 6))
Zn = linkage(noise, "ward")
print("noise: silhouette per k =", {k: round(float(silhouette_score(noise, fcluster(Zn, k, 'maxclust'))), 3) for k in range(2, 6)})
print("lots : silhouette per k =", {k: round(float(silhouette_score(Xz, fcluster(Zz, k, 'maxclust'))), 3) for k in range(2, 6)})
"""),
md(r"""
**7.2 Chaining (single linkage).** A path of close points connects two different groups, and the tree joins them early. Check: the cluster sizes at your cut; one giant cluster plus singletons means chaining.
"""),
code(r"""
for m in ["single", "average", "ward"]:
    print(f"{m:8s} cluster sizes at k = 3:", np.bincount(fcluster(linkage(Xz, m), 3, "maxclust"))[1:])
"""),
md(r"""
**7.3 Scale domination.** Check: the share of the squared distance per column (Part 5); no single test should hold most of it unless you intend it.
**7.4 Unstable cut.** Check: bootstrap ARI (Part 4.3) and how many lots change cluster when you move the cut slightly.
**7.5 Ward with a non-Euclidean distance.** scipy silently accepts a condensed vector of correlation distances with `method="ward"`, but the Lance-Williams Ward update assumes Euclidean geometry, so the heights are not $\sqrt{2\Delta\mathrm{SSE}}$ of anything. Check: if your distance is not Euclidean, use average or complete.
**7.6 Order dependence on ties.** Equal distances (integer readings, a wafer grid) make the merge order arbitrary; two programs can give different trees with the same quality. Check: jitter the data slightly and compare ARI.
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data
### 8a. Redundant tests: cluster the columns
`ws_ft_wide` has 30 WS tests: 6 circuit blocks (vref, iq, ileak, vos, fosc, rdson), each measured at 5 conditions. Distance between two tests: $d = 1-|r|$. With **average** linkage, a cut at $h = 0.5$ means: two groups join only if the mean $|r|$ between their members is above 0.5. Within each group we keep the test with the highest mean $|r|$ to its group (the most "central" one) and drop the rest: the candidate list for test-time reduction.
"""),
code(r"""
wide = ws_ft_wide(240, seed=0)
cols = [c for c in wide.columns if c not in ("lot", "ft_gain_err_ppm")]
R = wide[cols].corr().to_numpy()
Dt = 1.0 - np.abs(R)
np.fill_diagonal(Dt, 0.0)
Zt = linkage(squareform(Dt, checks=False), "average")
grp = fcluster(Zt, 0.5, "distance")
def representatives(R, grp, names):
    reps = []
    for g in np.unique(grp):
        idx = np.flatnonzero(grp == g)
        sub = np.abs(R[np.ix_(idx, idx)])
        score = (sub.sum(1) - 1) / max(len(idx) - 1, 1)
        reps.append(names[idx[int(np.argmax(score))]])
    return reps
reps = representatives(R, grp, cols)
print("groups:", grp.max(), " kept tests:", reps)
print(f"tests removed: {len(cols) - len(reps)} of {len(cols)} ({1 - len(reps) / len(cols):.0%} of these test slots)")
print("cophenetic correlation of the test tree:", round(cophenet(Zt, squareform(Dt, checks=False))[0], 3))
order = leaves_list(Zt)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
dendrogram(Zt, labels=cols, ax=axes[0], color_threshold=0.5, leaf_font_size=7, orientation="left")
axes[0].axvline(0.5, ls="--", c="k")
axes[0].set(title="Tests clustered by 1 - |r| (average linkage), cut at 0.5", xlabel="1 - |r|")
im = axes[1].imshow(np.abs(R)[np.ix_(order, order)], cmap="viridis", vmin=0, vmax=1)
axes[1].set_xticks(range(len(cols)), np.array(cols)[order], rotation=90, fontsize=6)
axes[1].set_yticks(range(len(cols)), np.array(cols)[order], fontsize=6)
axes[1].set_title("|r| between tests, ordered by the dendrogram")
fig.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.show()
"""),
md(r"""
**How to read it.** The 30 tests fall into 6 bright blocks on the ordered correlation map: exactly the 6 circuit blocks. Inside a block $|r|$ is about 0.9; between blocks it is near 0. So 24 of the 30 slots look redundant.
**Does the reduced set lose information about FT?** That is a separate, *supervised* question. Below: the FT gain error regressed on all 30 tests vs on the 6 representatives, scored on held-out dies.
"""),
code(r"""
y_ft = wide["ft_gain_err_ppm"].to_numpy()
tr = np.arange(len(wide)) < 160
for name, use in [("all 30 tests", cols), ("6 representatives", reps)]:
    m_ = LinearRegression().fit(wide.loc[tr, use], y_ft[tr])
    print(f"{name:18s} held-out R^2 = {m_.score(wide.loc[~tr, use], y_ft[~tr]):.3f}")
print("tests that truly drive FT (generator truth):", [c for c, b in wide.attrs["true_coef"].items() if b != 0])
"""),
md(r"""
**What this does and does not support.** It supports "the 30 tests carry about 6 independent pieces of information on these 240 dies, and 6 representatives keep most of the FT prediction (held-out $R^2$ about 0.79 vs 0.87)". The drop is instructive: the FT gain error truly depends on `vref_mv_c1`, but the group representative is another vref condition; with $|r| \approx 0.9$ it carries only about $r^2 \approx 81\%$ of that test's variance. It does **not** support deleting tests from the program on that basis alone: (1) $|r| \approx 0.9$ still leaves $1-r^2 \approx 19\%$ unshared variance, and a defect may show up at one condition only (a test that is redundant on good dies can be the only one that catches a bad one: check the fail dies separately); (2) correlations on 240 dies of 3 lots may not hold on the next lot; (3) a test with a datasheet limit must stay unless a guard-banded correlation limit replaces it. Use the groups as a *shortlist* for a correlation study with limits, not as a decision.
### 8b. Lot fingerprints: cluster the rows
"""),
code(r"""
lots = lot_fingerprints(36, n_families=3, seed=0)
Xl = lots[TESTS].to_numpy()
Xlz = (Xl - Xl.mean(0)) / Xl.std(0, ddof=1)
Zl = linkage(Xlz, "ward", optimal_ordering=True)
lab = fcluster(Zl, 3, "maxclust")
print("ARI vs hidden family:", adjusted_rand_score(lots["family"], lab))
display(pd.crosstab(pd.Series(lab, name="cluster"), lots["family"]))
o = leaves_list(Zl)
fig, ax = plt.subplots(figsize=(12, 4))
im = ax.imshow(Xlz[o].T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
ax.set_yticks(range(len(TESTS)), TESTS)
ax.set_xticks(range(len(o)), lots["lot"].to_numpy()[o], rotation=90, fontsize=7)
for b in np.flatnonzero(np.diff(lab[o]) != 0):
    ax.axvline(b + 0.5, c="k", lw=2)
ax.set_title("Lot fingerprints (z-scores), lots ordered by the Ward tree; black lines = cluster borders")
fig.colorbar(im, ax=ax)
plt.show()
"""),
md(r"""
**How to read it.** Each column is a lot, each row a test, colour = how many sd above (red) or below (blue) the average lot. Lots of one cluster share a colour pattern: e.g. one family is red on vref and iq and blue on rdson. In production you would now ask *what do these lots share?* (fab line, tool, date, recipe) by joining the cluster label to the lot history (MES / MDM). The clustering itself found **which** lots are alike, not **why**.
### Summary
- Agglomerative clustering merges the two closest groups $n-1$ times; the dendrogram records each merge height; cut it at height $h$ (or into $k$ groups).
- The distance chooses what "similar" means (z-scored Euclidean, Mahalanobis = whitened Euclidean, $1-r$ or $1-|r|$ for tests); the linkage chooses how groups are compared (single = chains, complete = tight, average = any distance, Ward = compact).
- Ward merges the pair with the smallest $\Delta\mathrm{SSE} = \frac{n_An_B}{n_A+n_B}\lVert\mathbf c_A-\mathbf c_B\rVert^2$; scipy's height is $\sqrt{2\Delta\mathrm{SSE}}$.
- Cophenetic correlation = how well the tree keeps the distances; a tree always exists, so test it against a permutation null and check bootstrap stability.
- $O(n^2)$ memory: cluster lots, wafers and tests, not millions of dies.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score
from dslearn.data import lot_fingerprints, ws_ft_wide
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m20_hierarchical_clustering")
TESTS = ["vref_mv", "iq_ua", "ileak_na", "vos_uv", "fosc_khz", "rdson_mohm"]
lots = lot_fingerprints(30, n_families=3, seed=4)
X = lots[TESTS].to_numpy()
wide = ws_ft_wide(240, seed=3)
cols = [c for c in wide.columns if c not in ("lot", "ft_gain_err_ppm")]
print(lots.head())
"""
TASKS = [
    (r"""**Task 1 (distances).** Write `zscore(X)` (each column minus its mean, divided by its sample sd, `ddof=1`), `corr_dist(a, b)` $= 1 - r_{ab}$ (Pearson) and `mahal(a, b, S)` $= \sqrt{(\mathbf a-\mathbf b)^\top\mathbf S^{-1}(\mathbf a-\mathbf b)}$ (Part 2.1). Use `np.linalg.solve`, not an explicit inverse.""",
     "def zscore(X):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef corr_dist(a, b):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef mahal(a, b, S):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def zscore(X):\n    X = np.asarray(X, float)\n    return (X - X.mean(0)) / X.std(0, ddof=1)\n\n\ndef corr_dist(a, b):\n    return 1.0 - np.corrcoef(a, b)[0, 1]\n\n\ndef mahal(a, b, S):\n    d = np.asarray(a, float) - np.asarray(b, float)\n    return float(np.sqrt(d @ np.linalg.solve(S, d)))",
     r"""Xz = zscore(X)
check_array("T1 zscore", Xz, (X - X.mean(0)) / X.std(0, ddof=1), tol=1e-9)
_S = np.cov(Xz.T)
check("T1 corr_dist", corr_dist(X[:, 0], X[:, 1]), pdist(X[:, :2].T, "correlation")[0], tol=1e-9)
check("T1 mahal", mahal(Xz[0], Xz[1], _S), pdist(Xz[:2], "mahalanobis", VI=np.linalg.inv(_S))[0], tol=1e-8)"""),
    (r"""**Task 2 (linkage between two groups).** Write `cluster_dist(D, A, B, method)` for `method` in `"single"`, `"complete"`, `"average"`: `D` is a square distance matrix, `A` and `B` are lists of row indices (Part 2.2). Then compute `d_avg` = the average-linkage distance between lots 0-4 and lots 10-14 on the z-scored data.""",
     "def cluster_dist(D, A, B, method):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nD = squareform(pdist(Xz))\nd_avg = None",
     "def cluster_dist(D, A, B, method):\n    sub = D[np.ix_(A, B)]\n    return float({\"single\": sub.min(), \"complete\": sub.max(), \"average\": sub.mean()}[method])\n\n\nD = squareform(pdist(Xz))\nd_avg = cluster_dist(D, list(range(5)), list(range(10, 15)), \"average\")",
     r"""_D = squareform(pdist(Xz))
_sub = _D[np.ix_(range(3), range(20, 24))]
check("T2 single", cluster_dist(_D, [0, 1, 2], [20, 21, 22, 23], "single"), _sub.min(), tol=1e-9)
check("T2 complete", cluster_dist(_D, [0, 1, 2], [20, 21, 22, 23], "complete"), _sub.max(), tol=1e-9)
check("T2 average", cluster_dist(_D, [0, 1, 2], [20, 21, 22, 23], "average"), _sub.mean(), tol=1e-9)
check("T2 d_avg", d_avg, _D[np.ix_(range(5), range(10, 15))].mean(), tol=1e-9)"""),
    (r"""**Task 3 (Ward cost).** Write `ward_cost(XA, XB)` $= \frac{n_An_B}{n_A+n_B}\lVert\mathbf c_A-\mathbf c_B\rVert^2$ (Part 2.3). Then `h_first` = the height of the **first** Ward merge on `Xz` computed from your function as $\sqrt{2\,\Delta\mathrm{SSE}}$ for the closest pair of lots.""",
     "def ward_cost(XA, XB):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nh_first = None",
     "def ward_cost(XA, XB):\n    XA, XB = np.atleast_2d(XA), np.atleast_2d(XB)\n    na, nb = len(XA), len(XB)\n    return float(na * nb / (na + nb) * np.sum((XA.mean(0) - XB.mean(0)) ** 2))\n\n\n_Dd = squareform(pdist(Xz)) + np.diag(np.full(len(Xz), np.inf))\n_i, _j = np.unravel_index(np.argmin(_Dd), _Dd.shape)\nh_first = np.sqrt(2 * ward_cost(Xz[_i], Xz[_j]))",
     r"""_sse = lambda M: ((M - M.mean(0)) ** 2).sum()
_A, _B = Xz[:4], Xz[10:13]
check("T3 ward_cost = SSE(A u B) - SSE(A) - SSE(B)", ward_cost(_A, _B), _sse(np.r_[_A, _B]) - _sse(_A) - _sse(_B), tol=1e-9)
check("T3 h_first", h_first, linkage(Xz, "ward")[0, 2], tol=1e-9)"""),
    (r"""**Task 4 (the agglomerative loop).** Write `my_linkage(D, method)` for `"single"`, `"complete"`, `"average"` returning the scipy-format matrix `Z` of shape $(n-1, 4)$: columns = id of the first group, id of the second group (smaller id first), merge height, size of the new group. The new group created at step $s$ gets id $n+s$ (Part 3; use the Lance-Williams update of Part 2.4).""",
     "def my_linkage(D, method=\"average\"):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def my_linkage(D, method=\"average\"):\n    n = D.shape[0]\n    M = np.array(D, float)\n    np.fill_diagonal(M, np.inf)\n    ids, size, alive = list(range(n)), np.ones(n), np.ones(n, bool)\n    Z = np.zeros((n - 1, 4))\n    for s in range(n - 1):\n        sub = np.where(alive[:, None] & alive[None, :], M, np.inf)\n        a, b = np.unravel_index(np.argmin(sub), sub.shape)\n        h, na, nb = sub[a, b], size[a], size[b]\n        for k in np.flatnonzero(alive):\n            if k in (a, b):\n                continue\n            if method == \"single\":\n                d = min(M[a, k], M[b, k])\n            elif method == \"complete\":\n                d = max(M[a, k], M[b, k])\n            else:\n                d = (na * M[a, k] + nb * M[b, k]) / (na + nb)\n            M[a, k] = M[k, a] = d\n        Z[s] = [min(ids[a], ids[b]), max(ids[a], ids[b]), h, na + nb]\n        ids[a], size[a] = n + s, na + nb\n        alive[b] = False\n    return Z",
     r"""for _m in ["single", "complete", "average"]:
    _Zo, _Zs = my_linkage(squareform(pdist(Xz)), _m), linkage(Xz, _m)
    check_array(f"T4 {_m} merge heights", np.sort(_Zo[:, 2]), np.sort(_Zs[:, 2]), tol=1e-9)
    check(f"T4 {_m} same 3 clusters", adjusted_rand_score(fcluster(_Zo, 3, "maxclust"), fcluster(_Zs, 3, "maxclust")), 1.0, tol=1e-9)"""),
    (r"""**Task 5 (cutting).** Write `n_clusters_at(Z, h)`: the number of clusters when the tree is cut at height `h` (only merges with height $\le h$ are performed, so each one reduces the count by 1). Then `k_ward4` = the number of clusters of the Ward tree of `Xz` cut at $h = 4$.""",
     "def n_clusters_at(Z, h):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nk_ward4 = None",
     "def n_clusters_at(Z, h):\n    return int(len(Z) + 1 - np.sum(Z[:, 2] <= h))\n\n\nk_ward4 = n_clusters_at(linkage(Xz, \"ward\"), 4.0)",
     r"""_Zw = linkage(Xz, "ward")
check_function("T5 n_clusters_at", lambda h: n_clusters_at(_Zw, h), [((h,), int(fcluster(_Zw, h, "distance").max())) for h in [0.5, 1.5, 3.0, 6.0, 50.0]])
check("T5 k_ward4", k_ward4, int(fcluster(_Zw, 4.0, "distance").max()))"""),
    (r"""**Task 6 (cophenetic correlation).** Write `coph_corr(Z, Xs)`: build the cophenetic matrix $c(i,j)$ = height of the merge where $i$ and $j$ first join, then return the Pearson correlation between the condensed $c$ and `pdist(Xs)` (Part 2.5). Then `best_link` = the linkage among single / complete / average / ward with the highest cophenetic correlation on `Xz`.""",
     "def coph_corr(Z, Xs):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nbest_link = None",
     "def coph_corr(Z, Xs):\n    n = len(Xs)\n    C = np.zeros((n, n))\n    members = {i: [i] for i in range(n)}\n    for s in range(n - 1):\n        A, B = members.pop(int(Z[s, 0])), members.pop(int(Z[s, 1]))\n        C[np.ix_(A, B)] = Z[s, 2]\n        C[np.ix_(B, A)] = Z[s, 2]\n        members[n + s] = A + B\n    return float(np.corrcoef(squareform(C, checks=False), pdist(Xs))[0, 1])\n\n\nbest_link = max([\"single\", \"complete\", \"average\", \"ward\"], key=lambda m: coph_corr(linkage(Xz, m), Xz))",
     r"""for _m in ["single", "average", "ward"]:
    check(f"T6 coph_corr {_m}", coph_corr(linkage(Xz, _m), Xz), cophenet(linkage(Xz, _m), pdist(Xz))[0], tol=1e-9)
check("T6 best_link", best_link, max(["single", "complete", "average", "ward"], key=lambda m: cophenet(linkage(Xz, m), pdist(Xz))[0]))"""),
    (r"""**Task 7 (lot families: scaling matters).** Ward linkage, cut into $k = 3$ clusters with `fcluster(..., 3, "maxclust")`. `ari_z` = ARI between the clusters on the z-scored data and `lots["family"]`; `ari_raw` = the same on the raw `X` (Part 5).""",
     "ari_z, ari_raw = None, None   # YOUR CODE HERE",
     "ari_z = adjusted_rand_score(lots[\"family\"], fcluster(linkage(Xz, \"ward\"), 3, \"maxclust\"))\nari_raw = adjusted_rand_score(lots[\"family\"], fcluster(linkage(X, \"ward\"), 3, \"maxclust\"))",
     r"""check("T7 ari_z", ari_z, adjusted_rand_score(lots["family"], fcluster(linkage((X - X.mean(0)) / X.std(0, ddof=1), "ward"), 3, "maxclust")), tol=1e-9)
check("T7 ari_raw", ari_raw, adjusted_rand_score(lots["family"], fcluster(linkage(X, "ward"), 3, "maxclust")), tol=1e-9)
check("T7 z-scoring helps", bool(ari_z > ari_raw), True)"""),
    (r"""**Task 8 (redundant tests).** On `wide[cols]`: distance $1-|r|$ between tests, average linkage on the condensed vector, cut at height 0.5 (`criterion="distance"`). `n_groups` = number of groups; `reps` = list with, for each group in increasing group number, the test with the highest mean $|r|$ to the **other** members of its group (Part 8a; a single-test group keeps that test).""",
     "n_groups, reps = None, None   # YOUR CODE HERE",
     "_R = wide[cols].corr().to_numpy()\n_Dt = 1 - np.abs(_R)\nnp.fill_diagonal(_Dt, 0)\ngrp = fcluster(linkage(squareform(_Dt, checks=False), \"average\"), 0.5, \"distance\")\nn_groups = int(grp.max())\nreps = []\nfor g in range(1, n_groups + 1):\n    idx = np.flatnonzero(grp == g)\n    sub = np.abs(_R[np.ix_(idx, idx)])\n    reps.append(cols[idx[int(np.argmax((sub.sum(1) - 1) / max(len(idx) - 1, 1)))]])",
     r"""_R2 = wide[cols].corr().to_numpy()
_D2 = 1 - np.abs(_R2)
np.fill_diagonal(_D2, 0)
_g = fcluster(linkage(squareform(_D2, checks=False), "average"), 0.5, "distance")
check("T8 n_groups", n_groups, int(_g.max()))
_rep = []
for _k in range(1, _g.max() + 1):
    _ix = np.flatnonzero(_g == _k)
    _s = np.abs(_R2[np.ix_(_ix, _ix)])
    _rep.append(cols[_ix[int(np.argmax((_s.sum(1) - 1) / max(len(_ix) - 1, 1)))]])
check("T8 reps", "|".join(reps), "|".join(_rep))"""),
    (r"""**Task 9 (concepts).** Set each to `True` or `False`: `ward_needs_euclidean` (Ward is only meaningful with Euclidean distances), `single_chains` (single linkage tends to join groups through chains of close points), `dendrogram_proves_structure` (getting a dendrogram shows that the data contain clusters), `memory_grows_linearly` (the memory of hierarchical clustering grows linearly with $n$).""",
     "ward_needs_euclidean = None  # YOUR CODE HERE\nsingle_chains = None\ndendrogram_proves_structure = None\nmemory_grows_linearly = None",
     "ward_needs_euclidean = True\nsingle_chains = True\ndendrogram_proves_structure = False\nmemory_grows_linearly = False",
     r"""check("T9 ward_needs_euclidean", ward_needs_euclidean, True)
check("T9 single_chains", single_chains, True)
check("T9 dendrogram_proves_structure", dendrogram_proves_structure, False)
check("T9 memory_grows_linearly", memory_grows_linearly, False)"""),
]
def build(kind: str):
    head = (f"# m20 Hierarchical clustering: {kind}\n\n"
            "Data: `lots` = 30 lot fingerprints (median of 6 WS tests per lot, `X`; the hidden process family is in "
            "`lots['family']`, used only to score), and `wide` = 240 dies x 30 WS tests (`cols`) in 6 circuit blocks. "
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
