"""Generate the m24 t-SNE / UMAP notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m24.py
Idempotent: overwrites the three notebooks in modules/b3_unsupervised/m24_tsne_umap/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m15.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b3_unsupervised" / "m24_tsne_umap"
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
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.manifold._t_sne import _joint_probabilities, _kl_divergence
from sklearn.preprocessing import StandardScaler
from dslearn.data import die_param_population
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m24_tsne_umap")
use_style()
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
try:
    import umap                      # umap-learn (pip install umap-learn); the lesson still runs without it
    HAVE_UMAP = True
except ImportError:
    HAVE_UMAP = False
print("umap-learn available:", HAVE_UMAP)
GROUP_NAMES = {0: "main", 1: "site offset", 2: "process skew", 3: "excursion"}
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m24 t-SNE and UMAP: lesson
**Question the method answers:** *"I have 12 WS parametric tests per die. If I could look at all 12 dimensions at once, would I see one population, or several sub-populations hiding in it (a tester site, a process skew, a small excursion)?"* t-SNE and UMAP draw a **2-D map of the dies in which dies that are neighbours in the 12-D test space stay neighbours on the map**. They are tools for **looking**, used before formal clustering (m18-m21) and before any screen is designed.
They are the first methods of the course that do **not** fit a model you can apply to new data and do **not** preserve distances. That is the most important lesson of the module: the map shows *who is next to whom*; the size of a blob and the gap between blobs mean almost nothing.
| Part | Content |
|---|---|
| 1 | How it thinks: a neighbour-preserving map; PCA vs t-SNE on the same dies |
| 2 | The math: Gaussian affinities $p_{j\mid i}$, perplexity and the binary search for $\sigma_i$, Student-t $q_{ij}$, the KL objective (m06), the gradient derived; UMAP's fuzzy graph |
| 3 | Build it from scratch (NumPy): affinities, KL + gradient and a full t-SNE optimiser on 200 dies, matched to sklearn; UMAP's $\rho_i$, $\sigma_i$ and $(a, b)$ matched to umap-learn |
| 4 | Statistics: trustworthiness, what the KL value can and cannot tell, seed dependence, what the map does not preserve |
| 5 | Data: scaling, logs, missing values, duplicates, how many dies, PCA first |
| 6 | Library: `sklearn.manifold.TSNE` and `umap.UMAP`, every parameter explained |
| 7 | Failure modes, each with a check: clusters from pure noise, cluster size and gap, seeds, no out-of-sample transform |
| 8 | Apply to test data: spot the sub-populations of a die population, then confirm them in the original test units |
**Prerequisites:** m01 (distances, matrices), m02 (gradients, chain rule), m05 (gradient descent with momentum), m06 (entropy, KL divergence), m22 (PCA, the linear alternative).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 6. Statistical Machine Learning › K-Nearest Neighbors / Distance Metrics › p.260 (Euclidean distance on unscaled or correlated variables puts more weight on some features; standardise first, Mahalanobis as the correlated alternative).
- NIST/SEMATECH e-Handbook of Statistical Methods › 1. Exploratory Data Analysis › 1.3.5.17. Detection of Outliers › p.282 (look at the data graphically before formal tests: t-SNE/UMAP are graphical EDA in many dimensions).
- Original papers (for the formulas): van der Maaten & Hinton (2008) *Visualizing data using t-SNE*, JMLR 9; McInnes, Healy & Melville (2018) *UMAP*, arXiv:1802.03426.
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
**Analogy: a seating plan.** You must seat 200 wedding guests at round tables so that people who know each other well sit close. Friends end up at the same table, families at neighbouring tables. But the plan does not tell you *how far apart* two tables are in real life, and a table of 10 close friends takes as much floor space as a table of 10 people who barely know each other. t-SNE does exactly that with dies: "knowing each other" = being near in the 12-D space of WS test readings.
**Why not just PCA (m22)?** PCA projects onto the 2 directions of largest variance: it is linear and preserves large distances. A small sub-population that differs from the rest on a few tests (a tester site, a small excursion) can be invisible in the first two principal components because its difference carries little of the total variance. t-SNE ignores large distances and concentrates on keeping each die's **near neighbours** near.
Below: 300 dies with 12 correlated WS tests and four hidden groups (the generator tells us the truth in `group`; a real lot would not).
"""),
code(r"""
df = die_param_population(300, seed=1)
TESTS = df.attrs["tests"]
X = StandardScaler().fit_transform(df[TESTS])        # every test in units of its own standard deviation
grp = df["group"].to_numpy()
print(df[TESTS].head(3).round(2))
print("hidden group sizes:", {GROUP_NAMES[k]: int(v) for k, v in zip(*np.unique(grp, return_counts=True))})
Z_pca = PCA(2).fit_transform(X)
Z_tsne = TSNE(perplexity=30, init="pca", random_state=0).fit_transform(X)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, Z, title in [(axes[0], Z_pca, "PCA (linear, keeps large distances)"),
                     (axes[1], Z_tsne, "t-SNE, perplexity 30 (keeps neighbours)")]:
    for k in range(4):
        ax.scatter(Z[grp == k, 0], Z[grp == k, 1], s=12, label=GROUP_NAMES[k])
    ax.set(title=title, xticks=[], yticks=[])
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print("trustworthiness (share of map neighbours that are true 12-D neighbours, 1 = perfect):")
print("  PCA  :", round(trustworthiness(X, Z_pca, n_neighbors=10), 3))
print("  t-SNE:", round(trustworthiness(X, Z_tsne, n_neighbors=10), 3))
"""),
md(r"""
**Read the picture.** The colours are the hidden truth; t-SNE never saw them. On the t-SNE map the four groups form separate islands; on the PCA map the small groups overlap the main population. The axes have no units and no meaning (they are not tests), which is why the ticks are removed. The trustworthiness score is defined in Part 4.
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math
### 2.1 Notation
$n$ dies, each a vector $x_i \in \mathbb{R}^D$ of $D$ standardised test readings. We look for map points $y_i \in \mathbb{R}^2$. $d_{ij} = \lVert x_i - x_j\rVert$ is the distance in the test space, $\lVert y_i - y_j \rVert$ the distance on the map.
### 2.2 High-dimensional affinities: a Gaussian around every die
For die $i$, turn distances into a probability distribution over the other dies: "if die $i$ had to pick a neighbour, with probability proportional to a Gaussian density centred on $x_i$":
$$p_{j\mid i} = \frac{\exp\!\left(-d_{ij}^2 / 2\sigma_i^2\right)}{\sum_{k \neq i}\exp\!\left(-d_{ik}^2 / 2\sigma_i^2\right)}, \qquad p_{i\mid i} = 0, \qquad \sum_{j} p_{j\mid i} = 1.$$
Write $\beta_i = 1/(2\sigma_i^2)$ (the *precision*). Close dies get large $p_{j\mid i}$, far dies essentially 0. The width $\sigma_i$ is **different for every die**: in a dense region (the main population) it is small, in a sparse region (an excursion) it is large. That is how t-SNE adapts to density, and also why the map loses density information (Part 4).
### 2.3 Perplexity: the "effective number of neighbours"
The Shannon entropy (m06) of row $i$, in bits, is $H(P_i) = -\sum_j p_{j\mid i}\log_2 p_{j\mid i}$. The **perplexity** is
$$\mathrm{Perp}(P_i) = 2^{H(P_i)}.$$
If die $i$ spread its probability uniformly over exactly $k$ neighbours, $H = \log_2 k$ and $\mathrm{Perp} = k$. So perplexity is a smooth "number of neighbours each die listens to". The user chooses one perplexity (typically 5-50); t-SNE then finds, for **each** die, the $\sigma_i$ that gives that perplexity.
**The binary search for $\sigma_i$.** As $\beta_i$ grows ($\sigma_i$ shrinks) the Gaussian narrows, the distribution concentrates on the nearest die and $H$ falls monotonically from $\log_2(n-1)$ to 0. A monotone function can be inverted by bisection:
1. start with $\beta = 1$, $\beta_{\min} = -\infty$, $\beta_{\max} = +\infty$;
2. compute $H(\beta)$; if $|H - \log \mathrm{Perp}| <$ tol, stop;
3. if $H$ is too large (too many neighbours), the Gaussian is too wide: $\beta_{\min} \leftarrow \beta$ and $\beta \leftarrow 2\beta$ (or the midpoint if $\beta_{\max}$ is known);
4. otherwise $\beta_{\max} \leftarrow \beta$ and $\beta \leftarrow \beta/2$ (or the midpoint); go to 2.
(sklearn compares entropies in nats, $\ln \mathrm{Perp}$; the condition is the same.)
### 2.4 Symmetric joint affinities
$p_{j\mid i} \neq p_{i\mid j}$ in general (different $\sigma$). t-SNE uses one symmetric joint distribution over **pairs**:
$$p_{ij} = \frac{p_{j\mid i} + p_{i\mid j}}{2n}, \qquad \sum_{i \neq j} p_{ij} = 1.$$
Each die then contributes at least $\sum_j p_{ij} > 1/(2n)$, so even an isolated die (an outlier) is attached to the map.
### 2.5 Low-dimensional similarities: a Student-t with one degree of freedom
On the map the similarity is a **heavy-tailed** Student-t (Cauchy) kernel, normalised over all pairs:
$$q_{ij} = \frac{\left(1 + \lVert y_i - y_j\rVert^2\right)^{-1}}{\sum_{k \neq l}\left(1 + \lVert y_k - y_l\rVert^2\right)^{-1}}.$$
**Why heavy tails (the crowding problem).** In 12-D a die can have many neighbours all at about the same moderate distance; a 2-D map has far less room at moderate distances. With a Gaussian on the map too (the older "SNE"), moderate neighbours get squashed onto the centre. The t-kernel decays like $1/r^2$, so a pair with a *moderate* $p_{ij}$ can sit *much further away* on the map and still get the same $q_{ij}$: clusters separate, gaps open up, and those gaps are exaggerated by construction.
### 2.6 The objective: KL divergence (m06)
$$C = \mathrm{KL}(P\,\Vert\,Q) = \sum_{i \neq j} p_{ij}\,\log\frac{p_{ij}}{q_{ij}}.$$
KL is asymmetric (m06): a pair with large $p_{ij}$ (true neighbours) placed far apart (small $q_{ij}$) costs a lot; a pair with small $p_{ij}$ placed close costs little. **So t-SNE strongly preserves local neighbourhoods and does not care about large distances.**
### 2.7 The gradient, derived step by step
Write $w_{ij} = (1 + \lVert y_i - y_j\rVert^2)^{-1}$ and $Z = \sum_{k\neq l} w_{kl}$, so $q_{ij} = w_{ij}/Z$. Since $\sum p_{ij} = 1$,
$$C = \sum_{k\neq l} p_{kl}\log p_{kl} - \sum_{k\neq l} p_{kl}\log w_{kl} + \log Z.$$
The first term does not depend on $y$. Differentiate the others with respect to $y_i$. Only pairs containing $i$ depend on $y_i$, each pair appears twice ($kl = ij$ and $kl = ji$), and
$$\frac{\partial w_{ij}}{\partial y_i} = -w_{ij}^2\cdot 2(y_i - y_j), \qquad \frac{\partial \log w_{ij}}{\partial y_i} = -2\,w_{ij}(y_i - y_j).$$
Second term: $-\sum_{kl}p_{kl}\,\partial\log w_{kl}/\partial y_i = 2\sum_j 2\,p_{ij}w_{ij}(y_i-y_j) = 4\sum_j p_{ij}w_{ij}(y_i - y_j)$.
Third term: $\partial\log Z/\partial y_i = \frac{1}{Z}\sum_{kl}\partial w_{kl}/\partial y_i = \frac{1}{Z}\,2\sum_j\left(-2w_{ij}^2(y_i-y_j)\right) = -4\sum_j q_{ij}w_{ij}(y_i - y_j)$.
Adding them:
$$\boxed{\;\frac{\partial C}{\partial y_i} = 4\sum_{j}\left(p_{ij} - q_{ij}\right)\left(1 + \lVert y_i - y_j\rVert^2\right)^{-1}\left(y_i - y_j\right)\;}$$
**Read it as springs.** Each other die $j$ pulls $y_i$ towards it if $p_{ij} > q_{ij}$ (they should be closer) and pushes it away if $p_{ij} < q_{ij}$; the factor $w_{ij}$ weakens the spring at long range. Gradient descent (m05) moves every map point against this force.
### 2.8 The optimiser (the tricks that make it work)
- **Initialisation:** tiny random points $\mathcal N(0, 10^{-4})$ (original) or the PCA projection scaled to small spread (sklearn default `init="pca"`, more reproducible).
- **Early exaggeration:** for the first 250 iterations use $\alpha p_{ij}$ with $\alpha = 12$: the attractive forces dominate, clusters form tight and can move past each other.
- **Momentum** (m05): $\Delta y^{(t)} = \mu\,\Delta y^{(t-1)} - \eta\, g_i \odot \nabla C$, with $\mu = 0.5$ during exaggeration and $0.8$ afterwards.
- **Adaptive gains** $g$ (delta-bar-delta): $+0.2$ when the gradient changes sign, $\times 0.8$ otherwise, floored at 0.01.
- **Learning rate** $\eta$: 10-1000; sklearn's `"auto"` uses $\max(n/(4\alpha), 50)$.
### 2.9 UMAP in one page (conceptually)
UMAP (Uniform Manifold Approximation and Projection) has the same idea, *build a neighbour graph in high-D, then lay out a low-D graph that matches it*, with different choices:
1. **k-nearest-neighbour graph** with `n_neighbors` $= k$ (the analogue of perplexity).
2. **Fuzzy memberships** of each edge, from die $i$'s point of view: $\rho_i$ = distance to the nearest neighbour (so every die is connected to at least one other with weight 1), and $\sigma_i$ solved by bisection so that
$$\sum_{j=1}^{k}\exp\!\left(-\frac{\max(0,\,d_{ij} - \rho_i)}{\sigma_i}\right) = \log_2 k, \qquad v_{j\mid i} = \exp\!\left(-\frac{\max(0,\,d_{ij} - \rho_i)}{\sigma_i}\right).$$
3. **Fuzzy union** (symmetrise): $v_{ij} = v_{j\mid i} + v_{i\mid j} - v_{j\mid i}v_{i\mid j}$ (the probability that at least one of the two directed edges exists).
4. **Low-D membership** $w_{ij} = \left(1 + a\lVert y_i - y_j\rVert^{2b}\right)^{-1}$, a smooth version of "1 if closer than `min_dist`, then decaying"; $(a, b)$ are fitted by least squares to that curve from `min_dist`.
5. **Objective: fuzzy-set cross-entropy** (m06) between the two graphs, optimised by stochastic gradient descent on edges with negative sampling:
$$C_{\text{UMAP}} = \sum_{i<j}\left[v_{ij}\log\frac{v_{ij}}{w_{ij}} + (1 - v_{ij})\log\frac{1 - v_{ij}}{1 - w_{ij}}\right].$$
The second term (a *repulsion* for non-edges) gives UMAP more global structure than t-SNE; it is also faster and has a `transform` for new dies. The same warnings about sizes and gaps apply.
"""),
code(r"""
D2 = squareform(pdist(X, "sqeuclidean"))      # squared distances, as t-SNE uses them
i0 = int(np.argmax(grp == 3))                 # one die of the small excursion group
d0 = np.delete(D2[i0], i0)
betas = np.logspace(-3, 2, 200)
def row_entropy_bits(d, beta):
    w = np.exp(-(d - d.min()) * beta)          # subtracting the minimum only rescales: same p after normalising
    p = w / w.sum()
    return -(p * np.log2(np.maximum(p, 1e-300))).sum()
Hs = np.array([row_entropy_bits(d0, b) for b in betas])
fig, ax = new_figure(f"Die {i0}: entropy falls monotonically as the Gaussian narrows", r"precision $\beta_i = 1/(2\sigma_i^2)$", "perplexity $2^H$")
ax.semilogx(betas, 2 ** Hs)
for perp in [5, 30]:
    ax.axhline(perp, ls="--", color="grey")
    ax.text(betas[0], perp * 1.05, f"perplexity {perp}", fontsize=8)
ax.set_yscale("log")
plt.show()
print("perplexity ranges from", round(2 ** Hs[0], 1), "(beta small: all", len(d0), "dies equally likely) to", round(2 ** Hs[-1], 2), "(only the nearest die)")
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Four pieces, each matched to the library:
1. `cond_p`: the binary search for every $\beta_i$ and the conditional $p_{j\mid i}$; then the joint $p_{ij}$, matched to sklearn's internal `_joint_probabilities`.
2. `kl_grad`: the KL objective and the boxed gradient, matched to sklearn's internal `_kl_divergence` and to finite differences.
3. `tsne`: the optimiser of 2.8 on 300 dies, compared with `sklearn.manifold.TSNE(method="exact")` by trustworthiness (two t-SNE runs never give the same picture, so the comparison is qualitative).
4. UMAP's $\rho_i$, $\sigma_i$ and $(a, b)$, matched to umap-learn's `smooth_knn_dist` and `find_ab_params`.
"""),
code(r"""
def cond_p(D2, perplexity, tol=1e-5, max_iter=100):
    # D2: (n, n) squared distances. Returns P_cond (n, n) with rows p_{j|i}, and beta (n,)
    n = D2.shape[0]
    P = np.zeros((n, n))
    beta = np.ones(n)
    target = np.log(perplexity)                # entropy in nats, as sklearn
    for i in range(n):
        d = np.delete(D2[i], i)
        lo, hi, b = -np.inf, np.inf, 1.0
        for _ in range(max_iter):
            w = np.exp(-(d - d.min()) * b)
            p = w / w.sum()
            H = -(p * np.log(np.maximum(p, 1e-300))).sum()
            if abs(H - target) < tol:
                break
            if H > target:                     # too many neighbours: narrow the Gaussian
                lo = b
                b = b * 2 if hi == np.inf else 0.5 * (b + hi)
            else:
                hi = b
                b = b / 2 if lo == -np.inf else 0.5 * (b + lo)
        P[i, np.arange(n) != i] = p
        beta[i] = b
    return P, beta
def joint_p(D2, perplexity):
    Pc, beta = cond_p(D2, perplexity)
    return (Pc + Pc.T) / (2 * D2.shape[0]), beta
P, beta = joint_p(D2, 30.0)
P_sk = squareform(_joint_probabilities(D2.astype(np.float32), 30.0, 0))
check_array("joint P matches sklearn _joint_probabilities", P, P_sk, tol=1e-7)
sigma = np.sqrt(1 / (2 * beta))
print("sigma_i (in standardised units): main group median", round(np.median(sigma[grp == 0]), 3),
      "| excursion group median", round(np.median(sigma[grp == 3]), 3))
print("sum of P =", round(P.sum(), 6), "; smallest row sum", round(P.sum(1).min(), 5), ">= 1/(2n) =", round(1 / (2 * len(P)), 5))
"""),
code(r"""
def kl_grad(Y, P):
    # KL(P||Q) and its gradient (n, 2) for a map Y (n, 2)
    d2 = squareform(pdist(Y, "sqeuclidean"))
    W = 1.0 / (1.0 + d2)
    np.fill_diagonal(W, 0.0)
    Q = W / W.sum()
    kl = float(np.sum(P * np.log(np.maximum(P, 1e-12) / np.maximum(Q, 1e-12))))
    M = (P - Q) * W                            # spring strength of every pair
    G = 4.0 * (np.diag(M.sum(1)) - M) @ Y      # = 4 sum_j M_ij (y_i - y_j), written as one matrix product
    return kl, G, Q
rng = np.random.default_rng(0)
Y0 = rng.normal(0, 1.0, (len(P), 2))
kl0, G0, _ = kl_grad(Y0, P)
kl_sk, g_sk = _kl_divergence(Y0.ravel(), squareform(P, checks=False), 1, len(P), 2)
check("KL matches sklearn _kl_divergence", kl0, float(kl_sk), tol=1e-8)
check_array("gradient matches sklearn", G0.ravel(), g_sk, tol=1e-9)
h = 1e-6
E = np.zeros_like(Y0)
E[5, 1] = h
fd = (kl_grad(Y0 + E, P)[0] - kl_grad(Y0 - E, P)[0]) / (2 * h)
check("gradient matches a finite difference", G0[5, 1], fd, tol=1e-5)
"""),
code(r"""
def tsne(P, n_iter=1000, lr=200.0, exag=12.0, n_exag=250, seed=0, Y_init=None, every=25):
    n = P.shape[0]
    Y = np.random.default_rng(seed).normal(0, 1e-4, (n, 2)) if Y_init is None else Y_init.copy()
    update = np.zeros_like(Y)
    gains = np.ones_like(Y)
    history = []
    for it in range(n_iter):
        early = it < n_exag
        kl, G, _ = kl_grad(Y, P * exag if early else P)
        same_sign = update * G > 0             # delta-bar-delta: grow the gain when the direction flips
        gains = np.where(same_sign, gains * 0.8, gains + 0.2).clip(0.01)
        update = (0.5 if early else 0.8) * update - lr * gains * G
        Y = Y + update
        if it % every == 0 or it == n_iter - 1:
            history.append((it, kl_grad(Y, P)[0]))
    return Y, np.array(history)
Y_own, hist = tsne(P, n_iter=1000, lr=200.0, seed=0)
sk = TSNE(perplexity=30, method="exact", init="random", learning_rate=200.0, max_iter=1000, random_state=0).fit(X)
tw_own = trustworthiness(X, Y_own, n_neighbors=10)
tw_sk = trustworthiness(X, sk.embedding_, n_neighbors=10)
print(f"final KL: ours {hist[-1, 1]:.3f}  sklearn {sk.kl_divergence_:.3f}")
print(f"trustworthiness (k=10): ours {tw_own:.3f}  sklearn {tw_sk:.3f}  PCA {trustworthiness(X, Z_pca, n_neighbors=10):.3f}")
check("our t-SNE is about as trustworthy as sklearn's", bool(abs(tw_own - tw_sk) < 0.03), True)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(hist[:, 0], hist[:, 1])
axes[0].axvline(250, ls="--", color="grey")
axes[0].set(title="KL(P||Q) during our optimisation", xlabel="iteration", ylabel="KL (nats)")
axes[0].text(260, hist[:, 1].max() * 0.9, "end of early exaggeration", fontsize=8)
for ax, Z, title in [(axes[1], Y_own, "our NumPy t-SNE"), (axes[2], sk.embedding_, "sklearn TSNE (exact)")]:
    for k in range(4):
        ax.scatter(Z[grp == k, 0], Z[grp == k, 1], s=10, label=GROUP_NAMES[k])
    ax.set(title=title, xticks=[], yticks=[])
axes[2].legend(fontsize=8)
plt.tight_layout()
plt.show()
"""),
md(r"""
The two maps are different pictures (rotation, mirror, positions of islands) but the same **neighbourhood structure**: the same four islands, the same trustworthiness. That is the correct way to compare t-SNE runs.
### 3.4 UMAP's building blocks
We compute $\rho_i$ and $\sigma_i$ for $k = 15$ by bisection (2.9 step 2) and fit $(a, b)$ for `min_dist = 0.1` by least squares on the target curve $\Phi(r) = 1$ for $r \le$ min_dist and $e^{-(r - \text{min\_dist})}$ beyond (umap-learn uses `spread = 1`).
"""),
code(r"""
from scipy.optimize import curve_fit
from sklearn.neighbors import NearestNeighbors
k_nb = 15
dist_k, idx_k = NearestNeighbors(n_neighbors=k_nb).fit(X).kneighbors(X)   # column 0 is the die itself (distance 0)
def umap_rho_sigma(dist_k, tol=1e-5, max_iter=64):
    k = dist_k.shape[1]
    rho = dist_k[:, 1]
    target = np.log2(k)
    sig = np.zeros(len(dist_k))
    for i in range(len(dist_k)):
        lo, hi, s = 0.0, np.inf, 1.0
        for _ in range(max_iter):
            v = np.exp(-np.maximum(dist_k[i, 1:] - rho[i], 0.0) / s).sum()
            if abs(v - target) < tol:
                break
            if v > target:
                hi = s
                s = 0.5 * (lo + hi)
            else:
                lo = s
                s = s * 2 if hi == np.inf else 0.5 * (lo + hi)
        sig[i] = s
    return rho, sig
rho, sig_u = umap_rho_sigma(dist_k)
def fit_ab(min_dist, spread=1.0):
    r = np.linspace(0, 3 * spread, 300)
    target = np.where(r < min_dist, 1.0, np.exp(-(r - min_dist) / spread))
    (a, b), _ = curve_fit(lambda r, a, b: 1.0 / (1.0 + a * r ** (2 * b)), r, target)
    return a, b
a_own, b_own = fit_ab(0.1)
if HAVE_UMAP:
    from umap.umap_ import smooth_knn_dist, find_ab_params
    sig_lib, rho_lib = smooth_knn_dist(dist_k.astype(np.float32), float(k_nb))
    check_array("UMAP rho matches umap-learn", rho, rho_lib, tol=1e-5)
    check("UMAP sigma matches umap-learn (largest relative difference < 1e-4)", bool(np.max(np.abs(sig_u / sig_lib - 1)) < 1e-4), True)
    a_lib, b_lib = find_ab_params(1.0, 0.1)
    check_array("UMAP (a, b) for min_dist = 0.1 match find_ab_params", [a_own, b_own], [a_lib, b_lib], tol=1e-3)
else:
    print("umap-learn not installed: skipped the comparison with the library (pip install umap-learn)")
print(f"a = {a_own:.4f}, b = {b_own:.4f};  median rho {np.median(rho):.3f}, median sigma {np.median(sig_u):.3f}")
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
### 4.1 Trustworthiness: did the map invent neighbours?
For each die take its $k$ nearest neighbours **on the map**; some of them may not be among its $k$ nearest in the test space. If $r(i, j)$ is the rank of $j$ among the neighbours of $i$ in the original space, and $U_k(i)$ the map neighbours that are not true neighbours,
$$T(k) = 1 - \frac{2}{nk(2n - 3k - 1)}\sum_{i=1}^{n}\sum_{j \in U_k(i)}\bigl(r(i, j) - k\bigr) \in [0, 1].$$
$T = 1$: every map neighbour is a true neighbour. It penalises "false neighbours" by how wrong they are. We code it and match `sklearn.manifold.trustworthiness`.
"""),
code(r"""
def trust(X, Z, k=10):
    n = len(X)
    rank_hd = np.argsort(np.argsort(squareform(pdist(X)), axis=1), axis=1)   # rank 0 = itself
    nn_ld = np.argsort(squareform(pdist(Z)), axis=1)[:, 1:k + 1]
    r = rank_hd[np.arange(n)[:, None], nn_ld]
    pen = np.where(r > k, r - k, 0).sum()
    return 1 - 2.0 / (n * k * (2 * n - 3 * k - 1)) * pen
check("trustworthiness matches sklearn", trust(X, Y_own, 10), trustworthiness(X, Y_own, n_neighbors=10), tol=1e-9)
"""),
md(r"""
### 4.2 The KL value is not a quality score across settings
The final KL can be compared between **runs with the same perplexity** (lower = better fit of the same $P$). Across perplexities it is meaningless: a different perplexity is a different $P$, i.e. a different question. Larger perplexity usually gives a *lower* KL but not a better map.
### 4.3 Seed dependence
The objective is non-convex: different seeds converge to different local minima. Islands that appear in every seed are real neighbourhood structure; an island that appears in one seed only is not. Below: the trustworthiness and the share of dies whose 10 map neighbours are mostly from their own hidden group, over 5 seeds.
"""),
code(r"""
def own_group_share(Z, grp, k=10):
    nn = np.argsort(squareform(pdist(Z)), axis=1)[:, 1:k + 1]
    return float((grp[nn] == grp[:, None]).mean())
rows = []
for s in range(5):
    Zs = TSNE(perplexity=30, init="random", random_state=s).fit_transform(X)
    rows.append({"seed": s, "trustworthiness": trustworthiness(X, Zs, n_neighbors=10),
                 "map neighbours from own group": own_group_share(Zs, grp)})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("12-D neighbours from own group (the ceiling):", round(own_group_share(X, grp), 3))
"""),
md(r"""
The pictures differ between seeds; these two numbers barely move. Judge structure by such seed-stable numbers, never by one picture.
### 4.4 What the map does NOT preserve
- **Cluster size:** each die has about Perp effective neighbours whatever the local density, because $\sigma_i$ adapts. A tight excursion and a broad main population come out with similar spread.
- **Distances between clusters:** the heavy tails of $q_{ij}$ push separated groups apart by an arbitrary amount; with large perplexity some global order survives, but a gap twice as wide does **not** mean twice as different.
- **Density and counts by area:** a dense island is not denser in test space.
The check below makes this concrete: three groups, one 10x tighter than the others, and one placed 5x further away.
"""),
code(r"""
rng = np.random.default_rng(3)
A = rng.normal(0, 1.0, (100, 10))
B = rng.normal(0, 0.1, (100, 10)) + np.r_[8, np.zeros(9)]      # 10x tighter
C = rng.normal(0, 1.0, (100, 10)) + np.r_[40, np.zeros(9)]     # 5x further from A than B is
X3 = np.vstack([A, B, C])
g3 = np.repeat([0, 1, 2], 100)
Z3 = TSNE(perplexity=30, random_state=0).fit_transform(X3)
def spread(Z):
    return np.sqrt(((Z - Z.mean(0)) ** 2).sum(1)).mean()
cen = np.array([Z3[g3 == k].mean(0) for k in range(3)])
print("spread in 10-D (A, B, C):", [round(spread(X3[g3 == k]), 2) for k in range(3)])
print("spread on map  (A, B, C):", [round(spread(Z3[g3 == k]), 2) for k in range(3)])
print("10-D centre distance A-B = 8, A-C = 40; map distance A-B =", round(np.linalg.norm(cen[0] - cen[1]), 1),
      ", A-C =", round(np.linalg.norm(cen[0] - cen[2]), 1))
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what t-SNE / UMAP need
| Item | What to do | Why |
|---|---|---|
| Scale | Standardise every test ($z = (x - \bar x)/s$, or robust: median / MAD) | Distances in mV and in nA are not comparable; the test with the largest numbers would decide all neighbourhoods (PSDS › Ch. 6 › Distance Metrics › p.260). |
| Skewed tests | log10 of leakage / currents before scaling | One die with 100x leakage would otherwise dominate every distance. |
| Hard outliers | Clip at e.g. $\pm 6$ robust sigma, or remove opens/shorts first | A single die with a reading of 1e9 compresses all the others into one dot. |
| Missing values | Impute (median) or drop the test; never leave NaN | Distances are undefined; stop-on-fail NaNs also mark failing dies: drop those dies or analyse them separately. |
| Duplicates | Remove exact duplicate rows (retests) | Duplicates have distance 0 and distort $\sigma_i$. |
| Many tests | PCA to about 30-50 components first | Removes noise dimensions and speeds up; standard practice. |
| Constant tests | Drop | Zero variance: cannot be standardised. |
| Number of dies | Hundreds to a few hundred thousand; exact t-SNE is $O(n^2)$, Barnes-Hut $O(n\log n)$; UMAP is faster | For a wafer (~1-20k dies) use Barnes-Hut or UMAP; subsample for a first look. |
| What NOT to put in | The label you want to explain (FT bin), lot id, x/y | You want to see whether the *parametrics* separate; colour the map by those columns afterwards. |
"""),
code(r"""
raw = df[TESTS].to_numpy()
Z_raw = TSNE(perplexity=30, random_state=0).fit_transform(raw)
print("test std devs (raw units):", dict(zip(TESTS, raw.std(0).round(2))))
print("trustworthiness of the raw-unit map in the STANDARDISED space:", round(trustworthiness(X, Z_raw, n_neighbors=10), 3),
      " vs standardised map:", round(trustworthiness(X, Z_tsne, n_neighbors=10), 3))
print("own-group neighbour share: raw", round(own_group_share(Z_raw, grp), 3), " standardised", round(own_group_share(Z_tsne, grp), 3))
print("without scaling, gain_err_ppm (sd ~70) and vos_uv (sd ~35) decide the neighbourhoods; ileak (sd 0.2) is ignored")
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version
### 6.1 `sklearn.manifold.TSNE`
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_components` | dimension of the map | 2 | it is for looking; 3 is hard to read |
| `perplexity` | effective number of neighbours each die listens to | 30 (try 5, 30, 50) | must be < n; small = only very local structure (and fake clumps), large = more global structure, slower |
| `early_exaggeration` | how much the attraction is boosted at the start | 12 (default) | lets clusters form and move past each other |
| `learning_rate` | step size $\eta$ | `"auto"` | = max(n/48, 50); too small: stuck in a ball; too large: dies scatter like a 'ball of noise' |
| `max_iter` | number of optimisation steps (older versions: `n_iter`) | 1000 (default) | check that KL has flattened; at least 250 |
| `init` | starting positions | `"pca"` | more reproducible and keeps some global layout; `"random"` = original algorithm |
| `method` | gradient computation | `"barnes_hut"` (default) | $O(n\log n)$ approximation, fine for n > 1000; `"exact"` for small n or teaching |
| `angle` | Barnes-Hut accuracy | 0.5 | smaller = more exact and slower |
| `metric` | distance in the test space | `"euclidean"` on standardised data | `"cosine"` for profile shapes |
| `random_state` | seed | fix it (e.g. 0) | otherwise every run is a different picture |
| `n_jobs` | CPU cores for neighbour search | -1 | speed only |
There is **no `transform` method**: a new die cannot be placed on an existing map.
### 6.2 `umap.UMAP` (package `umap-learn`)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_neighbors` | size of the neighbourhood (like perplexity) | 15 (try 5-50) | small = local detail, can split one population; large = global layout |
| `min_dist` | how tightly dies may be packed on the map | 0.1 | 0 = dense clumps (good before clustering), 0.5-1 = even spread (good for seeing gradients) |
| `n_components` | map dimension | 2 | for clustering on UMAP output, 5-10 is used |
| `metric` | distance in the test space | `"euclidean"` on standardised data | as for t-SNE |
| `spread` | scale of the embedded points (with min_dist) | 1.0 | rarely changed |
| `n_epochs` | optimisation passes over the edges | None (auto: 500 for small data) | more = more stable |
| `init` | starting layout | `"spectral"` | uses the graph Laplacian: keeps global structure |
| `random_state` | seed | fix it | reproducible; note that a fixed seed disables parallelism |
UMAP has `transform(X_new)`: new dies can be mapped onto an existing embedding (approximately).
"""),
code(r"""
if HAVE_UMAP:
    rows = []
    for nn_ in [5, 15, 50]:
        for md_ in [0.0, 0.5]:
            Zu = umap.UMAP(n_neighbors=nn_, min_dist=md_, random_state=0).fit_transform(X)
            rows.append({"n_neighbors": nn_, "min_dist": md_, "trustworthiness": trustworthiness(X, Zu, n_neighbors=10),
                         "own-group share": own_group_share(Zu, grp)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    Z_umap = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X)
else:
    print("umap-learn not installed: using t-SNE only below")
    Z_umap = Z_tsne
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, Z, title in [(axes[0], Z_tsne, "t-SNE (perplexity 30)"), (axes[1], Z_umap, "UMAP (n_neighbors 15, min_dist 0.1)" if HAVE_UMAP else "UMAP not installed")]:
    for k in range(4):
        ax.scatter(Z[grp == k, 0], Z[grp == k, 1], s=10, label=GROUP_NAMES[k])
    ax.set(title=title, xticks=[], yticks=[])
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check)
### 7.1 Clusters out of pure noise (perplexity too small)
One Gaussian population, no structure at all. With perplexity 2 t-SNE breaks it into many small clumps. **Check:** rerun with perplexity 30 and with another seed; real groups survive, noise clumps do not.
"""),
code(r"""
Xn = np.random.default_rng(5).normal(size=(300, 12))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, perp in zip(axes, [2, 30]):
    Zn = TSNE(perplexity=perp, random_state=0).fit_transform(Xn)
    ax.scatter(Zn[:, 0], Zn[:, 1], s=8)
    ax.set(title=f"pure noise, perplexity {perp}", xticks=[], yticks=[])
plt.tight_layout()
plt.show()
"""),
md(r"""
### 7.2 Reading cluster size and gaps as real (see 4.4)
**Check:** for every apparent island, compute the spread and the centre of its dies **in the original test units**; compare islands there, never on the map.
### 7.3 No out-of-sample transform
**Check:** `hasattr(TSNE(), "transform")` is `False`. Refitting with the new dies added gives a *different* map; to place new dies use UMAP's `transform`, or a kNN classifier (m13) trained on the map coordinates, or better, decide in the test space.
"""),
code(r"""
print("TSNE has transform:", hasattr(TSNE(), "transform"))
if HAVE_UMAP:
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit(X[:250])
    Z_new = reducer.transform(X[250:])
    print("UMAP placed", len(Z_new), "new dies; map coordinates of the first:", Z_new[0].round(2))
"""),
md(r"""
### 7.4 Clustering the map coordinates
Running k-means on t-SNE coordinates inherits the distortions of 4.4 (and changes with the seed). **Check:** cluster in the (standardised, possibly PCA-reduced) test space (m18-m21) and use the map only to *look* at the result; or require that the clusters are stable over seeds.
### 7.5 Unscaled inputs (Part 5)
**Check:** print the standard deviation of every input; if one is 100x the others, the map is a map of that one test.
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: are there hidden sub-populations in this lot?
**Engineering question.** A lot of 600 dies has 12 WS tests that all pass their limits. Is it one population? If not, which tests separate the sub-populations, and in which units? Protocol:
1. standardise (log is not needed here: leakage is modest), map with t-SNE and UMAP, two seeds each;
2. colour the map by candidate explanations (lot, single tests);
3. mark the islands (here with a simple rule on the map, for *looking* only) and confirm them **in the original test units**: group medians and the tests with the largest standardised difference;
4. hand the confirmed groups to formal clustering (m18-m21) or to a screen.
"""),
code(r"""
dfa = die_param_population(600, seed=7)
XA = StandardScaler().fit_transform(dfa[TESTS])
ZA = TSNE(perplexity=30, init="pca", random_state=0).fit_transform(XA)
ZA1 = TSNE(perplexity=30, init="pca", random_state=1).fit_transform(XA)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for lot in "ABC":
    m = (dfa["lot"] == lot).to_numpy()
    axes[0].scatter(ZA[m, 0], ZA[m, 1], s=8, label=f"lot {lot}")
axes[0].set(title="coloured by lot: no lot structure", xticks=[], yticks=[])
axes[0].legend(fontsize=8)
for ax, col in [(axes[1], "vref_mv"), (axes[2], "thd_dbc")]:
    sc = ax.scatter(ZA[:, 0], ZA[:, 1], s=8, c=dfa[col], cmap="viridis")
    plt.colorbar(sc, ax=ax, label=col)
    ax.set(title=f"coloured by {col}", xticks=[], yticks=[])
plt.tight_layout()
plt.show()
print("seed-stability: trustworthiness seed 0", round(trustworthiness(XA, ZA, n_neighbors=10), 3), "seed 1", round(trustworthiness(XA, ZA1, n_neighbors=10), 3))
"""),
code(r"""
from sklearn.cluster import DBSCAN
lab = DBSCAN(eps=3.0, min_samples=8).fit_predict(ZA)        # ONLY to mark the islands we see; formal clustering is m21
summary_rows = []
for c_ in sorted(set(lab)):
    m = lab == c_
    zmean = XA[m].mean(0)
    top = np.argsort(-np.abs(zmean))[:3]
    summary_rows.append({"island": "noise" if c_ == -1 else int(c_), "dies": int(m.sum()),
                         "top tests (mean z)": ", ".join(f"{TESTS[t]} {zmean[t]:+.1f}" for t in top),
                         "true group (majority)": GROUP_NAMES[int(np.bincount(dfa['group'][m]).argmax())]})
with pd.option_context("display.max_colwidth", None):
    display(pd.DataFrame(summary_rows))
med = dfa.groupby(lab)[TESTS].median().T
med.columns = ["noise" if c_ == -1 else f"island {c_}" for c_ in med.columns]
print("medians in the original units:")
print(med.round(2))
"""),
md(r"""
**Reading the result.** The islands are described by the tests in which their dies differ, in real units: one island differs on vref / iq / ileak / vos (the tests 0-3 offset: a tester site or probe-card signature), one on idd / gain / fosc / ron with alternating signs (a process skew; the crude marking rule may split it or call some of its dies 'noise': another reason to confirm with formal clustering), and a small one on vth / bw / psrr / thd, the last four tests (the excursion). Colouring by lot shows no lot structure, so the effect is within lots. Next steps: confirm with a formal clustering in the test space (m18-m21), look at the wafer positions of each group, and correlate the groups with FT outcome. What this result does **not** support: the relative sizes or distances of the islands, or a screening limit drawn on map coordinates.
"""),
md(r"""
## Summary
- t-SNE: Gaussian affinities $p_{j\mid i}$ with $\sigma_i$ set by perplexity $2^{H}$; symmetric $p_{ij}$; Student-t $q_{ij}$; minimise $\mathrm{KL}(P\Vert Q)$ with gradient $4\sum_j (p_{ij} - q_{ij})(1 + \lVert y_i - y_j\rVert^2)^{-1}(y_i - y_j)$.
- UMAP: kNN graph, fuzzy memberships with $\rho_i$, $\sigma_i$, fuzzy union, low-D curve $(1 + a r^{2b})^{-1}$, cross-entropy; faster, has `transform`.
- Standardise first; judge maps by trustworthiness and seed-stable structure; never read sizes, gaps or density.
- Use the map to *find* sub-populations, then confirm them in the original test units and with formal clustering.
Next: the assignment (`assignment.ipynb`), then m25 anomaly detection.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.manifold._t_sne import _joint_probabilities, _kl_divergence
from sklearn.preprocessing import StandardScaler
from dslearn.data import die_param_population
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m24_tsne_umap")
warnings.filterwarnings("ignore", category=FutureWarning)
df = die_param_population(200, seed=3)
TESTS = df.attrs["tests"]
X = StandardScaler().fit_transform(df[TESTS])
grp = df["group"].to_numpy()
"""
TASKS = [
    (r"""**Task 1 (squared distances).** Compute `D2`, the $(200, 200)$ matrix of squared Euclidean distances $\lVert x_i - x_j\rVert^2$ between the standardised dies `X` (NumPy broadcasting or `pdist` + `squareform`).""",
     "D2 = None  # YOUR CODE HERE",
     "D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)",
     r"""check_array("T1 D2", D2, squareform(pdist(X, "sqeuclidean")), tol=1e-9)"""),
    (r"""**Task 2 (one row of affinities and its perplexity).** Write `row_p(d, beta)` that returns $p_j = e^{-\beta d_j}/\sum_k e^{-\beta d_k}$ for a vector `d` of squared distances (subtract `d.min()` inside the exponent for numerical safety), and `perplexity(p)` $= 2^{-\sum_j p_j\log_2 p_j}$ (skip zeros).""",
     "def row_p(d, beta):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef perplexity(p):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def row_p(d, beta):\n    w = np.exp(-(d - d.min()) * beta)\n    return w / w.sum()\n\n\ndef perplexity(p):\n    p = p[p > 0]\n    return 2 ** (-(p * np.log2(p)).sum())",
     r"""_d = np.array([0.5, 1.0, 2.0, 4.0])
check_function("T2 row_p", row_p, [((_d, 1.0), np.exp(-_d) / np.exp(-_d).sum()), ((_d, 0.0), np.full(4, 0.25))], tol=1e-9)
check_function("T2 perplexity", perplexity, [(np.full(4, 0.25), 4.0), (np.array([1.0, 0.0]), 1.0), (np.array([0.5, 0.5]), 2.0)], tol=1e-9)"""),
    (r"""**Task 3 (binary search for $\beta_0$).** For die 0 (its row of `D2` without the diagonal, `np.delete(D2[0], 0)`) find `beta0` such that `perplexity(row_p(d0, beta0))` equals 20 within 1e-4. Use bisection as in Part 2.3 (start at 1, double / halve until bracketed, then midpoints).""",
     "beta0 = None  # YOUR CODE HERE",
     "d0 = np.delete(D2[0], 0)\nlo, hi, beta0 = 0.0, np.inf, 1.0\nfor _ in range(200):\n    pp = perplexity(row_p(d0, beta0))\n    if abs(pp - 20) < 1e-6:\n        break\n    if pp > 20:\n        lo = beta0\n        beta0 = beta0 * 2 if hi == np.inf else 0.5 * (beta0 + hi)\n    else:\n        hi = beta0\n        beta0 = 0.5 * (beta0 + lo)",
     r"""_d0 = np.delete(squareform(pdist(X, "sqeuclidean"))[0], 0)
_w = np.exp(-(_d0 - _d0.min()) * beta0)
_p = _w / _w.sum()
check("T3 perplexity at beta0 is 20", 2 ** (-(_p[_p > 0] * np.log2(_p[_p > 0])).sum()), 20.0, tol=1e-4)"""),
    (r"""**Task 4 (joint P).** Build `P`, the symmetric joint affinity matrix $p_{ij} = (p_{j\mid i} + p_{i\mid j})/(2n)$ at perplexity 20 for all 200 dies (repeat Task 3 for every die; diagonal 0).""",
     "P = None  # YOUR CODE HERE",
     "n = len(X)\nPc = np.zeros((n, n))\nfor i in range(n):\n    d = np.delete(D2[i], i)\n    lo, hi, b = 0.0, np.inf, 1.0\n    for _ in range(200):\n        pp = perplexity(row_p(d, b))\n        if abs(pp - 20) < 1e-7:\n            break\n        if pp > 20:\n            lo = b\n            b = b * 2 if hi == np.inf else 0.5 * (b + hi)\n        else:\n            hi = b\n            b = 0.5 * (b + lo)\n    Pc[i, np.arange(n) != i] = row_p(d, b)\nP = (Pc + Pc.T) / (2 * n)",
     r"""_Psk = squareform(_joint_probabilities(squareform(pdist(X, "sqeuclidean")).astype(np.float32), 20.0, 0))
check_array("T4 P matches sklearn", P, _Psk, tol=1e-6)
check("T4 P sums to 1", P.sum(), 1.0, tol=1e-9)"""),
    (r"""**Task 5 (Student-t Q).** For the map `Y = np.random.default_rng(1).normal(size=(200, 2))` compute `Q` with $q_{ij} = (1 + \lVert y_i - y_j\rVert^2)^{-1} / \sum_{k\neq l}(1 + \lVert y_k - y_l\rVert^2)^{-1}$ and $q_{ii} = 0$.""",
     "Y = np.random.default_rng(1).normal(size=(200, 2))\nQ = None  # YOUR CODE HERE",
     "Y = np.random.default_rng(1).normal(size=(200, 2))\nW = 1 / (1 + squareform(pdist(Y, 'sqeuclidean')))\nnp.fill_diagonal(W, 0)\nQ = W / W.sum()",
     r"""_W = 1 / (1 + squareform(pdist(np.random.default_rng(1).normal(size=(200, 2)), "sqeuclidean")))
np.fill_diagonal(_W, 0)
check_array("T5 Q", Q, _W / _W.sum(), tol=1e-12)"""),
    (r"""**Task 6 (KL and gradient).** Compute `kl = KL(P||Q)` (natural log; skip the diagonal) and `grad`, the $(200, 2)$ gradient $4\sum_j (p_{ij} - q_{ij})(1 + \lVert y_i - y_j\rVert^2)^{-1}(y_i - y_j)$, for `P` from Task 4 and `Y`, `Q` from Task 5.""",
     "kl = None  # YOUR CODE HERE\ngrad = None",
     "off = ~np.eye(200, dtype=bool)\nkl = float((P[off] * np.log(P[off] / Q[off])).sum())\nW = 1 / (1 + squareform(pdist(Y, 'sqeuclidean')))\nnp.fill_diagonal(W, 0)\nM = (P - Q) * W\ngrad = 4 * (np.diag(M.sum(1)) - M) @ Y",
     r"""_kl, _g = _kl_divergence(np.random.default_rng(1).normal(size=(200, 2)).ravel(), squareform(P, checks=False), 1, 200, 2)
check("T6 kl", kl, float(_kl), tol=1e-6)
check_array("T6 grad", np.ravel(grad), _g, tol=1e-8)"""),
    (r"""**Task 7 (t-SNE vs PCA).** Fit `TSNE(perplexity=20, init="pca", random_state=0)` on `X` and store the map in `Z_t`; store `Z_p = PCA(2).fit_transform(X)`. Store their trustworthiness with `n_neighbors=10` in `tw_tsne` and `tw_pca`.""",
     "Z_t = None  # YOUR CODE HERE\nZ_p = None\ntw_tsne = None\ntw_pca = None",
     "Z_t = TSNE(perplexity=20, init='pca', random_state=0).fit_transform(X)\nZ_p = PCA(2).fit_transform(X)\ntw_tsne = trustworthiness(X, Z_t, n_neighbors=10)\ntw_pca = trustworthiness(X, Z_p, n_neighbors=10)",
     r"""check("T7 tw_tsne", tw_tsne, trustworthiness(X, Z_t, n_neighbors=10), tol=1e-9)
check("T7 tw_pca", tw_pca, trustworthiness(X, PCA(2).fit_transform(X), n_neighbors=10), tol=1e-9)
check("T7 t-SNE keeps neighbours better than PCA", bool(tw_tsne > tw_pca + 0.05), True)"""),
    (r"""**Task 8 (confirm a sub-population in real units).** Using the hidden `grp` (in a real lot you would use the island you marked on the map), compute `delta_z`, a length-12 array: mean of `X` over the dies of group 1 minus mean over group 0. Store `top_test`, the name in `TESTS` of the largest `abs(delta_z)`, and `top_delta_units`, the same difference in the original units of that test (`df[top_test]`).""",
     "delta_z = None  # YOUR CODE HERE\ntop_test = None\ntop_delta_units = None",
     "delta_z = X[grp == 1].mean(0) - X[grp == 0].mean(0)\ntop_test = TESTS[int(np.argmax(np.abs(delta_z)))]\ntop_delta_units = df.loc[grp == 1, top_test].mean() - df.loc[grp == 0, top_test].mean()",
     r"""_dz = X[grp == 1].mean(0) - X[grp == 0].mean(0)
_t = TESTS[int(np.argmax(np.abs(_dz)))]
check_array("T8 delta_z", delta_z, _dz, tol=1e-9)
check("T8 top_test", top_test, _t)
check("T8 top_delta_units", top_delta_units, df.loc[grp == 1, _t].mean() - df.loc[grp == 0, _t].mean(), tol=1e-9)"""),
    (r"""**Task 9 (interpretation).** Answer with `True` / `False`:
- `size_meaningful`: does a bigger island on a t-SNE map mean a wider spread in the test space?
- `has_transform`: can sklearn's TSNE place new dies on an existing map?
- `kl_compare_perp`: is a lower final KL at perplexity 50 than at perplexity 5 evidence of a better map?
- `scale_first`: should WS tests be standardised before t-SNE / UMAP?""",
     "size_meaningful = None  # YOUR CODE HERE\nhas_transform = None\nkl_compare_perp = None\nscale_first = None",
     "size_meaningful = False\nhas_transform = False\nkl_compare_perp = False\nscale_first = True",
     r"""check("T9 size_meaningful", size_meaningful, False)
check("T9 has_transform", has_transform, False)
check("T9 kl_compare_perp", kl_compare_perp, False)
check("T9 scale_first", scale_first, True)"""),
]
def build(kind: str):
    head = (f"# m24 t-SNE and UMAP: {kind}\n\n"
            "Data: 200 dies with 12 standardised WS tests (`X`, columns in `TESTS`) and the hidden sub-population "
            "label `grp` (0 main, 1 site offset, 2 process skew, 3 excursion; in a real lot you would not have it). "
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
