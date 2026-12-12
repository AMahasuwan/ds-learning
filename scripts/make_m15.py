"""Generate the m15 decision-tree notebooks (lesson, assignment, solution) with nbformat.
Run: conda run -n ds_learning python scripts/make_m15.py
Idempotent: overwrites the three notebooks in modules/b2_kernels_trees/m15_decision_trees/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m09.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b2_kernels_trees" / "m15_decision_trees"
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
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from dslearn.data import ws_rule_screen
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m15_decision_trees")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
FEATS = ["vref_ws_mv", "ileak_ws_na", "iq_ws_ua", "vos_ws_uv", "noise_cont", "noise_flag"]
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m15 Decision trees: lesson
**Question the model answers:** *"Which sequence of yes/no questions about the wafer-sort readings (is vref above 1251.5 mV? is the leakage above 1.6 nA?) separates the dies that fail final test from those that pass?"* The answer is a set of **if-then rules**: exactly the shape of a test-limit chain, which is why trees are the most natural model for a test engineer.
A decision tree is the first **non-linear, non-parametric** model of the course that learns its own structure. It is also the building block of m16 random forests and m17 gradient boosting, the models that win most tabular-data problems, so every idea here (impurity, gain, depth, pruning, importance) comes back twice.
| Part | Content |
|---|---|
| 1 | How it thinks: recursive partitioning, a tree as boxes in feature space and as a step function |
| 2 | The math: impurity (Gini, entropy, misclassification, MSE), information gain derived, the split search, cost-complexity pruning |
| 3 | Build it from scratch in NumPy: exhaustive CART split search, a recursive tree, weakest-link pruning, MDI importance; matched to sklearn |
| 4 | Statistics: high variance (bootstrap refits), leaf fail-rate confidence intervals, MDI bias vs permutation importance |
| 5 | Data: no scaling, monotone-transform invariance, missing values, categories, correlated tests, imbalance |
| 6 | Library: `DecisionTreeClassifier` / `DecisionTreeRegressor` (every parameter), choosing `ccp_alpha` by lot-grouped CV, `export_text` |
| 7 | Failure modes, each with a check: overfitting by depth, staircase on diagonal boundaries, no extrapolation, `class_weight` probabilities |
| 8 | Apply to test data: WS screening rules (threshold chains) for FT fails, judged by capture / overkill / escapes on a held-out lot |
**Prerequisites:** m06 (entropy, information gain), m09 (classification metrics, threshold from costs, overkill vs escapes), m13 (non-parametric models, bias-variance).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 6. Statistical Machine Learning › Tree Models › p.267 (recursive partitioning, split value, node, leaf, pruning); › Tree Models / Measuring Homogeneity or Impurity › p.272 (Gini, entropy, weighted average of child impurities); › Tree Models / Stopping the Tree from Growing › p.274-275 (complexity parameter by cross-validation); › Bagging and the Random Forest / Variable Importance › p.285 (Gini-decrease importance is a training-set quantity, less reliable than permutation importance).
- Goodfellow, Bengio & Courville, Deep Learning › Machine Learning Basics › Challenges Motivating Deep Learning › p.173 (a tree splits the input space into as many regions as leaves, one parameter per region: at least $n$ examples for $n$ leaves).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Think of the game *20 questions*, played on a die. The first question is the one that best separates FT fails from passes: for example *"is $|\text{vos}| > 95\ \mu V$?"*. Each answer sends the die down one branch; each branch asks its own next best question; the process stops when a group (a **leaf**) is pure enough or too small. The prediction for a new die is the fail rate of the training dies in its leaf. This is **recursive partitioning** (PSDS › Ch. 6 › Tree Models › p.267).
Three pictures of the same model:
1. **A flow chart** of yes/no questions (the tree).
2. **Boxes in feature space**: every split is a vertical or horizontal cut, so the leaves are axis-aligned rectangles (left plot).
3. **A step function**: inside a box the prediction is constant; it jumps at the cut points (right plot, a regression tree on one input).
The data of this module: `ws_rule_screen`, die-level WS readings where the FT fails were generated by a **threshold rule**, $\text{fail risk high if } (\text{vref} > 1251.5\text{ mV and ileak} > 1.6\text{ nA}) \text{ or } |\text{vos}| > 95\ \mu\text{V}$, plus a 2 % background. A tree should rediscover that rule.
"""),
code(r"""
df = ws_rule_screen(n=4000, seed=0)
display(df.head())
print(f"{len(df)} dies, FT fail rate {df['ft_fail'].mean():.3f};  truth: {df.attrs['rule']}")
X2 = df[["vref_ws_mv", "ileak_ws_na"]].to_numpy()
y = df["ft_fail"].to_numpy()
tree2 = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X2, y)
print(export_text(tree2, feature_names=["vref_ws_mv", "ileak_ws_na"], show_weights=True))
gx, gy = np.meshgrid(np.linspace(X2[:, 0].min(), X2[:, 0].max(), 300), np.geomspace(X2[:, 1].min(), X2[:, 1].max(), 300))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
axes[0].contourf(gx, gy, tree2.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape), levels=20, cmap="RdBu_r", alpha=0.5)
axes[0].scatter(X2[y == 0, 0], X2[y == 0, 1], s=3, c="C0", alpha=0.4, label="FT pass")
axes[0].scatter(X2[y == 1, 0], X2[y == 1, 1], s=8, c="C3", label="FT fail")
axes[0].set(yscale="log", xlabel="vref_ws (mV)", ylabel="ileak_ws (nA, log axis)", title="depth-2 tree = 4 axis-aligned boxes")
axes[0].legend(fontsize=8)
rng = np.random.default_rng(0)
temp = np.sort(rng.uniform(-40, 125, 300))
leak = 0.2 * np.exp(temp / 40) + rng.normal(0, 0.3, temp.size)
ts = np.linspace(-60, 150, 600)
axes[1].scatter(temp, leak, s=6, c="grey", alpha=0.5, label="measured leakage")
for d in [1, 3, 6]:
    axes[1].step(ts, DecisionTreeRegressor(max_depth=d).fit(temp[:, None], leak).predict(ts[:, None]), where="mid", label=f"regression tree, depth {d}")
axes[1].set(xlabel="temperature (degC)", ylabel="leakage (uA)", title="a tree is a step function (flat outside the data)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
"""),
md(r"""
**Key idea to keep:** a tree never computes a weighted sum of inputs. It only asks *"is $x_j \le t$?"*. So it does not care about units or scaling, it handles interactions naturally (the vref question only matters on the high-leakage branch), and it predicts a constant per box. The price: it can only draw staircase boundaries, it cannot extrapolate (look at the regression curves beyond 125 °C), and small changes in the data can change the whole tree (Part 4).
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step
**Notation.** A node $t$ holds $n_t$ training dies, $n_{t,1}$ of them FT fails, so its fail rate is $p_t = n_{t,1}/n_t$. A split $s = (j, \theta)$ sends die $i$ left if $x_{ij} \le \theta$ and right otherwise, producing children $L$ and $R$ with $n_L + n_R = n_t$.
### 2.1 Impurity: how mixed is a node?
We want a function $I(p)$ that is 0 for a pure node ($p = 0$ or $p = 1$), largest at $p = 0.5$, and **strictly concave** (the reason is in 2.3). Three candidates for two classes (PSDS › Ch. 6 › Measuring Homogeneity or Impurity › p.272):
$$\text{Gini: } I_G(p) = 1 - p^2 - (1-p)^2 = 2p(1-p),\qquad \text{Entropy: } I_H(p) = -p\log_2 p - (1-p)\log_2(1-p),\qquad \text{Misclassification: } I_E(p) = \min(p, 1-p).$$
With $K$ classes and class shares $p_k$: $I_G = 1 - \sum_k p_k^2 = \sum_k p_k(1-p_k)$ and $I_H = -\sum_k p_k\log_2 p_k$.
- **Gini** is the probability that two dies drawn at random (with replacement) from the node have *different* labels: $P(\text{fail, pass}) + P(\text{pass, fail}) = 2p(1-p)$. It is also the expected error if you label a die at random with the node's class shares.
- **Entropy** is the m06 Shannon entropy in bits: the average number of yes/no questions still needed to learn a die's label. Maximum 1 bit at $p = 0.5$.
- **Misclassification error** is the error rate of predicting the majority class. Intuitive, but a bad split criterion (2.3).
For **regression** (a measured target $v$, e.g. an FT trim code or a leakage value) the node impurity is the within-node variance, i.e. the MSE around the node mean $\bar v_t$:
$$I_{\text{MSE}}(t) = \frac{1}{n_t}\sum_{i \in t}(v_i - \bar v_t)^2,\qquad \text{leaf prediction } \hat v_t = \bar v_t.$$
### 2.2 Information gain (impurity decrease), derived
The impurity after the split is the **sample-weighted average** of the children, because a die picked at random from the node lands in $L$ with probability $n_L/n_t$:
$$I_{\text{after}}(s) = \frac{n_L}{n_t}I(L) + \frac{n_R}{n_t}I(R).$$
The **gain** of the split is the drop:
$$\Delta I(s, t) = I(t) - \frac{n_L}{n_t}I(L) - \frac{n_R}{n_t}I(R).$$
With entropy, $\Delta I$ is exactly the m06 **information gain** = the mutual information between the label and the yes/no answer: $\Delta I_H = H(Y) - H(Y \mid \text{answer}) = I(Y; \text{answer})$. With MSE, $n_t\,\Delta I$ is the reduction in the sum of squared errors, $\text{SSE}(t) - \text{SSE}(L) - \text{SSE}(R)$, the same quantity as the explained sum of squares of m07 for a 0/1 dummy input.
The CART algorithm (Breiman et al. 1984) is **greedy**: at every node choose
$$s^* = \arg\max_{j,\ \theta}\ \Delta I\big((j, \theta), t\big),$$
then recurse on both children. It does not look ahead: the best *tree* of depth 2 is not guaranteed, only the best *next* split.
### 2.3 Why the impurity must be concave
Write $p_t = \frac{n_L}{n_t}p_L + \frac{n_R}{n_t}p_R$ (the parent fail rate is the weighted average of the children's). For a concave $I$, Jensen's inequality gives
$$I(p_t) = I\Big(\tfrac{n_L}{n_t}p_L + \tfrac{n_R}{n_t}p_R\Big) \ \ge\ \tfrac{n_L}{n_t}I(p_L) + \tfrac{n_R}{n_t}I(p_R)\quad\Longrightarrow\quad \Delta I \ge 0,$$
with equality only when $p_L = p_R$ if $I$ is **strictly** concave. Gini and entropy are strictly concave, so *any* split that changes the class shares shows a positive gain. The misclassification error is only piecewise linear: when both children keep the same majority class, $\Delta I_E = 0$ even for a split that clearly helps (numbers below). The tree would stop too early; this is why CART uses Gini and C4.5/ID3 use entropy.
### 2.4 The split search: how many candidates?
For feature $j$, sort the $n_t$ values; only thresholds **between** two consecutive distinct values change the partition. sklearn uses the midpoint $\theta = (x_{(k)} + x_{(k+1)})/2$. So there are at most $n_t - 1$ candidates per feature and $p(n_t - 1)$ in total. With running (cumulative) class counts along the sorted order, each candidate's gain is $O(1)$, so a node costs $O(p\,n_t\log n_t)$ (the sort), and a balanced tree of depth $D$ costs about $O(D\,p\,n\log n)$. Fast enough for millions of dies.
**Stopping rules** (pre-pruning): stop splitting a node when it is pure, when `max_depth` is reached, when it has fewer than `min_samples_split` dies, when a child would have fewer than `min_samples_leaf` dies, or when the best gain (weighted by $n_t/N$) is below `min_impurity_decrease`.
### 2.5 Cost-complexity (weakest-link) pruning
Grow a large tree $T_0$, then prune it back. For a subtree $T$ with leaf set $\tilde T$, define the **risk** $R(T) = \sum_{\ell \in \tilde T}\frac{n_\ell}{N}I(\ell)$ (sklearn uses the impurity of the leaf, weighted by its share of all $N$ training dies) and the **penalised risk**
$$R_\alpha(T) = R(T) + \alpha\,|\tilde T|.$$
$\alpha \ge 0$ prices every leaf. For an internal node $t$ with subtree $T_t$, collapsing $T_t$ into the single leaf $t$ changes $R_\alpha$ by $R(t) - R(T_t) - \alpha(|\tilde T_t| - 1)$. Collapsing pays off as soon as
$$\alpha \ \ge\ \alpha_{\text{eff}}(t) = \frac{R(t) - R(T_t)}{|\tilde T_t| - 1}.$$
**Weakest-link pruning:** collapse the node with the smallest $\alpha_{\text{eff}}$, recompute, repeat. This gives a nested sequence of trees and the increasing list of $\alpha$ values at which each one becomes optimal (sklearn: `cost_complexity_pruning_path`). The best $\alpha$ is then chosen by cross-validation (PSDS › Ch. 6 › Stopping the Tree from Growing › p.274-275: the R `cp` parameter is the same idea, scaled by the root error). In sklearn the parameter is `ccp_alpha`.
"""),
code(r"""
pp = np.linspace(0.0005, 0.9995, 500)
gini_c = 2 * pp * (1 - pp)
ent_c = -(pp * np.log2(pp) + (1 - pp) * np.log2(1 - pp))
mis_c = np.minimum(pp, 1 - pp)
fig, ax = new_figure("Impurity measures for two classes", "fail rate p in the node", "impurity")
ax.plot(pp, gini_c, label=r"Gini $2p(1-p)$")
ax.plot(pp, ent_c, label=r"entropy $-p\log_2 p-(1-p)\log_2(1-p)$")
ax.plot(pp, ent_c / 2, "--", label="entropy / 2 (same scale as Gini)")
ax.plot(pp, mis_c, label=r"misclassification $\min(p,1-p)$")
ax.legend(fontsize=8)
plt.show()
def node_imp(n1, n, crit="gini"):
    p = np.asarray(n1, dtype=float) / np.asarray(n, dtype=float)
    if crit == "gini":
        return 2 * p * (1 - p)
    if crit == "misclass":
        return np.minimum(p, 1 - p)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.nan_to_num(h)
def gain(nL1, nL, nR1, nR, crit="gini"):
    n = nL + nR
    return node_imp(nL1 + nR1, n, crit) - nL / n * node_imp(nL1, nL, crit) - nR / n * node_imp(nR1, nR, crit)
print("parent: 100 dies, 20 fails.  split: left 60 dies (5 fails), right 40 dies (15 fails); both children are majority-pass")
for c in ["misclass", "gini", "entropy"]:
    print(f"  {c:9s}: parent {float(node_imp(20, 100, c)):.4f}  gain {float(gain(5, 60, 15, 40, c)):.4f}")
print("misclassification sees no gain although the right child is almost 4x richer in fails; Gini and entropy reward it")
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)
Three pieces, each matched to sklearn:
1. `best_split`: the exhaustive CART search of 2.4 (sorted values, cumulative fail counts, midpoint thresholds, `min_samples_leaf` respected).
2. `grow`: the recursive tree with `max_depth` and `min_samples_leaf`, and `predict_tree`.
3. Weakest-link $\alpha_{\text{eff}}$ (2.5) and MDI importance (Part 4) computed from sklearn's own `tree_` arrays.
**One detail to match sklearn exactly:** sklearn converts `X` to `float32` before fitting, so its midpoints are midpoints of `float32` values. We do the same (`X.astype(np.float32).astype(float)`). The tie rule also matters: when two splits have exactly the same gain, sklearn keeps the first one in a *random* feature order (`random_state`); our code keeps the first feature in column order. With continuous WS readings, ties only happen in small nodes deep in the tree, so we compare at depth 3.
"""),
code(r"""
X = df[FEATS].to_numpy().astype(np.float32).astype(float)     # same rounding as sklearn
def best_split(X, y, crit="gini", min_leaf=1):
    # exhaustive search over all features and all midpoints; returns (feature, threshold, gain)
    n = len(y)
    n1 = y.sum()
    parent = node_imp(n1, n, crit)
    best = (None, None, -1.0)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs, ys = X[order, j], y[order]
        cum1 = np.cumsum(ys)[:-1]                  # fails on the left for a cut after position k
        nL = np.arange(1, n)
        nR = n - nL
        valid = (xs[:-1] < xs[1:]) & (nL >= min_leaf) & (nR >= min_leaf)
        if not valid.any():
            continue
        g = parent - (nL * node_imp(cum1, nL, crit) + nR * node_imp(n1 - cum1, nR, crit)) / n
        g = np.where(valid, g, -np.inf)
        k = int(np.argmax(g))
        if g[k] > best[2] + 1e-12:
            best = (j, 0.5 * (xs[k] + xs[k + 1]), float(g[k]))
    return best
def grow(X, y, depth=0, max_depth=3, crit="gini", min_leaf=1):
    node = {"n": len(y), "n_fail": int(y.sum()), "p": float(y.mean())}
    if depth < max_depth and 0 < y.sum() < len(y) and len(y) >= 2 * min_leaf:
        j, t, g = best_split(X, y, crit, min_leaf)
        if j is not None:
            m = X[:, j] <= t
            node.update(j=j, t=t, gain=g, L=grow(X[m], y[m], depth + 1, max_depth, crit, min_leaf),
                        R=grow(X[~m], y[~m], depth + 1, max_depth, crit, min_leaf))
    return node
def predict_tree(node, X):
    out = np.empty(len(X))
    for i, x in enumerate(X):
        nd = node
        while "j" in nd:
            nd = nd["L"] if x[nd["j"]] <= nd["t"] else nd["R"]
        out[i] = nd["p"]
    return out
j0, t0, g0 = best_split(X, y)
stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
tr_ = stump.tree_
g_sk = tr_.impurity[0] - (tr_.n_node_samples[1] * tr_.impurity[1] + tr_.n_node_samples[2] * tr_.impurity[2]) / tr_.n_node_samples[0]
print(f"root split, ours   : {FEATS[j0]} <= {t0:.4f}, Gini gain {g0:.6f}")
print(f"root split, sklearn: {FEATS[tr_.feature[0]]} <= {tr_.threshold[0]:.4f}, Gini gain {g_sk:.6f}")
for crit, ml in [("gini", 1), ("entropy", 20)]:
    ours = grow(X, y, max_depth=3, crit=crit, min_leaf=ml)
    sk3 = DecisionTreeClassifier(max_depth=3, criterion=crit, min_samples_leaf=ml, random_state=0).fit(X, y)
    diff = np.abs(predict_tree(ours, X) - sk3.predict_proba(X)[:, 1]).max()
    print(f"depth-3 tree, criterion={crit}, min_samples_leaf={ml}: max |P ours - P sklearn| over {len(X)} dies = {diff:.2e}")
"""),
md(r"""
**Regression stump.** The same search with the MSE impurity reproduces `DecisionTreeRegressor(max_depth=1)`. Target here: WS `iq_ws_ua`, which depends on vref (it is the correlated decoy of m09).
"""),
code(r"""
def best_split_mse(x, v):
    order = np.argsort(x, kind="stable")
    xs, vs = x[order], v[order]
    n = len(v)
    c1, c2 = np.cumsum(vs)[:-1], np.cumsum(vs ** 2)[:-1]
    nL = np.arange(1, n)
    nR = n - nL
    sse_L = c2 - c1 ** 2 / nL                         # sum (v - mean)^2 = sum v^2 - (sum v)^2 / n
    sse_R = (vs ** 2).sum() - c2 - (vs.sum() - c1) ** 2 / nR
    total = np.where(xs[:-1] < xs[1:], sse_L + sse_R, np.inf)
    k = int(np.argmin(total))
    return 0.5 * (xs[k] + xs[k + 1]), (np.sum((v - v.mean()) ** 2) - total[k]) / n
xr = X[:, 0]
vr = df["iq_ws_ua"].to_numpy()
t_r, gain_r = best_split_mse(xr, vr)
reg = DecisionTreeRegressor(max_depth=1).fit(xr[:, None], vr)
rt = reg.tree_
print(f"MSE stump, ours   : vref <= {t_r:.4f}, MSE decrease {gain_r:.5f}")
print(f"MSE stump, sklearn: vref <= {rt.threshold[0]:.4f}, MSE decrease "
      f"{rt.impurity[0] - (rt.n_node_samples[1] * rt.impurity[1] + rt.n_node_samples[2] * rt.impurity[2]) / rt.n_node_samples[0]:.5f}")
"""),
md(r"""
**Weakest-link $\alpha_{\text{eff}}$ from the tree arrays.** sklearn stores the tree as parallel arrays: `children_left`, `children_right`, `feature`, `threshold`, `impurity`, `n_node_samples`, `weighted_n_node_samples`, `value` (node $k$'s children are `children_left[k]`, `children_right[k]`; a leaf has $-1$). We compute $R(t)$, $R(T_t)$ and $|\tilde T_t|$ for every internal node; the smallest $\alpha_{\text{eff}}$ must be the first non-zero step of `cost_complexity_pruning_path`.
"""),
code(r"""
def alpha_eff_table(tree):
    T = tree.tree_
    w = T.weighted_n_node_samples / T.weighted_n_node_samples[0]
    R_node = w * T.impurity
    def sub(k):                                       # (R of the leaves under k, number of leaves under k)
        if T.children_left[k] == -1:
            return R_node[k], 1
        rl, nl = sub(T.children_left[k])
        rr, nr = sub(T.children_right[k])
        return rl + rr, nl + nr
    rows = []
    for k in range(T.node_count):
        if T.children_left[k] != -1:
            R_sub, n_leaf = sub(k)
            rows.append({"node": k, "split": f"{FEATS[T.feature[k]]} <= {T.threshold[k]:.2f}", "R(t)": R_node[k],
                         "R(T_t)": R_sub, "leaves": n_leaf, "alpha_eff": (R_node[k] - R_sub) / (n_leaf - 1)})
    return pd.DataFrame(rows).set_index("node")
t3 = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
tab = alpha_eff_table(t3)
display(tab.sort_values("alpha_eff"))
path = t3.cost_complexity_pruning_path(X, y)
print("smallest alpha_eff (ours):", round(tab["alpha_eff"].min(), 8), "  first step of sklearn's path:", round(path.ccp_alphas[path.ccp_alphas > 1e-12][0], 8))
print("full sklearn path:", path.ccp_alphas.round(6))
"""),
md(r"""
The from-scratch versions reproduce sklearn: same feature, same threshold, same gain, the same depth-3 probabilities on every die, the same MSE stump and the same first pruning step. From now on we use sklearn and read its `tree_` arrays when we need the internals.
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it
### 4.1 Assumptions (or rather, the lack of them)
| # | Property | In words | Consequence |
|---|---|---|---|
| T1 | No distribution assumed | no normality, no linearity, no constant variance | robust to skewed leakage and tester outliers in the inputs |
| T2 | Axis-aligned splits | each question uses **one** test at a time | a diagonal boundary (e.g. vref + vos) needs a staircase of many splits (7.2) |
| T3 | Independent dies | the leaf fail rate is a proportion of independent Bernoulli outcomes | dies of one wafer/lot share causes: leaf CIs too narrow; validate on held-out lots |
| T4 | Enough dies per leaf | one parameter (a fail rate) per leaf (Goodfellow › Ch. 5 › Challenges Motivating Deep Learning › p.173) | tiny leaves give noisy rates: use `min_samples_leaf` |
### 4.2 A leaf fail rate is an estimate: give it a confidence interval
A leaf with $n_\ell$ dies and $k_\ell$ fails estimates $p_\ell = k_\ell/n_\ell$ with standard error $\sqrt{p_\ell(1-p_\ell)/n_\ell}$ (m04). For small leaves use the **Wilson** interval
$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}},\qquad z = 1.96.$$
A leaf with 3 dies and 1 fail has $\hat p = 0.33$ but a 95 % interval of roughly $[0.06, 0.79]$: not a basis for a reject rule.
### 4.3 High variance: the tree changes with the sample
Because each split is chosen greedily and everything below depends on it, a small change in the data (a different bootstrap sample of the same population) can move the root threshold, swap the root feature, and reshape the whole tree. Below: 200 bootstrap refits of a depth-3 tree. This variance is exactly what m16 random forests average away.
"""),
code(r"""
def wilson(k, n, z=1.96):
    ph = k / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half
deep = DecisionTreeClassifier(min_samples_leaf=1, random_state=0).fit(X, y)
leaf_id = deep.apply(X)
leaf_n = np.bincount(leaf_id)[np.unique(leaf_id)]
print(f"unrestricted tree: {deep.get_n_leaves()} leaves, depth {deep.get_depth()}, median dies per leaf {np.median(leaf_n):.0f}")
print("Wilson 95 % CI for 1 fail out of 3 dies:", np.round(wilson(1, 3), 3), "  for 30 of 90:", np.round(wilson(30, 90), 3))
rng = np.random.default_rng(1)
roots, probs = [], []
x_probe = np.array([[1251.0, 1.7, 42.8, 20.0, 0.0, 0.0]])
for b in range(200):
    idx = rng.integers(0, len(y), len(y))
    tb = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[idx], y[idx])
    roots.append((FEATS[tb.tree_.feature[0]], tb.tree_.threshold[0]))
    probs.append(tb.predict_proba(x_probe)[0, 1])
rt_df = pd.DataFrame(roots, columns=["root feature", "threshold"])
display(rt_df.groupby("root feature")["threshold"].describe().round(3))
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for name, g_ in rt_df.groupby("root feature"):
    axes[0].hist(g_["threshold"], bins=30, alpha=0.6, label=f"{name} ({len(g_)} refits)")
axes[0].set(title="root threshold over 200 bootstrap refits", xlabel="threshold", ylabel="count")
axes[0].legend(fontsize=8)
axes[1].hist(probs, bins=30, color="C2")
axes[1].set(title="P(fail) of one probe die over the refits", xlabel="predicted P(fail)", ylabel="count")
plt.tight_layout()
plt.show()
print(f"probe die (vref 1251.0, ileak 1.7): P(fail) ranges {np.min(probs):.3f}-{np.max(probs):.3f}, sd {np.std(probs):.3f}")
"""),
md(r"""
### 4.4 Feature importance (MDI) and its bias
The **mean decrease in impurity** of feature $j$ sums the weighted gains of every node that splits on $j$:
$$\text{MDI}_j = \sum_{t:\ j(t) = j} \frac{n_t}{N}\Big[I(t) - \frac{n_L}{n_t}I(L) - \frac{n_R}{n_t}I(R)\Big],\qquad \text{then normalised to sum to 1.}$$
It is free (a by-product of fitting) and it is what `feature_importances_` returns. Two problems (PSDS › Ch. 6 › Bagging and the Random Forest / Variable Importance › p.285):
1. It is a **training-set** quantity. A deep tree that memorises noise gives importance to pure-noise columns.
2. It is **biased toward features with many distinct values**: a continuous column offers $n - 1$ thresholds, a 0/1 flag only one, so the continuous one has more chances to find a lucky split.
The fix is **permutation importance** on held-out data: shuffle one column on the test lot and measure how much the score drops. A column the model only used to memorise noise shows a drop near 0 (or negative).
"""),
code(r"""
def mdi(tree):
    T = tree.tree_
    w = T.weighted_n_node_samples
    imp = np.zeros(T.n_features)
    for k in range(T.node_count):
        L, R = T.children_left[k], T.children_right[k]
        if L != -1:
            imp[T.feature[k]] += w[k] * T.impurity[k] - w[L] * T.impurity[L] - w[R] * T.impurity[R]
    return imp / imp.sum()
lot = df["lot"].to_numpy()
tr_m = lot != "D"
deep_tr = DecisionTreeClassifier(min_samples_leaf=1, random_state=0).fit(X[tr_m], y[tr_m])
pi = permutation_importance(deep_tr, X[~tr_m], y[~tr_m], scoring="roc_auc", n_repeats=20, random_state=0)
imp_df = pd.DataFrame({"MDI ours": mdi(deep_tr), "MDI sklearn": deep_tr.feature_importances_,
                       "permutation (AUC drop, lot D)": pi.importances_mean, "perm sd": pi.importances_std}, index=FEATS)
display(imp_df.round(4))
print("MDI ours == sklearn:", np.allclose(mdi(deep_tr), deep_tr.feature_importances_))
print("noise_cont gets", round(imp_df.loc["noise_cont", "MDI ours"], 3), "of the MDI (it has no signal) but a permutation drop of",
      round(imp_df.loc["noise_cont", "permutation (AUC drop, lot D)"], 4), "; noise_flag (2 values) gets far less MDI:",
      round(imp_df.loc["noise_flag", "MDI ours"], 3))
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a tree needs
### 5.1 No scaling, and invariance to monotone transforms
A split only compares $x_j$ with a threshold, so any strictly increasing transform of a column ($\log$, $z$-score, mV to V) sends exactly the same dies left and right; only the threshold value changes. **Scaling is never needed** (unlike m13 kNN and m14 SVM). Check below: raw vs log leakage vs standardised inputs give identical predictions.
### 5.2 Missing values
sklearn ≥ 1.3 trees accept `NaN` with `splitter="best"`: at each split the missing dies are tried on the left and on the right, and they go to the side with the better gain (if a feature had no missing values in training, missing dies at prediction time go to the child with more dies). Stop-on-fail holes are **not** random (they belong to failing dies), so a tree can learn "missing = fail": sometimes useful, often leakage (m41).
### 5.3 Categories
A tree on an ordinal code (tester id 0, 1, 2, 3) can only split it as "code ≤ 1.5", which groups the categories in code order. One-hot columns let the tree isolate any single category; sklearn 1.9 trees do not do native categorical splits (LightGBM does, m17). Few categories: one-hot. Many categories (probe card id): target encoding or a gradient-boosting library.
### 5.4 Correlated tests share (or steal) the importance
`iq_ws` is correlated with `vref_ws` ($r \approx 0.6$), but it is a noisy copy. When vref is present the tree uses vref and gives iq almost nothing. Drop vref and the importance moves to the other columns: iq picks up only a little (it is too noisy to reproduce the sharp 1251.5 mV limit), so the vref share goes mostly to leakage and vos. Importance is a property of the **model with these columns**, not a causal ranking: never conclude "iq does not matter" from one tree.
### 5.5 Imbalance
With 2-7 % fails, Gini gains are small and the tree may stop before isolating the fail pockets. Options: lower `min_impurity_decrease`, use `class_weight="balanced"` (changes the splits and inflates the leaf probabilities, 7.4), or keep the tree and choose the reject threshold on the leaf fail rate from costs (Part 8, recommended).
"""),
code(r"""
Xlog = X.copy()
Xlog[:, 1] = np.log(Xlog[:, 1])
Xz = (X - X.mean(0)) / X.std(0)
pr = [DecisionTreeClassifier(max_depth=4, random_state=0).fit(A, y).predict_proba(A)[:, 1] for A in (X, Xlog, Xz)]
print("identical predictions raw vs log(ileak):", np.allclose(pr[0], pr[1]), "  raw vs z-scored:", np.allclose(pr[0], pr[2]))
Xn = X.copy()
miss = np.random.default_rng(2).random(len(y)) < 0.1
Xn[miss, 1] = np.nan
tn = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xn, y)
print(f"10 % of ileak set to NaN: the tree still fits; training AUC {roc_auc_score(y, tn.predict_proba(Xn)[:, 1]):.3f} vs {roc_auc_score(y, pr[0]):.3f} without holes (depth 4)")
for cols in (FEATS, [f for f in FEATS if f != "vref_ws_mv"]):
    Xc = df[cols].to_numpy()
    tc = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xc, y)
    print(f"columns without {'nothing' if len(cols) == len(FEATS) else 'vref'}: importances",
          dict(zip(cols, tc.feature_importances_.round(3))))
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: scikit-learn
### 6.1 `sklearn.tree.DecisionTreeClassifier` (sklearn 1.9)
| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `criterion` | impurity used for the gain: `"gini"`, `"entropy"` / `"log_loss"` (same thing) | `"gini"` | almost always the same tree as entropy; slightly faster (no logarithm) |
| `splitter` | `"best"` = exhaustive search (Part 3), `"random"` = best of random thresholds | `"best"` | `"random"` is for extremely randomised ensembles, not a single tree |
| `max_depth` | the longest chain of questions | `3`-`5` for a readable screening rule; `None` (unlimited) only inside m16 forests | each extra level doubles the possible leaves; a rule chain longer than 4-5 limits nobody can maintain |
| `min_samples_split` | a node needs at least this many dies to be split | `2` (default), or `2 * min_samples_leaf` | `min_samples_leaf` is the more direct control |
| `min_samples_leaf` | every leaf must keep at least this many dies (int) or this share (float) | `20`-`50` dies, or about 1 % of the training dies | a leaf fail rate from 3 dies is noise (4.2); this is the most useful single knob |
| `min_weight_fraction_leaf` | same as above, measured in sample weight | `0.0` | use only with `sample_weight` |
| `max_features` | number of features tried at each split | `None` (all) | random subsets are the forest trick (m16) |
| `max_leaf_nodes` | grow best-first up to this many leaves | `None`, or e.g. `8` for a compact rule | an alternative to `max_depth` that spends leaves where the gain is |
| `min_impurity_decrease` | do not split unless the weighted gain $\frac{n_t}{N}\Delta I$ is at least this | `0.0`; try `1e-4` to `1e-3` | a pre-pruning version of `ccp_alpha` |
| `ccp_alpha` | the cost-complexity price $\alpha$ per leaf (2.5) | choose by lot-grouped CV over `cost_complexity_pruning_path` | the principled way to size the tree |
| `class_weight` | extra weight per class in the impurity | `None` | `"balanced"` moves splits toward the fails and inflates leaf probabilities (7.4) |
| `random_state` | seed for the feature order (tie-breaking) | `0` | reproducible trees |
| `monotonic_cst` | force P(fail) to only rise (+1) or only fall (-1) with a feature | `None`; `+1` for leakage when physics says so | prevents implausible non-monotone rules |
Fitted attributes: `tree_` (the arrays of Part 3), `feature_importances_` (MDI, 4.4), `get_depth()`, `get_n_leaves()`. Methods: `predict_proba` (leaf fail rate), `apply` (leaf id of each die), `decision_path`, `cost_complexity_pruning_path(X, y)`.
### 6.2 `DecisionTreeRegressor`
Same parameters; `criterion` is `"squared_error"` (variance, 2.1; leaf = mean), `"friedman_mse"` (variance with Friedman's improvement score, used in boosting), `"absolute_error"` (leaf = median, robust to tester outliers, slower) or `"poisson"` (counts, e.g. defects per die). Recommended: `"squared_error"`, `"absolute_error"` with heavy outliers.
### 6.3 Choosing `ccp_alpha` by cross-validation grouped by lot
Random K-fold puts dies of the same lot in train and validation, which flatters the tree (it learns lot quirks). Use `GroupKFold` with the lot as the group (m41).
"""),
code(r"""
groups = df["lot"].to_numpy()
full = DecisionTreeClassifier(min_samples_leaf=10, random_state=0).fit(X, y)
alphas = full.cost_complexity_pruning_path(X, y).ccp_alphas
alphas = np.unique(np.r_[0.0, alphas[alphas < 0.01]])
alphas = alphas[np.linspace(0, len(alphas) - 1, min(25, len(alphas))).astype(int)]
cv = GroupKFold(n_splits=4)
scores = [-cross_val_score(DecisionTreeClassifier(min_samples_leaf=10, ccp_alpha=a, random_state=0), X, y, groups=groups,
                           cv=cv, scoring="neg_log_loss").mean() for a in alphas]
leaves = [DecisionTreeClassifier(min_samples_leaf=10, ccp_alpha=a, random_state=0).fit(X, y).get_n_leaves() for a in alphas]
a_best = alphas[int(np.argmin(scores))]
fig, ax = new_figure("Lot-grouped CV log-loss vs ccp_alpha", r"$\alpha$ (ccp_alpha)", "CV log-loss (lower is better)")
ax.plot(alphas, scores, "o-")
ax.axvline(a_best, color="C3", ls="--", label=rf"best $\alpha$ = {a_best:.5f}")
ax.set_xscale("symlog", linthresh=1e-5)
ax.legend()
plt.show()
display(pd.DataFrame({"alpha": alphas, "leaves": leaves, "CV log-loss": scores}).round(5).iloc[::3])
best = DecisionTreeClassifier(min_samples_leaf=10, ccp_alpha=a_best, random_state=0).fit(X, y)
print(f"chosen tree: {best.get_n_leaves()} leaves, depth {best.get_depth()}")
print(export_text(best, feature_names=FEATS, show_weights=True, decimals=2))
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run
| Failure | Symptom | Check |
|---|---|---|
| Overfitting by depth | training accuracy / AUC near 1, held-out lot much worse; leaves of 1-3 dies | train vs held-out-lot score against `max_depth` (7.1); leaf-size histogram |
| Instability | root split or rule changes between bootstrap samples or lots | bootstrap refits (4.3); compare the rules lot by lot |
| Staircase on diagonal boundaries | many splits to approximate a line in two tests | plot the partition (7.2); add the engineered feature (e.g. vref + vos) or use m09 / m14 |
| No extrapolation | a regression tree is flat beyond the training range | predict outside the range (Part 1, right plot) |
| MDI bias | noise columns with continuous values look important | permutation importance on a held-out lot (4.4) |
| `class_weight` miscalibration | leaf "fail rates" far above the observed rate | compare the mean predicted P(fail) with the observed fail rate (7.3) |
| Rules tuned on the test lot | optimistic capture / overkill numbers | choose `ccp_alpha` and the reject threshold on training lots only (Part 8) |
### 7.1 Overfitting by depth, on a held-out lot
"""),
code(r"""
depths = list(range(1, 16))
auc_tr, auc_te = [], []
for d in depths:
    m_ = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X[tr_m], y[tr_m])
    auc_tr.append(roc_auc_score(y[tr_m], m_.predict_proba(X[tr_m])[:, 1]))
    auc_te.append(roc_auc_score(y[~tr_m], m_.predict_proba(X[~tr_m])[:, 1]))
fig, ax = new_figure("Train (lots A-C) vs held-out lot D, by depth", "max_depth", "ROC AUC")
ax.plot(depths, auc_tr, "o-", label="train lots A-C")
ax.plot(depths, auc_te, "s-", label="held-out lot D")
ax.legend()
plt.show()
print("best held-out depth:", depths[int(np.argmax(auc_te))], "; depth 15 train AUC", round(auc_tr[-1], 3), "vs lot D", round(auc_te[-1], 3))
"""),
md(r"""
### 7.2 A diagonal boundary needs a staircase
Here FT fails when $z_1 + z_2 > 1.5$ (two tests that add, e.g. two offset contributions). The tree needs many splits to follow a straight diagonal line; logistic regression (m09) needs one. Adding the engineered feature $z_1 + z_2$ turns it into a single split.
"""),
code(r"""
rng = np.random.default_rng(4)
Zd = rng.normal(size=(1500, 2))
yd = (Zd.sum(1) + rng.normal(0, 0.2, 1500) > 1.5).astype(int)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
gxd, gyd = np.meshgrid(np.linspace(-3.5, 3.5, 250), np.linspace(-3.5, 3.5, 250))
for ax, d in zip(axes[:2], [3, 8]):
    td = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Zd, yd)
    ax.contourf(gxd, gyd, td.predict_proba(np.c_[gxd.ravel(), gyd.ravel()])[:, 1].reshape(gxd.shape), levels=10, cmap="RdBu_r", alpha=0.5)
    ax.scatter(*Zd.T, c=yd, cmap="RdBu_r", s=4)
    ax.plot([-2, 3.5], [3.5, -2], "k--", lw=1)
    ax.set(title=f"depth {d}: {td.get_n_leaves()} leaves to follow a line", xlabel="z1", ylabel="z2")
Zs = np.c_[Zd, Zd.sum(1)]
ts_ = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Zs, yd)
axes[2].hist([Zs[yd == 0, 2], Zs[yd == 1, 2]], bins=40, stacked=True, label=["pass", "fail"])
axes[2].axvline(ts_.tree_.threshold[0], color="k", ls="--", label=f"one split: z1+z2 <= {ts_.tree_.threshold[0]:.2f}")
axes[2].set(title="engineered feature z1 + z2: one split", xlabel="z1 + z2")
axes[2].legend(fontsize=8)
plt.tight_layout()
plt.show()
print("accuracy of the single split on z1+z2:", round(ts_.score(Zs, yd), 3))
"""),
md(r"""
### 7.3 `class_weight="balanced"` moves the splits and inflates the leaf rates
Each fail counts $n/(2n_1)$ times, so the impurity sees a 50/50 problem: the tree carves more aggressively into the fail pockets (more capture) and every leaf "probability" is inflated. The ranking of dies is similar; the numbers in the leaves are no longer fail rates.
"""),
code(r"""
plain_t = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=0).fit(X[tr_m], y[tr_m])
bal_t = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight="balanced", random_state=0).fit(X[tr_m], y[tr_m])
for name, m_ in [("plain", plain_t), ("balanced", bal_t)]:
    p_ = m_.predict_proba(X[~tr_m])[:, 1]
    print(f"{name:9s}: lot D mean predicted P(fail) {p_.mean():.3f} vs observed {y[~tr_m].mean():.3f};  AUC {roc_auc_score(y[~tr_m], p_):.3f};  root split {FEATS[m_.tree_.feature[0]]} <= {m_.tree_.threshold[0]:.2f}")
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: WS screening rules for FT fails
**Engineering question.** Can a short chain of WS limits catch most dies that will fail FT, so they are rejected at wafer sort (saving the package and FT cost), without scrapping too many good dies? A tree gives the chain directly. Protocol:
1. train on lots A, B, C; lot D (vref shifted +0.5 mV, never seen) is the held-out test;
2. size the tree (`ccp_alpha`, with `min_samples_leaf = 20`) by **lot-grouped CV on the training lots only**;
3. reject a die when its leaf fail rate is at least $t^* = 1/(1 + 20)$: an escape costs 20, an overkill 1 (m09 Part 4.5);
4. read the reject leaves as **test-limit rules**, and report capture, overkill and escapes with $n$ on lot D and per lot.
"""),
code(r"""
dfa = ws_rule_screen(n=8000, seed=1)
XA = dfa[FEATS].to_numpy()
yA = dfa["ft_fail"].to_numpy()
lotA = dfa["lot"].to_numpy()
trA = lotA != "D"
big = DecisionTreeClassifier(min_samples_leaf=20, random_state=0).fit(XA[trA], yA[trA])
alp = big.cost_complexity_pruning_path(XA[trA], yA[trA]).ccp_alphas
alp = np.unique(alp[alp < 0.01])
alp = alp[np.linspace(0, len(alp) - 1, min(30, len(alp))).astype(int)]
cvs = [-cross_val_score(DecisionTreeClassifier(min_samples_leaf=20, ccp_alpha=a, random_state=0), XA[trA], yA[trA],
                        groups=lotA[trA], cv=GroupKFold(3), scoring="neg_log_loss").mean() for a in alp]
a_star = alp[int(np.argmin(cvs))]
screen = DecisionTreeClassifier(min_samples_leaf=20, ccp_alpha=a_star, random_state=0).fit(XA[trA], yA[trA])
t_star = 1 / 21
print(f"chosen ccp_alpha {a_star:.5f}: {screen.get_n_leaves()} leaves, depth {screen.get_depth()}")
def reject_rules(tree, names, t):
    T = tree.tree_
    out = []
    def walk(k, conds):
        if T.children_left[k] == -1:
            rate = T.value[k, 0, 1]
            if rate >= t:
                out.append({"rule": " AND ".join(conds) if conds else "(all dies)", "train dies": int(T.n_node_samples[k]),
                            "train fail rate": rate})
            return
        nm, th = names[T.feature[k]], T.threshold[k]
        walk(T.children_left[k], conds + [f"{nm} <= {th:.2f}"])
        walk(T.children_right[k], conds + [f"{nm} > {th:.2f}"])
    walk(0, [])
    return pd.DataFrame(out)
print("reject a die if ANY of these rules holds (leaf fail rate >= 1/21):")
with pd.option_context("display.max_colwidth", None):
    display(reject_rules(screen, FEATS, t_star).round(3))
print("truth used to generate the data:", dfa.attrs["rule"])
"""),
code(r"""
def screen_metrics(rej, yv):
    return {"dies": int(rej.size), "FT fails": int(yv.sum()), "rejected": int(rej.sum()),
            "capture": float(rej[yv == 1].mean()) if yv.sum() else np.nan,
            "overkill (good rejected)": int((rej & (yv == 0)).sum()), "escapes (bad kept)": int((~rej & (yv == 1)).sum()),
            "cost 20*esc + ovk": int(20 * (~rej & (yv == 1)).sum() + (rej & (yv == 0)).sum())}
pA = screen.predict_proba(XA)[:, 1]
rejA = pA >= t_star
truth_rej = ((dfa["vref_ws_mv"] > 1251.5) & (dfa["ileak_ws_na"] > 1.6) | (dfa["vos_ws_uv"].abs() > 95)).to_numpy()
rows = []
for g in ["A", "B", "C", "D"]:
    m_ = lotA == g
    rows.append({"lot": g, "set": "train" if g != "D" else "HELD-OUT", **screen_metrics(rejA[m_], yA[m_])})
rows.append({"lot": "D", "set": "oracle: true rule", **screen_metrics(truth_rej[lotA == "D"], yA[lotA == "D"])})
rows.append({"lot": "D", "set": "reject nothing", **screen_metrics(np.zeros((lotA == "D").sum(), bool), yA[lotA == "D"])})
display(pd.DataFrame(rows).set_index(["lot", "set"]).round(3))
pD, yD = pA[lotA == "D"], yA[lotA == "D"]
grid = np.unique(np.r_[screen.tree_.value[:, 0, 1], 1.01])
ovk = [int(((pD >= t_) & (yD == 0)).sum()) for t_ in grid]
esc = [int(((pD < t_) & (yD == 1)).sum()) for t_ in grid]
fig, ax = new_figure("Lot D: each reject threshold on the leaf fail rate", "overkill (good dies rejected)", "escapes (bad dies kept)")
ax.plot(ovk, esc, "o-")
k_ = int(np.argmin(np.abs(grid - t_star) + (grid < t_star) * 10))
ax.plot(ovk[k_], esc[k_], "r*", ms=16, label=r"$t^* = 1/21$")
ax.legend()
plt.show()
"""),
md(r"""
**How to read it.**
- The reject leaves read as limit chains (*"vos > 95 µV"*, *"vos < -95 µV"*, *"vref > 1251.5 mV AND ileak > 1.6 nA"*): the tree rediscovered thresholds close to the generating rule, from data alone. A rule like this can go straight into a test program as WS limits or as a post-processing reject.
- The held-out lot D row is the honest number. Compare it with the **oracle** row (the true rule): the remaining escapes are mostly the 2 % background fails that no WS limit can predict, and the remaining overkill is the 15 % of risky dies that pass FT anyway.
- The overkill vs escapes curve is the menu of thresholds; the star is the cost-based choice made **before** looking at lot D.
**What this result does and does not support.** It supports "a tree pruned by lot-grouped CV recovers a 3-leaf limit chain that, on an unseen lot, captures most FT fails at the overkill and escape counts in the table". It does **not** support: limits tuned on lot D; limits read from a tree with tiny leaves (check the train-dies column); trusting MDI to rank causes (correlated `iq_ws` can replace vref, 5.4); applying the rule to a lot whose vref shift moves dies outside the training range (a tree cannot extrapolate); or treating `class_weight="balanced"` leaf values as fail rates.
### Summary
- A tree = greedy recursive partitioning: at every node the split $(j, \theta)$ with the largest impurity decrease $\Delta I = I(t) - \frac{n_L}{n_t}I(L) - \frac{n_R}{n_t}I(R)$.
- Gini $2p(1-p)$ and entropy are strictly concave (every useful split has positive gain); misclassification error is not.
- Size the tree with `min_samples_leaf` and cost-complexity pruning $R_\alpha(T) = R(T) + \alpha|\tilde T|$, $\alpha$ by lot-grouped CV.
- No scaling needed; high variance; staircase boundaries; no extrapolation; MDI is biased, use permutation importance on held-out lots.
- The leaves are test-limit rules: judge them by capture, overkill and escapes per lot.
Now open `assignment.ipynb`.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import roc_auc_score
from dslearn.data import ws_rule_screen
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m15_decision_trees")
FEATS = ["vref_ws_mv", "ileak_ws_na", "iq_ws_ua", "vos_ws_uv", "noise_cont", "noise_flag"]
df = ws_rule_screen(n=4000, seed=5)
X = df[FEATS].to_numpy().astype(np.float32).astype(float)   # same float32 rounding as sklearn
y = df["ft_fail"].to_numpy()
train_mask = (df["lot"] != "D").to_numpy()
print(df.head(), "\nfail rate", y.mean())
"""
TASKS = [
    (r"""**Task 1 (impurity).** Write `gini(y)` $= 2p(1-p)$ and `entropy(y)` $= -p\log_2 p - (1-p)\log_2(1-p)$ (in bits, with $0\log 0 = 0$) for a 0/1 label array `y` (Part 2.1).""",
     "def gini(y):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef entropy(y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def gini(y):\n    p = np.mean(y)\n    return 2 * p * (1 - p)\n\n\ndef entropy(y):\n    p = np.mean(y)\n    if p in (0.0, 1.0):\n        return 0.0\n    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))",
     r"""check_function("T1 gini", gini, [(np.array([0, 0, 1, 1]), 0.5), (np.array([0, 0, 0, 0]), 0.0), (np.array([1, 0, 0, 0, 0]), 0.32)])
check_function("T1 entropy", entropy, [(np.array([0, 1]), 1.0), (np.array([1, 1, 1]), 0.0), (np.array([1, 0, 0, 0]), -(0.25 * np.log2(0.25) + 0.75 * np.log2(0.75)))])"""),
    (r"""**Task 2 (gain of a split).** Write `split_gain(y, left, crit="gini")`: `left` is a boolean mask of the dies sent left; return $I(t) - \frac{n_L}{n}I(L) - \frac{n_R}{n}I(R)$ using your Task 1 functions (`crit` is `"gini"` or `"entropy"`). Then store `gain_vos` = the Gini gain of the split `vos_ws_uv > 95` on all dies (the mask is `X[:, 3] > 95`; left/right naming does not change the gain).""",
     "def split_gain(y, left, crit=\"gini\"):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ngain_vos = None",
     "def split_gain(y, left, crit=\"gini\"):\n    f = gini if crit == \"gini\" else entropy\n    n, nl = len(y), left.sum()\n    return f(y) - nl / n * f(y[left]) - (n - nl) / n * f(y[~left])\n\n\ngain_vos = split_gain(y, X[:, 3] > 95)",
     r"""def _imp(y_, c):
    p_ = y_.mean()
    if c == "gini":
        return 2 * p_ * (1 - p_)
    return 0.0 if p_ in (0, 1) else -(p_ * np.log2(p_) + (1 - p_) * np.log2(1 - p_))
def _gain(y_, m_, c="gini"):
    return _imp(y_, c) - m_.mean() * _imp(y_[m_], c) - (1 - m_.mean()) * _imp(y_[~m_], c)
_m = X[:, 0] > 1251.5
check("T2 split_gain gini", split_gain(y, _m), _gain(y, _m), tol=1e-9)
check("T2 split_gain entropy", split_gain(y, _m, "entropy"), _gain(y, _m, "entropy"), tol=1e-9)
check("T2 gain_vos", gain_vos, _gain(y, X[:, 3] > 95), tol=1e-9)"""),
    (r"""**Task 3 (best threshold on one test).** Write `best_threshold(x, y)` returning `(threshold, gain)` for the best Gini split of one feature: sort, try every cut between two **different** consecutive values, threshold = midpoint, return the largest gain (first one on ties). Apply it to `vref_ws_mv` (column 0): `t_vref, g_vref` (Part 3).""",
     "def best_threshold(x, y):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nt_vref, g_vref = None, None",
     "def best_threshold(x, y):\n    o = np.argsort(x, kind='stable')\n    xs, ys = x[o], y[o]\n    n, n1 = len(y), y.sum()\n    c = np.cumsum(ys)[:-1]\n    nl = np.arange(1, n)\n    nr = n - nl\n    pl, pr = c / nl, (n1 - c) / nr\n    p = n1 / n\n    g = 2 * p * (1 - p) - (nl * 2 * pl * (1 - pl) + nr * 2 * pr * (1 - pr)) / n\n    g = np.where(xs[:-1] < xs[1:], g, -np.inf)\n    k = int(np.argmax(g))\n    return 0.5 * (xs[k] + xs[k + 1]), g[k]\n\n\nt_vref, g_vref = best_threshold(X[:, 0], y)",
     r"""_s = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X[:, [0]], y).tree_
_g = _s.impurity[0] - (_s.n_node_samples[1] * _s.impurity[1] + _s.n_node_samples[2] * _s.impurity[2]) / _s.n_node_samples[0]
check("T3 t_vref", t_vref, _s.threshold[0], tol=1e-6)
check("T3 g_vref", g_vref, _g, tol=1e-6)"""),
    (r"""**Task 4 (exhaustive search over all tests).** Using `best_threshold`, find the best root split over all 6 columns: `best_j` (column index) and `best_t` (threshold). This is what CART does at every node.""",
     "best_j, best_t = None, None   # YOUR CODE HERE",
     "_res = [best_threshold(X[:, j], y) for j in range(X.shape[1])]\nbest_j = int(np.argmax([r[1] for r in _res]))\nbest_t = _res[best_j][0]",
     r"""_r = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y).tree_
check("T4 best_j", best_j, int(_r.feature[0]))
check("T4 best_t", best_t, _r.threshold[0], tol=1e-6)"""),
    (r"""**Task 5 (regression stump).** Write `best_threshold_mse(x, v)` returning the threshold that minimises $\text{SSE}(L) + \text{SSE}(R)$ (Part 3, regression). Apply it with `x = X[:, 0]` (vref) and target `v = df["iq_ws_ua"].to_numpy()`: `t_mse`.""",
     "def best_threshold_mse(x, v):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nt_mse = None",
     "def best_threshold_mse(x, v):\n    o = np.argsort(x, kind='stable')\n    xs, vs = x[o], v[o]\n    n = len(v)\n    c1, c2 = np.cumsum(vs)[:-1], np.cumsum(vs ** 2)[:-1]\n    nl = np.arange(1, n)\n    nr = n - nl\n    sse = (c2 - c1 ** 2 / nl) + ((vs ** 2).sum() - c2 - (vs.sum() - c1) ** 2 / nr)\n    sse = np.where(xs[:-1] < xs[1:], sse, np.inf)\n    k = int(np.argmin(sse))\n    return 0.5 * (xs[k] + xs[k + 1])\n\n\nt_mse = best_threshold_mse(X[:, 0], df['iq_ws_ua'].to_numpy())",
     r"""_rg = DecisionTreeRegressor(max_depth=1).fit(X[:, [0]], df["iq_ws_ua"].to_numpy()).tree_
check("T5 t_mse", t_mse, _rg.threshold[0], tol=1e-6)"""),
    (r"""**Task 6 (a depth-3 tree on the training lots).** Fit `tree3 = DecisionTreeClassifier(max_depth=3, random_state=0)` on the training lots (`X[train_mask]`). Store `n_leaves3` and the ROC AUC on the training lots `auc_train3` and on lot D `auc_test3` (use `predict_proba(...)[:, 1]`).""",
     "tree3 = None   # YOUR CODE HERE\nn_leaves3 = None\nauc_train3 = None\nauc_test3 = None",
     "tree3 = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[train_mask], y[train_mask])\nn_leaves3 = tree3.get_n_leaves()\nauc_train3 = roc_auc_score(y[train_mask], tree3.predict_proba(X[train_mask])[:, 1])\nauc_test3 = roc_auc_score(y[~train_mask], tree3.predict_proba(X[~train_mask])[:, 1])",
     r"""_t3 = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[train_mask], y[train_mask])
check("T6 n_leaves3", n_leaves3, _t3.get_n_leaves())
check("T6 auc_train3", auc_train3, roc_auc_score(y[train_mask], _t3.predict_proba(X[train_mask])[:, 1]), tol=1e-9)
check("T6 auc_test3", auc_test3, roc_auc_score(y[~train_mask], _t3.predict_proba(X[~train_mask])[:, 1]), tol=1e-9)"""),
    (r"""**Task 7 (weakest link).** For `tree3`, compute $\alpha_{\text{eff}}(t) = \frac{R(t) - R(T_t)}{|\tilde T_t| - 1}$ for every internal node, with $R(t) = \frac{n_t}{N}I(t)$ from `tree3.tree_` (`weighted_n_node_samples`, `impurity`, `children_left`, `children_right`; Part 3). Store `alpha_min` = the smallest one. It must equal the first non-zero value of `tree3.cost_complexity_pruning_path(...)`.""",
     "alpha_min = None   # YOUR CODE HERE",
     "_T = tree3.tree_\n_w = _T.weighted_n_node_samples / _T.weighted_n_node_samples[0]\n_R = _w * _T.impurity\n\n\ndef _sub(k):\n    if _T.children_left[k] == -1:\n        return _R[k], 1\n    a, b = _sub(_T.children_left[k])\n    c, d = _sub(_T.children_right[k])\n    return a + c, b + d\n\n\n_al = []\nfor _k in range(_T.node_count):\n    if _T.children_left[_k] != -1:\n        _rs, _nl = _sub(_k)\n        _al.append((_R[_k] - _rs) / (_nl - 1))\nalpha_min = min(_al)",
     r"""_pa = _t3.cost_complexity_pruning_path(X[train_mask], y[train_mask]).ccp_alphas
check("T7 alpha_min", alpha_min, _pa[_pa > 1e-12][0], tol=1e-8)"""),
    (r"""**Task 8 (MDI importance from scratch).** Fit `deep = DecisionTreeClassifier(min_samples_leaf=5, random_state=0)` on the training lots. Compute `mdi_ours` (length 6): for each internal node add $w_t I(t) - w_L I(L) - w_R I(R)$ (with $w$ = `weighted_n_node_samples`) to its feature, then divide by the sum (Part 4.4).""",
     "deep = None   # YOUR CODE HERE\nmdi_ours = None",
     "deep = DecisionTreeClassifier(min_samples_leaf=5, random_state=0).fit(X[train_mask], y[train_mask])\n_D = deep.tree_\nmdi_ours = np.zeros(X.shape[1])\nfor _k in range(_D.node_count):\n    _l, _r = _D.children_left[_k], _D.children_right[_k]\n    if _l != -1:\n        _ww = _D.weighted_n_node_samples\n        mdi_ours[_D.feature[_k]] += _ww[_k] * _D.impurity[_k] - _ww[_l] * _D.impurity[_l] - _ww[_r] * _D.impurity[_r]\nmdi_ours = mdi_ours / mdi_ours.sum()",
     r"""_dp = DecisionTreeClassifier(min_samples_leaf=5, random_state=0).fit(X[train_mask], y[train_mask])
check_array("T8 mdi_ours", mdi_ours, _dp.feature_importances_, tol=1e-9)
check("T8 noise_cont has non-zero MDI (the bias)", bool(mdi_ours[4] > 0.01), True)"""),
    (r"""**Task 9 (permutation importance by hand).** Write `perm_drop(model, Xt, yt, j, seed=0)` = AUC on `(Xt, yt)` minus the AUC after replacing column `j` by `Xt[np.random.default_rng(seed).permutation(len(yt)), j]`. Using `deep` on lot D, store `drop_noise` (column 4, `noise_cont`) and `drop_vos` (column 3).""",
     "def perm_drop(model, Xt, yt, j, seed=0):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndrop_noise = None\ndrop_vos = None",
     "def perm_drop(model, Xt, yt, j, seed=0):\n    base = roc_auc_score(yt, model.predict_proba(Xt)[:, 1])\n    Xp = Xt.copy()\n    Xp[:, j] = Xt[np.random.default_rng(seed).permutation(len(yt)), j]\n    return base - roc_auc_score(yt, model.predict_proba(Xp)[:, 1])\n\n\ndrop_noise = perm_drop(deep, X[~train_mask], y[~train_mask], 4)\ndrop_vos = perm_drop(deep, X[~train_mask], y[~train_mask], 3)",
     r"""def _pd(j):
    _Xt, _yt = X[~train_mask], y[~train_mask]
    _b = roc_auc_score(_yt, _dp.predict_proba(_Xt)[:, 1])
    _Xp = _Xt.copy()
    _Xp[:, j] = _Xt[np.random.default_rng(0).permutation(len(_yt)), j]
    return _b - roc_auc_score(_yt, _dp.predict_proba(_Xp)[:, 1])
check("T9 drop_noise", drop_noise, _pd(4), tol=1e-9)
check("T9 drop_vos", drop_vos, _pd(3), tol=1e-9)
check("T9 vos matters far more than noise on a held-out lot", bool(drop_vos > drop_noise + 0.05), True)"""),
    (r"""**Task 10 (the WS screen on lot D).** Fit `scr = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=0)` on the training lots. Reject a lot-D die when its predicted P(fail) (its leaf fail rate) is $\ge 1/21$. Store `capture_D` (share of lot-D FT fails rejected), `overkill_D` (good dies rejected, an int) and `escapes_D` (bad dies kept, an int).""",
     "capture_D = None   # YOUR CODE HERE\noverkill_D = None\nescapes_D = None",
     "scr = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=0).fit(X[train_mask], y[train_mask])\n_rej = scr.predict_proba(X[~train_mask])[:, 1] >= 1 / 21\n_yd = y[~train_mask]\ncapture_D = _rej[_yd == 1].mean()\noverkill_D = int((_rej & (_yd == 0)).sum())\nescapes_D = int((~_rej & (_yd == 1)).sum())",
     r"""_sc = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=0).fit(X[train_mask], y[train_mask])
_rj = _sc.predict_proba(X[~train_mask])[:, 1] >= 1 / 21
_y4 = y[~train_mask]
check("T10 capture_D", capture_D, _rj[_y4 == 1].mean(), tol=1e-9)
check("T10 overkill_D", overkill_D, int((_rj & (_y4 == 0)).sum()))
check("T10 escapes_D", escapes_D, int((~_rj & (_y4 == 1)).sum()))"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `needs_scaling`: must WS readings be standardised before fitting a decision tree?
- `misclass_good_criterion`: is the misclassification error a good split criterion (Part 2.3)?
- `mdi_reliable_for_noise`: does a non-zero MDI prove that a column carries signal?
- `tree_extrapolates`: does a regression tree follow a trend beyond the range of the training data?""",
     "needs_scaling = None  # YOUR CODE HERE\nmisclass_good_criterion = None\nmdi_reliable_for_noise = None\ntree_extrapolates = None",
     "needs_scaling = False\nmisclass_good_criterion = False\nmdi_reliable_for_noise = False\ntree_extrapolates = False",
     r"""check("T11 needs_scaling", needs_scaling, False)
check("T11 misclass_good_criterion", misclass_good_criterion, False)
check("T11 mdi_reliable_for_noise", mdi_reliable_for_noise, False)
check("T11 tree_extrapolates", tree_extrapolates, False)"""),
]
def build(kind: str):
    head = (f"# m15 Decision trees: {kind}\n\n"
            "Data: 4000 dies with WS readings and a final-test outcome `ft_fail` (1 = fails FT), lots A-D (`df`, `X`, `y`). "
            "Columns of `X`: " + ", ".join(f"{i} = `{c}`" for i, c in enumerate(
                ["vref_ws_mv", "ileak_ws_na", "iq_ws_ua", "vos_ws_uv", "noise_cont", "noise_flag"])) + ". "
            "Lot D is the held-out lot (`train_mask` selects lots A-C). Write your code in the cells marked "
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
