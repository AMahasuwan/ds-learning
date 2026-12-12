"""Generate the m16 random forest notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m16.py
Idempotent: overwrites the three notebooks in modules/b2_kernels_trees/m16_random_forest/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m09.py.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b2_kernels_trees" / "m16_random_forest"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


SETUP_LESSON = r"""
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble._forest import _generate_sample_indices
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error, log_loss
from dslearn.data import ws_ft_ensemble
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m16_random_forest")
use_style()
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m16 Random forest: lesson

**Question the model answers:** *"Given these wafer-sort readings of a die, what FT result (a value, or a probability of failing) do many slightly different decision trees agree on?"* And, almost as often in test engineering: *"Which WS parameters does the prediction depend on?"* (root-cause ranking).

A single deep decision tree (m15) is a brilliant memoriser and a poor predictor: change a few training dies and the tree changes completely (high **variance**). A random forest grows hundreds of such trees, each on a **bootstrap** resample of the dies (m04) and each choosing its splits among a **random subset of the parameters**, and averages them. Averaging cancels the parts of the trees that disagree (noise) and keeps the parts they agree on (signal).

| Part | Content |
|---|---|
| 1 | How it thinks: one tree is unstable, the average of many is not |
| 2 | The math: bootstrap and the 36.8 % out-of-bag rule; variance of an average $\rho\sigma^2 + (1-\rho)\sigma^2/B$; feature subsampling; OOB error; MDI and permutation importance; partial dependence |
| 3 | Build it from scratch in NumPy: regression tree, bagging, random forest, OOB, matched to sklearn |
| 4 | Statistics: measuring $\rho$ and $\sigma^2$; MDI vs permutation importance; the correlated-twin and noise-feature caveats; partial dependence |
| 5 | Data: no scaling, monotone transforms, missing values, categories, class imbalance (`balanced_subsample`) |
| 6 | Library: `RandomForestClassifier` / `Regressor` (every parameter), OOB curve, the GPU option |
| 7 | Failure modes, each with a check you can run: OOB on grouped (lot) data, extrapolation, overconfident leaves, importance on training data |
| 8 | Apply to test data: rank WS parameters for an FT-fail root cause, validated on held-out lots; screening capture / overkill / escapes |

**Prerequisites:** m04 (bootstrap, sampling variance), m09 (classification metrics, thresholds), m15 (decision trees: splits, impurity, depth).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 6. Statistical Machine Learning › Bagging and the Random Forest › p.277 (ensembles, "wisdom of crowds", key terms).
- PSDS › Chapter 6 › Bagging and the Random Forest / Random Forest › p.279 (the algorithm with variable sampling, $\sqrt P$ rule of thumb, OOB error vs number of trees).
- PSDS › Chapter 6 › Bagging and the Random Forest / Variable Importance › p.283 and p.285 (mean decrease in accuracy vs mean decrease in Gini impurity, and why they differ).
- PSDS › Chapter 6 › Bagging and the Random Forest / Hyperparameters › p.288 (key ideas: tune by cross-validation).
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

Take one WS parameter, the reference voltage `vref_ws_mv`, and a continuous FT result, the gain error `ft_gain_ppm`, for 300 dies. The true relationship is a smooth S-curve plus noise.

- **Left:** three deep trees, each grown on a different bootstrap resample of the same 300 dies. Each one is a staircase that chases individual dies, and the three staircases disagree wherever the data are noisy.
- **Right:** the average of 200 such trees (**bagging** = **b**ootstrap **agg**regat**ing**). The disagreements cancel and the average follows the true curve.

This is Galton's ox-weight contest (PSDS › Ch. 6 › Bagging and the Random Forest › p.277): 800 noisy guesses, a mean within 1 % of the truth. It works only because the guesses are not all wrong **in the same way**; Part 2 makes "not in the same way" precise with the correlation $\rho$.
"""),
code(r"""
df = ws_ft_ensemble(n=3000, fail_rate=0.08, seed=0)
display(df.head())
print(f"{len(df)} dies, lots {sorted(df['lot'].unique())}, FT fail rate {df['ft_fail'].mean():.3f}")
print("truth:", df.attrs["rule"])
rng = np.random.default_rng(0)
sub = df.sample(300, random_state=0)
x1 = sub[["vref_ws_mv"]].to_numpy()
y1 = sub["ft_gain_ppm"].to_numpy()
grid = np.linspace(1245.5, 1254.5, 400)[:, None]
z_grid = (grid[:, 0] - 1250.0) / 1.5
offset = y1.mean() - np.mean(40 * np.tanh((x1[:, 0] - 1250.0) / 1.5))
truth = 40 * np.tanh(z_grid) + offset
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax in axes:
    ax.scatter(x1[:, 0], y1, s=6, alpha=0.35, color="grey", label="dies")
    ax.plot(grid[:, 0], truth, "k--", lw=1.5, label="true mean curve")
tree_preds = []
for b in range(200):
    idx = rng.integers(0, len(y1), len(y1))
    t_b = DecisionTreeRegressor(random_state=b).fit(x1[idx], y1[idx])
    tree_preds.append(t_b.predict(grid))
    if b < 3:
        axes[0].plot(grid[:, 0], tree_preds[-1], lw=1, label=f"deep tree on bootstrap {b + 1}")
axes[1].plot(grid[:, 0], np.mean(tree_preds, axis=0), color="C2", lw=2.5, label="average of 200 bagged trees")
axes[0].set(title="one deep tree per bootstrap: unstable", xlabel="vref_ws (mV)", ylabel="ft_gain (ppm)")
axes[1].set(title="average of the trees: stable", xlabel="vref_ws (mV)")
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
spread = np.std(tree_preds, axis=0).mean()
print(f"typical disagreement between single trees (sd across trees): {spread:.1f} ppm; noise sd in the data: 8 ppm + other inputs")
"""),
md(r"""
**Key idea to keep:** a random forest is an **average of many low-bias, high-variance trees**. Each tree is grown deep (little bias, it can follow any shape); the averaging removes most of the variance. Two sources of randomness make the trees different from each other: a bootstrap sample of the **rows** (dies) and a random subset of the **columns** (WS parameters) at every split (PSDS › Ch. 6 › Random Forest › p.279).
""")]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step

**Notation.** $n$ dies, $p$ WS parameters, $B$ trees $T_1, \dots, T_B$. For regression the forest predicts $\hat f(x) = \frac1B\sum_{b=1}^B T_b(x)$; for classification it averages the class probabilities of the trees (sklearn) or takes a majority vote (the original algorithm).

### 2.1 The bootstrap and the 36.8 % out-of-bag rule (link to m04)
A bootstrap sample draws $n$ rows **with replacement** from the $n$ dies. The chance that one particular die is never drawn in $n$ draws is
$$P(\text{die } i \notin \text{sample}) = \Big(1 - \frac1n\Big)^n \xrightarrow{\;n\to\infty\;} e^{-1} \approx 0.368.$$
So each tree sees about 63.2 % of the distinct dies (some of them several times) and **never sees the other 36.8 %**: those are its **out-of-bag (OOB)** dies. In m04 the bootstrap estimated the sampling variance of a statistic; here it produces many slightly different training sets.

### 2.2 The variance of an average of correlated trees
Let each tree's prediction at a fixed $x$ have variance $\sigma^2$ (over the randomness of the training dies and of the tree), and let any two different trees have correlation $\rho$, so $\mathrm{Cov}(T_b, T_{b'}) = \rho\sigma^2$ for $b \ne b'$. Then
$$\mathrm{Var}\Big(\frac1B\sum_{b=1}^B T_b\Big) = \frac1{B^2}\Big[\sum_b \mathrm{Var}(T_b) + \sum_{b \ne b'}\mathrm{Cov}(T_b, T_{b'})\Big] = \frac1{B^2}\big[B\sigma^2 + B(B-1)\rho\sigma^2\big]$$
$$\boxed{\mathrm{Var}(\hat f) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2}$$
Read it term by term:
- the second term **shrinks with more trees** $B$: adding trees can only help, and it never causes overfitting; after a few hundred trees the gain is negligible;
- the first term $\rho\sigma^2$ **does not shrink with $B$**: it is the part of the error that all trees share. With $\rho = 1$ (identical trees) averaging does nothing; with $\rho = 0$ the variance falls like $\sigma^2/B$ (independent measurements, the $1/\sqrt n$ law of m04).

The bias does not change: the average of trees has the same expected value as one tree. Bagging is a **variance-reduction** method; it helps most for low-bias, high-variance models (deep trees), and does almost nothing for a stable model such as a linear regression.

### 2.3 Feature subsampling: lowering $\rho$
Bagged trees on the same dies are still strongly correlated: if `vref_ws_mv` is the best first split, nearly every tree splits on it first, and the trees look alike. The random forest forces diversity: at **each split** it considers only `max_features` $= m$ randomly chosen parameters out of $p$ (rule of thumb $m = \sqrt p$ for classification, $m = p/3$ for regression; PSDS › Ch. 6 › Random Forest › p.279). This lowers $\rho$ (the first term) at the price of a slightly larger $\sigma^2$ and bias per tree. $m = p$ is plain bagging; $m = 1$ chooses the split variable completely at random.

### 2.4 Out-of-bag error: a free validation set
For each die $i$, average only the trees for which $i$ was out of bag:
$$\hat f^{\text{OOB}}(x_i) = \frac{1}{|\mathcal B_i|}\sum_{b \in \mathcal B_i} T_b(x_i),\qquad \mathcal B_i = \{b : i \notin \text{bootstrap sample } b\}.$$
The OOB error (MSE, or error rate / log-loss for classification) uses these predictions. Each die is predicted only by trees that never saw it, so it behaves like cross-validation with about $B/e$ trees, at no extra cost. **Caveat:** it is only honest if the dies are independent; dies of the same lot that share a hidden lot effect make it optimistic (Part 7.1).

### 2.5 Two importance measures
**MDI (mean decrease in impurity, "Gini importance", sklearn's `feature_importances_`).** Every split $s$ on feature $j$ at a node $t$ with $n_t$ dies reduces the impurity (Gini, entropy or MSE) from $I(t)$ to the weighted impurity of its children:
$$\Delta(s) = \frac{n_t}{n}\Big[I(t) - \frac{n_{t_L}}{n_t}I(t_L) - \frac{n_{t_R}}{n_t}I(t_R)\Big],\qquad \mathrm{MDI}_j = \frac1B\sum_b \frac{\sum_{s \in T_b,\ \text{on } j}\Delta(s)}{\sum_{s \in T_b}\Delta(s)}.$$
It is computed on the **training** (bootstrap) data, so a feature that lets a deep tree fit noise still collects impurity decrease: MDI is biased toward continuous, many-valued features, including pure noise (PSDS › Ch. 6 › Variable Importance › p.285: "less reliable than a measure calculated on out-of-bag data").

**Permutation importance (mean decrease in accuracy).** On held-out dies, shuffle column $j$ (breaking its link with $y$ while keeping its distribution) and measure how much the score drops:
$$\mathrm{PI}_j = S(\hat f; X, y) - \frac1R\sum_{r=1}^R S(\hat f; X^{(j,\pi_r)}, y),$$
with $S$ = AUC, accuracy or $R^2$ and $\pi_r$ a random permutation. It asks "how much worse is the model without this information?". **Correlated-feature caveat:** if two parameters carry the same information (two vref probes), shuffling one leaves the other, so both look unimportant; permute them **as a group** to see their joint effect.

### 2.6 Partial dependence
The partial dependence of the prediction on feature $j$ at value $v$ averages the model over the observed values of all other features:
$$\mathrm{PD}_j(v) = \frac1n\sum_{i=1}^n \hat f\big(x_{i,1}, \dots, x_{i,j-1},\, v,\, x_{i,j+1}, \dots, x_{i,p}\big).$$
It shows the **shape** of the effect (U-shaped window, step, threshold) that importance alone hides. It is honest when $j$ is not strongly correlated with the others (otherwise it evaluates impossible dies, e.g. vref = 1254 with its twin probe at 1246).
"""),
code(r"""
for n_ in [10, 100, 3000]:
    print(f"n = {n_:5d}: P(die out of bag) = (1 - 1/n)^n = {(1 - 1 / n_) ** n_:.4f}")
print(f"limit e^-1 = {np.exp(-1):.4f}")
emp = np.mean([np.unique(rng.integers(0, 3000, 3000)).size / 3000 for _ in range(200)])
print(f"empirical share of distinct dies in a bootstrap of 3000: {emp:.4f} (theory {1 - (1 - 1 / 3000) ** 3000:.4f})")
# variance of an average of B equally correlated estimators: T_b = sqrt(rho) Z + sqrt(1 - rho) E_b, sigma^2 = 1
Bs = np.array([1, 2, 5, 10, 20, 50, 100, 200])
fig, ax = new_figure(r"Variance of the average: $\rho\sigma^2 + (1-\rho)\sigma^2/B$ ($\sigma^2 = 1$)", "number of trees B (log)", "variance of the average")
for k, rho in enumerate([0.0, 0.3, 0.7]):
    sim = []
    for B in Bs:
        Z = rng.normal(size=(4000, 1))
        E = rng.normal(size=(4000, B))
        sim.append(np.var((np.sqrt(rho) * Z + np.sqrt(1 - rho) * E).mean(axis=1)))
    ax.plot(Bs, rho + (1 - rho) / Bs, color=f"C{k}", label=rf"formula, $\rho = {rho}$")
    ax.plot(Bs, sim, "o", color=f"C{k}", label=rf"simulation, $\rho = {rho}$")
    ax.axhline(rho, color=f"C{k}", ls=":", lw=1)
ax.set_xscale("log")
ax.legend(fontsize=8)
plt.show()
print("dotted lines: the floor rho * sigma^2 that no number of trees can remove")
""")]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

**The regression tree (m15 recap).** For a node with targets $y_1..y_{n_t}$ and a candidate split "$x_j \le t$" into left/right sets, the drop in the sum of squared errors is
$$\Delta\mathrm{SSE} = \sum_t(y-\bar y)^2 - \sum_L(y - \bar y_L)^2 - \sum_R(y - \bar y_R)^2 = \frac{S_L^2}{n_L} + \frac{S_R^2}{n_R} - \frac{S^2}{n_t},$$
with $S$ = the sum of $y$ in the set (expand the squares: $\sum(y - \bar y)^2 = \sum y^2 - S^2/n$, and the $\sum y^2$ terms cancel). Sorting $x_j$ once and taking cumulative sums gives $S_L$ for **every** threshold at once. Thresholds are midpoints between consecutive distinct values, as in sklearn. Leaves predict the mean.

**Precision note.** sklearn trees store the inputs as 32-bit floats; we round the inputs to float32 too, so the thresholds are the same numbers.
"""),
code(r"""
feats = ["vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "chuck_temp_c",
         "noise_1", "noise_2", "noise_3", "noise_4"]
X = df[feats].to_numpy(np.float32).astype(np.float64)      # float32 like sklearn, then float64 arithmetic
y_reg = df["ft_gain_ppm"].to_numpy()
y_cls = df["ft_fail"].to_numpy()


def best_split_sse(X, y, features):
    # best (gain, feature, threshold) over the given features; gain = drop in SSE
    n = len(y)
    S = y.sum()
    best = (0.0, None, None)
    for j in features:
        o = np.argsort(X[:, j], kind="stable")
        xs = X[o, j]
        SL = np.cumsum(y[o])[:-1]
        nL = np.arange(1, n)
        gain = SL ** 2 / nL + (S - SL) ** 2 / (n - nL) - S ** 2 / n
        gain = np.where(xs[1:] > xs[:-1], gain, -np.inf)          # only between distinct values
        k = int(np.argmax(gain))
        if gain[k] > best[0] + 1e-12:
            best = (gain[k], j, 0.5 * (xs[k] + xs[k + 1]))
    return best


def grow_tree(X, y, max_depth, max_features=None, rng=None, depth=0):
    # nested tuples: ("leaf", value) or ("node", feature, threshold, left, right)
    p = X.shape[1]
    if max_features is None or max_features >= p:
        cand = range(p)
    else:
        cand = rng.choice(p, size=max_features, replace=False)    # random-forest step: m of p features
    gain, j, t = best_split_sse(X, y, cand) if (depth < max_depth and len(y) > 1) else (0.0, None, None)
    if j is None:
        return ("leaf", y.mean())
    m = X[:, j] <= t
    return ("node", j, t, grow_tree(X[m], y[m], max_depth, max_features, rng, depth + 1),
            grow_tree(X[~m], y[~m], max_depth, max_features, rng, depth + 1))


def predict_tree(node, X):
    if node[0] == "leaf":
        return np.full(len(X), node[1])
    _, j, t, left, right = node
    out = np.empty(len(X))
    m = X[:, j] <= t
    out[m] = predict_tree(left, X[m])
    out[~m] = predict_tree(right, X[~m])
    return out


stump_sk = DecisionTreeRegressor(max_depth=1).fit(X, y_reg)
g0, j0, t0 = best_split_sse(X, y_reg, range(X.shape[1]))
print(f"from scratch: split on {feats[j0]} <= {t0:.4f}, SSE drop {g0:.1f}")
print(f"sklearn     : split on {feats[stump_sk.tree_.feature[0]]} <= {stump_sk.tree_.threshold[0]:.4f}, SSE drop "
      f"{len(y_reg) * stump_sk.tree_.impurity[0] - stump_sk.tree_.weighted_n_node_samples[1:3] @ stump_sk.tree_.impurity[1:3]:.1f}")
"""),
md(r"""
**Bagging from scratch, matched to sklearn.** `RandomForestRegressor(max_features=None)` is plain bagging. sklearn draws tree $b$'s bootstrap from that tree's own `random_state`; the private helper `_generate_sample_indices` reproduces exactly the same rows, so we can grow **our** tree on the **same** bootstrap and compare.

- On each tree's **in-bag** dies our tree and sklearn's must agree to rounding error.
- On other dies they agree almost everywhere: when two features split the in-bag dies *identically* (a tie, common in small nodes and with the vref twin probe), sklearn breaks the tie by its own random feature order and we take the first feature. The two trees then send an unseen die to different sides. This is not an error, just two equally good trees.
"""),
code(r"""
B, depth = 25, 6
t_start = time.time()
rf_bag = RandomForestRegressor(n_estimators=B, max_features=None, max_depth=depth, random_state=0).fit(X, y_reg)
ours, max_inbag = [], 0.0
for est in rf_bag.estimators_:
    idx = _generate_sample_indices(est.random_state, len(y_reg), len(y_reg), None)
    tree_b = grow_tree(X[idx], y_reg[idx], depth)
    max_inbag = max(max_inbag, np.abs(predict_tree(tree_b, X[idx]) - est.predict(X[idx])).max())
    ours.append(predict_tree(tree_b, X))
f_ours = np.mean(ours, axis=0)
f_sk = rf_bag.predict(X)
print(f"{B} trees grown from scratch in {time.time() - t_start:.1f} s")
print(f"max |ours - sklearn| on each tree's in-bag dies: {max_inbag:.2e}")
print(f"forest average: max |diff| {np.abs(f_ours - f_sk).max():.2f} ppm, mean |diff| {np.abs(f_ours - f_sk).mean():.4f} ppm, "
      f"correlation {np.corrcoef(f_ours, f_sk)[0, 1]:.6f} (ties broken differently, see above)")
"""),
md(r"""
**Out-of-bag predictions from scratch.** For each tree, the OOB dies are those whose index never appears in its bootstrap. Averaging each die's OOB tree predictions must reproduce sklearn's `oob_prediction_` exactly (we use sklearn's own trees here so that only the OOB bookkeeping is tested). Then the **random forest** proper: our trees with a random subset of `max_features` features per split; with a different random generator than sklearn the individual trees differ, so we compare the held-out accuracy, not the trees.
"""),
code(r"""
rf_oob = RandomForestRegressor(n_estimators=60, max_features=0.4, min_samples_leaf=2, oob_score=True, random_state=1).fit(X, y_reg)
n = len(y_reg)
oob_sum, oob_cnt = np.zeros(n), np.zeros(n)
for est in rf_oob.estimators_:
    inbag = np.bincount(_generate_sample_indices(est.random_state, n, n, None), minlength=n) > 0
    oob_sum[~inbag] += est.predict(X[~inbag])
    oob_cnt[~inbag] += 1
oob_pred = oob_sum / oob_cnt
print("every die was OOB for at least one tree:", bool(oob_cnt.min() > 0), f"(average {oob_cnt.mean():.1f} of 60 trees, theory 60/e = {60 / np.e:.1f})")
print("OOB predictions == sklearn oob_prediction_:", np.allclose(oob_pred, rf_oob.oob_prediction_.ravel(), atol=1e-8))
r2_oob = 1 - np.sum((y_reg - oob_pred) ** 2) / np.sum((y_reg - y_reg.mean()) ** 2)
print(f"OOB R^2 by hand {r2_oob:.5f} vs sklearn oob_score_ {rf_oob.oob_score_:.5f}")
train = (df["lot"] <= "D").to_numpy()
rng_rf = np.random.default_rng(0)
my_rf = []
for b in range(25):
    idx = rng_rf.integers(0, train.sum(), train.sum())
    my_rf.append(grow_tree(X[train][idx], y_reg[train][idx], 8, max_features=4, rng=rng_rf))
mse_mine = mean_squared_error(y_reg[~train], np.mean([predict_tree(t_, X[~train]) for t_ in my_rf], axis=0))
sk_rf = RandomForestRegressor(n_estimators=25, max_features=4, max_depth=8, random_state=0).fit(X[train], y_reg[train])
mse_sk = mean_squared_error(y_reg[~train], sk_rf.predict(X[~train]))
mse_one = mean_squared_error(y_reg[~train], DecisionTreeRegressor(max_depth=8, random_state=0).fit(X[train], y_reg[train]).predict(X[~train]))
print(f"held-out lots E-F, MSE (ppm^2): our RF {mse_mine:.1f}, sklearn RF {mse_sk:.1f}, one depth-8 tree {mse_one:.1f}")
""")]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it

### 4.1 Measuring $\rho$ and $\sigma^2$ of real trees
We can measure both numbers of the variance formula. Draw $R$ fresh training sets (different seeds of the generator), grow a forest of $B$ trees on each, and predict the same fixed test dies. At each test die:
- $\sigma^2$ = variance of a **single tree** over all $R\times B$ trees (training set and bootstrap both random);
- $\rho\sigma^2$ = the part of the error **shared** by trees grown on the same training set. Split each forest into two disjoint halves of $B/2$ trees; their averages share only the training set, so their covariance over the $R$ training sets estimates $\rho\sigma^2$, and $\rho = \rho\sigma^2/\sigma^2$;
- the variance of the full $B$-tree forest average over the $R$ training sets is the measured $\mathrm{Var}(\hat f)$, to compare with $\rho\sigma^2 + (1-\rho)\sigma^2/B$ (an independent estimate: it does not use the half-forest covariance).

We do this for `max_features` $m = 1$, $3$ and $10$ ($= p$, bagging).
"""),
code(r"""
X_test_fix = X[:200]
R, B4 = 12, 60
rows = []
for m_ in [1, 3, 10]:
    preds = np.empty((R, B4, len(X_test_fix)))
    for r in range(R):
        d_r = ws_ft_ensemble(n=600, seed=100 + r)
        f_r = RandomForestRegressor(n_estimators=B4, max_features=m_, random_state=r, n_jobs=-1)
        f_r.fit(d_r[feats].to_numpy(np.float32), d_r["ft_gain_ppm"].to_numpy())
        preds[r] = np.array([e.predict(X_test_fix.astype(np.float32)) for e in f_r.estimators_])
    sigma2 = preds.reshape(R * B4, -1).var(axis=0).mean()
    half1, half2 = preds[:, : B4 // 2].mean(axis=1), preds[:, B4 // 2:].mean(axis=1)
    rho_sigma2 = np.mean(np.mean((half1 - half1.mean(0)) * (half2 - half2.mean(0)), axis=0))   # Cov of two disjoint half-forests
    rho = rho_sigma2 / sigma2
    measured = preds.mean(axis=1).var(axis=0).mean()
    rows.append({"max_features m": m_, "sigma^2 (one tree)": sigma2, "rho": rho,
                 "rho*sigma^2 + (1-rho)*sigma^2/B": rho * sigma2 + (1 - rho) * sigma2 / B4,
                 "measured Var(forest)": measured, "floor rho*sigma^2": rho * sigma2})
display(pd.DataFrame(rows).set_index("max_features m").round(2))
print("smaller m -> lower rho (less shared error) but larger sigma^2 per tree; the forest variance is the balance of the two")
"""),
md(r"""
The formula predicts the measured forest variance well (the residual gap is Monte-Carlo noise with only $R = 12$ training sets). With $m = 10$ (bagging) the trees are strongly correlated and the floor $\rho\sigma^2$ dominates; with $m = 1$ the trees are almost uncorrelated, but each is a worse tree. In practice $m$ is tuned (CV or OOB) between these extremes.

### 4.2 MDI by hand
For one fitted sklearn tree, `tree_.impurity`, `tree_.weighted_n_node_samples`, `children_left/right` and `feature` hold everything needed for $\Delta(s)$ (2.5). Summing per feature and normalising reproduces `feature_importances_`; the forest's importance is the mean over trees.
"""),
code(r"""
def mdi_tree(est):
    t_ = est.tree_
    imp = np.zeros(est.n_features_in_)
    for node in range(t_.node_count):
        L, Rn = t_.children_left[node], t_.children_right[node]
        if L == -1:                                    # leaf
            continue
        w, wL, wR = t_.weighted_n_node_samples[node], t_.weighted_n_node_samples[L], t_.weighted_n_node_samples[Rn]
        imp[t_.feature[node]] += w * t_.impurity[node] - wL * t_.impurity[L] - wR * t_.impurity[Rn]
    return imp / imp.sum()


rf_c = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(X[train], y_cls[train])
mdi_hand = np.mean([mdi_tree(e) for e in rf_c.estimators_], axis=0)
print("MDI by hand == sklearn feature_importances_:", np.allclose(mdi_hand, rf_c.feature_importances_))
"""),
md(r"""
### 4.3 MDI vs permutation importance: two caveats you must know
The truth (the generator): FT fails depend on `vref_ws_mv` (U-shape), `ileak_ws_na` x `vos_ws_uv` (interaction) and `idd_ws_ma` (step). `vref_dup_mv` is a second probe of the same vref ($r \approx 0.97$), `chuck_temp_c` only identifies the lot, and `noise_1..4` carry nothing.

- **Noise bias of MDI:** deep trees split on noise columns near the leaves to fit individual dies; MDI (computed on training data) credits them. Permutation importance on **held-out** lots gives them about 0.
- **Correlated twins:** MDI and single-column permutation both **split** the vref effect between the two probes. Permuting `vref_ws_mv` alone barely hurts, because the forest falls back on `vref_dup_mv`. Permuting **both together** (grouped permutation) shows the real size of the vref effect.
"""),
code(r"""
p_ho = rf_c.predict_proba(X[~train])[:, 1]
auc_base = roc_auc_score(y_cls[~train], p_ho)
pi = permutation_importance(rf_c, X[~train], y_cls[~train], scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)


def grouped_drop(model, Xh, yh, cols, n_rep=5, seed=0):
    # AUC drop when the columns in `cols` are shuffled together (same permutation keeps their correlation)
    rng_g = np.random.default_rng(seed)
    base = roc_auc_score(yh, model.predict_proba(Xh)[:, 1])
    drops = []
    for _ in range(n_rep):
        Xp = Xh.copy()
        perm = rng_g.permutation(len(Xh))
        Xp[:, cols] = Xh[perm][:, cols]
        drops.append(base - roc_auc_score(yh, model.predict_proba(Xp)[:, 1]))
    return float(np.mean(drops))


imp_tab = pd.DataFrame({"MDI (train)": rf_c.feature_importances_, "permutation AUC drop (held-out lots)": pi.importances_mean,
                        "perm. sd": pi.importances_std}, index=feats)
display(imp_tab.round(4))
g_vref = grouped_drop(rf_c, X[~train], y_cls[~train], [0, 1])
print(f"held-out AUC {auc_base:.3f}; grouped permutation of both vref probes: AUC drop {g_vref:.3f} "
      f"vs {pi.importances_mean[0]:.3f} and {pi.importances_mean[1]:.3f} one at a time")
fig, ax = new_figure("Importance: MDI (train) vs permutation (held-out lots)", "", "share / AUC drop", figsize=(11, 4))
xx = np.arange(len(feats))
ax.bar(xx - 0.2, imp_tab.iloc[:, 0] / imp_tab.iloc[:, 0].max(), 0.4, label="MDI (scaled to max 1)")
ax.bar(xx + 0.2, imp_tab.iloc[:, 1] / imp_tab.iloc[:, 1].max(), 0.4, label="permutation (scaled to max 1)")
ax.set_xticks(xx, feats, rotation=35, ha="right")
ax.legend()
plt.tight_layout()
plt.show()
"""),
md(r"""
### 4.4 Partial dependence by hand
$\mathrm{PD}_j(v)$ (2.6): set column $j$ to $v$ for every die, predict, average. sklearn's `partial_dependence(..., method="brute")` does exactly this; with `custom_values` we choose the grid and can compare number for number.
"""),
code(r"""
X_tr = X[train]
pd_rows = {}
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, col in zip(axes, ["vref_ws_mv", "idd_ws_ma", "ileak_ws_na"]):
    j = feats.index(col)
    grid_j = np.quantile(X_tr[:, j], np.linspace(0.02, 0.98, 25))
    by_hand = []
    for v in grid_j:
        Xv = X_tr.copy()
        Xv[:, j] = v
        by_hand.append(rf_c.predict_proba(Xv)[:, 1].mean())
    sk_pd = partial_dependence(rf_c, X_tr, [j], method="brute", custom_values={j: grid_j})
    pd_rows[col] = np.allclose(by_hand, sk_pd["average"][0])
    ax.plot(grid_j, by_hand, "o-")
    ax.set(xlabel=col, ylabel="average P(FT fail)", title=f"partial dependence on {col}")
plt.tight_layout()
plt.show()
print("by hand == sklearn brute partial dependence:", pd_rows)
"""),
md(r"""
The PD curves recover the shapes in the generator: a **U-shaped** window in vref (fails at both ends), a **step** in Idd near 5.45 mA, and a rising leakage effect (averaged over the vos > 0 / vos < 0 interaction, which PD alone cannot show; a 2-D PD or ICE curves split by vos would).

### 4.5 What the forest does **not** give you
- No coefficients, no p-values, no confidence intervals for an effect. Importance ranks; it does not test.
- No extrapolation: outside the training range every tree predicts its edge leaf, so the forest is flat (7.2).
- Probabilities from fully grown trees are pulled toward 0 and 1 on training dies and are not automatically calibrated on new dies (7.3).
""")]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what a random forest needs and how to prepare it

| Need | Why | What to do |
|---|---|---|
| Numeric columns | sklearn trees split numbers | one-hot or ordinal-encode categories (tester, probe card); ordinal is fine for trees and keeps $p$ small |
| **No** scaling | a split $x_j \le t$ is unchanged by any monotone transform of $x_j$ | leave mV, nA, ppm as they are; `log` of leakage changes nothing except float rounding |
| Missing values | sklearn 1.4+ forests accept `NaN` (each split learns which side missing values go) | keep `NaN`; add a "was skipped" flag if missingness itself is informative (stop-on-fail holes) |
| Enough rows per leaf | probabilities in a leaf with 1-2 dies are 0 or 1 | `min_samples_leaf` 3-10 for probabilities |
| Class balance | with 1 % fails, many trees see few fails | keep the data and move the threshold; or `class_weight="balanced_subsample"` (reweights inside each bootstrap) and **do not read the probabilities as fail rates** |
| Independent rows, or a grouped split | OOB and random CV assume independent dies | validate on held-out **lots** (Part 7.1, Part 8) |
| Not too many pure-noise columns | each split looks at only $m$ columns; with many noise columns the informative ones are rarely offered | pre-screen hundreds of WS columns (m15 / univariate), or raise `max_features` |
"""),
code(r"""
log_X = X.copy()
log_X[:, feats.index("ileak_ws_na")] = np.log(log_X[:, feats.index("ileak_ws_na")])
a = RandomForestClassifier(100, random_state=0, n_jobs=-1).fit(X[train], y_cls[train]).predict_proba(X[~train])[:, 1]
b_ = RandomForestClassifier(100, random_state=0, n_jobs=-1).fit(log_X[train], y_cls[train]).predict_proba(log_X[~train])[:, 1]
print(f"raw vs log(ileak): max |dP| = {np.abs(a - b_).max():.3f}, share of dies with identical P = {np.mean(a == b_):.3f} (only float rounding of thresholds differs)")
X_nan = X.copy()
X_nan[np.random.default_rng(1).random(X.shape) < 0.05] = np.nan
rf_nan = RandomForestClassifier(200, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(X_nan[train], y_cls[train])
print(f"5 % missing cells, no imputation: held-out AUC {roc_auc_score(y_cls[~train], rf_nan.predict_proba(X_nan[~train])[:, 1]):.3f} (complete data {auc_base:.3f})")
for cw in [None, "balanced_subsample"]:
    m_cw = RandomForestClassifier(200, min_samples_leaf=3, class_weight=cw, random_state=0, n_jobs=-1).fit(X[train], y_cls[train])
    p_cw = m_cw.predict_proba(X[~train])[:, 1]
    print(f"class_weight={str(cw):20s}: AUC {roc_auc_score(y_cls[~train], p_cw):.3f}, mean P {p_cw.mean():.3f} vs observed fail rate {y_cls[~train].mean():.3f}")
""")]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version: scikit-learn `RandomForestClassifier` / `RandomForestRegressor` (1.9)

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_estimators` | number of trees $B$ | `300`-`500` (more is never worse, only slower) | the $(1-\rho)\sigma^2/B$ term is negligible beyond a few hundred; check the OOB curve flattens |
| `max_features` | $m$: features offered at each split | classifier `"sqrt"` (default), regressor `1.0` default; try `0.33` and `0.5` | lower $m$ = lower $\rho$, higher per-tree variance; tune by OOB / grouped CV |
| `max_depth` | depth limit | `None` (grow fully) | bagging needs low-bias trees; control size with `min_samples_leaf` instead |
| `min_samples_leaf` | fewest dies in a leaf | `1` for regression, `3`-`10` for probabilities | larger leaves = smoother, better-calibrated probabilities |
| `min_samples_split`, `max_leaf_nodes`, `min_impurity_decrease`, `ccp_alpha` | other size controls | defaults | `min_samples_leaf` is the one to tune |
| `criterion` | split impurity | `"gini"` (classification), `"squared_error"` (regression) | `"entropy"` / `"log_loss"` gives near-identical forests |
| `bootstrap` | resample rows | `True` | `False` = no OOB and trees differ only by feature sampling |
| `max_samples` | bootstrap size (fraction of $n$) | `None` (= $n$); `0.3`-`0.5` for millions of dies | smaller samples = faster, more diverse trees |
| `oob_score` | compute the OOB score | `True` while developing | free validation (but see 7.1 for lots) |
| `class_weight` | weight per class | `None`; `"balanced_subsample"` for rare fails if the ranking is poor | reweighting inflates probabilities (Part 5) |
| `monotonic_cst` | force increasing / decreasing response per feature | `None`; `+1` for a parameter that can only increase risk | physics knowledge as a constraint |
| `n_jobs` | CPU cores | `-1` | trees are independent: perfectly parallel |
| `random_state` | seed | `0` | reproducible bootstraps and feature draws |
| `warm_start` | add trees to an existing forest | `False`; `True` to draw an OOB curve vs $B$ | |

Fitted attributes: `estimators_` (the trees), `feature_importances_` (MDI), `oob_score_`, `oob_decision_function_` / `oob_prediction_`. Use `predict_proba` (average of the trees' leaf class shares), not `predict` (threshold 0.5).

**OOB error vs number of trees** (PSDS › Ch. 6 › Random Forest › p.279 notes sklearn has no direct OOB curve; `warm_start` gives one):
"""),
code(r"""
warnings.filterwarnings("ignore", message="Some inputs do not have OOB scores")
curve_B = [10, 20, 40, 80, 150, 300]
oob_err = {}
for mf in ["sqrt", 1.0]:
    f_ws = RandomForestClassifier(warm_start=True, oob_score=True, max_features=mf, min_samples_leaf=3, random_state=0, n_jobs=-1)
    errs = []
    for B_ in curve_B:
        f_ws.set_params(n_estimators=B_).fit(X[train], y_cls[train])
        errs.append(log_loss(y_cls[train], np.clip(f_ws.oob_decision_function_[:, 1], 1e-6, 1 - 1e-6)))
    oob_err[mf] = errs
fig, ax = new_figure("OOB log-loss vs number of trees", "trees B", "OOB log-loss")
for mf, errs in oob_err.items():
    ax.plot(curve_B, errs, "o-", label=f"max_features={mf}")
ax.legend()
plt.show()
print("the curve falls and flattens: more trees never overfit, they only stop helping")
"""),
md(r"""
**The GPU option.** sklearn forests run on CPU cores only. Two GPU routes:
- **XGBoost random-forest mode**: `xgboost.XGBClassifier(n_estimators=1, num_parallel_tree=200, learning_rate=1.0, ...)` grows one boosting round of 200 parallel trees with row (`subsample`) and column (`colsample_bynode`) sampling, `device="cuda"` (the older `XGBRFClassifier` wrapper is deprecated). It is a histogram forest (m17 Part 6), close to but not identical with sklearn's.
- **RAPIDS cuML** `cuml.ensemble.RandomForestClassifier` (not installed in this environment; same API as sklearn).

The cell tries the GPU and **prints which device actually ran**; it never falls back silently. It is kept small so the notebook stays fast.
"""),
code(r"""
import json
import xgboost as xgb


def fit_xgbrf(Xtr, ytr, device):
    m = xgb.XGBClassifier(n_estimators=1, num_parallel_tree=200, max_depth=8, subsample=0.632, colsample_bynode=0.4,
                          learning_rate=1.0, tree_method="hist", device=device, random_state=0)
    m.fit(Xtr, ytr)
    return m


try:
    xrf = fit_xgbrf(X[train], y_cls[train], "cuda")
    device_used = json.loads(xrf.get_booster().save_config())["learner"]["generic_param"]["device"]
except Exception as exc:                                   # no CUDA build / no GPU: say so, then use the CPU
    print(f"GPU not available ({type(exc).__name__}: {str(exc)[:80]}); falling back to CPU")
    xrf = fit_xgbrf(X[train], y_cls[train], "cpu")
    device_used = "cpu"
print("XGBoost random forest ran on:", device_used)
xrf.set_params(device="cpu")                               # predict on CPU: the data are NumPy arrays in host memory
p_xrf = xrf.predict_proba(X[~train])[:, 1]
print(f"held-out AUC: XGBoost RF {roc_auc_score(y_cls[~train], p_xrf):.3f} vs sklearn RF {auc_base:.3f}")
""")]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run

| Failure | Symptom | Check |
|---|---|---|
| OOB / random CV on grouped dies | OOB score better than the score on a new lot | compare OOB with a held-out-lot score (7.1) |
| Extrapolation | flat prediction outside the training range (a shifted lot) | plot the prediction along one parameter beyond its range (7.2) |
| Overconfident leaves | probabilities near 0/1, poor log-loss on new dies | compare log-loss for `min_samples_leaf` 1 vs 5; reliability diagram (7.3) |
| MDI on training data | noise columns ranked above real ones | permutation importance on held-out lots (4.3) |
| Correlated twins | two probes of one quantity both look moderate | grouped permutation; cluster correlated columns first (4.3) |
| Lot-identifying columns | a tester setting (chuck temperature) ranks high | it only names the lot; check with a lot-wise split (Part 8, m17 Part 7) |
| Too few trees | importance ranks change between seeds | increase `n_estimators`; repeat with two seeds |

### 7.1 OOB on grouped data
Each lot has a hidden effect on the fail rate. Its OOB dies come from the **same** lots as the in-bag dies, so the forest can partly learn the lot effect (here through `chuck_temp_c`, which names the lot) and OOB looks better than a truly new lot.
"""),
code(r"""
rf_g = RandomForestClassifier(300, min_samples_leaf=3, oob_score=True, random_state=0, n_jobs=-1).fit(X[train], y_cls[train])
auc_oob = roc_auc_score(y_cls[train], rf_g.oob_decision_function_[:, 1])
auc_new = roc_auc_score(y_cls[~train], rf_g.predict_proba(X[~train])[:, 1])
print(f"OOB AUC (lots A-D) {auc_oob:.3f} vs AUC on new lots E-F {auc_new:.3f}")
print("treat OOB as a quick tuning aid; report the held-out-lot number")
"""),
md(r"""
### 7.2 Extrapolation
A lot shifted outside the training range of vref gets the prediction of the outermost leaves: the forest cannot continue a trend.
"""),
code(r"""
rf_1d = RandomForestRegressor(200, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(x1, y1)
wide = np.linspace(1240, 1260, 300)[:, None]
fig, ax = new_figure("Random forest cannot extrapolate", "vref_ws (mV)", "predicted ft_gain (ppm)")
ax.scatter(x1[:, 0], y1, s=5, alpha=0.3, color="grey")
ax.plot(wide[:, 0], rf_1d.predict(wide), color="C2", lw=2, label="forest")
ax.axvspan(x1.min(), x1.max(), color="C0", alpha=0.08, label="training range")
ax.legend()
plt.show()
"""),
md(r"""
### 7.3 Overconfident leaves
"""),
code(r"""
for leaf in [1, 5, 20]:
    m_l = RandomForestClassifier(300, min_samples_leaf=leaf, random_state=0, n_jobs=-1).fit(X[train], y_cls[train])
    p_l = np.clip(m_l.predict_proba(X[~train])[:, 1], 1e-4, 1 - 1e-4)
    print(f"min_samples_leaf={leaf:2d}: held-out log-loss {log_loss(y_cls[~train], p_l):.4f}, AUC {roc_auc_score(y_cls[~train], p_l):.3f}")
""")]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: rank WS parameters for an FT-fail root cause

**Engineering question.** FT fails rose. Which WS parameters carry the information about which dies will fail, and what is the shape of each effect? Protocol:
1. train on lots A-D; lots E and F (never seen) are the held-out evaluation;
2. a random forest with recommended settings (500 trees, `max_features="sqrt"`, `min_samples_leaf=3`);
3. rank with **permutation importance on the held-out lots**, plus a **grouped** permutation for the twin vref probes; compare with MDI;
4. look at the shape of the top effects (partial dependence);
5. as a by-product, a WS screen: capture, overkill and escapes on the held-out lots at a few thresholds.
"""),
code(r"""
rf8 = RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=3, random_state=0, n_jobs=-1)
rf8.fit(X[train], y_cls[train])
p8 = rf8.predict_proba(X[~train])[:, 1]
y8 = y_cls[~train]
print(f"held-out lots E-F: {len(y8)} dies, {y8.sum()} fails; AUC {roc_auc_score(y8, p8):.3f}, AP {average_precision_score(y8, p8):.3f} (baseline {y8.mean():.3f})")
pi8 = permutation_importance(rf8, X[~train], y8, scoring="roc_auc", n_repeats=10, random_state=0, n_jobs=-1)
rank = pd.DataFrame({"permutation AUC drop": pi8.importances_mean, "sd": pi8.importances_std,
                     "MDI": rf8.feature_importances_}, index=feats).sort_values("permutation AUC drop", ascending=False)
rank["MDI rank"] = rank["MDI"].rank(ascending=False).astype(int)
display(rank.round(4))
print(f"grouped (vref_ws_mv + vref_dup_mv): AUC drop {grouped_drop(rf8, X[~train], y8, [0, 1], n_rep=10):.3f}")
print("ground truth: vref (U-shape), ileak x vos, idd step matter; vref_dup is a twin; chuck_temp and noise_* carry no die-level signal")
"""),
code(r"""
def screen_table(p_, y_, thresholds):
    rows = []
    for t_ in thresholds:
        rej = p_ >= t_
        rows.append({"threshold": t_, "rejected": int(rej.sum()), "capture": rej[y_ == 1].mean(),
                     "overkill (good rejected)": int((rej & (y_ == 0)).sum()),
                     "escapes (bad kept)": int((~rej & (y_ == 1)).sum()),
                     "cost 20*esc + ovk": int(20 * (~rej & (y_ == 1)).sum() + (rej & (y_ == 0)).sum())})
    return pd.DataFrame(rows).set_index("threshold")


display(screen_table(p8, y8, [0.05, 0.1, 0.2, 0.5]).round(3))
lots_ho = df.loc[~train, "lot"].to_numpy()
display(pd.DataFrame([{"lot": g, "dies": int((lots_ho == g).sum()), "fails": int(y8[lots_ho == g].sum()),
                       "capture at 0.1": (p8[(lots_ho == g) & (y8 == 1)] >= 0.1).mean(),
                       "overkill at 0.1": int(((p8 >= 0.1) & (lots_ho == g) & (y8 == 0)).sum())}
                      for g in ["E", "F"]]).set_index("lot").round(3))
"""),
md(r"""
**How to read it.**
- Permutation importance on new lots puts `vref_ws_mv`, `idd_ws_ma`, `ileak_ws_na` and `vos_ws_uv` on top and the noise columns near 0 (some slightly negative: pure chance). MDI ranks noise columns much higher: never use MDI alone for a root-cause list.
- Each vref probe alone looks moderate; the grouped drop shows the true weight of "vref". In a real STDF table, cluster the highly correlated tests (same pad, same quantity at two temperatures) and permute clusters.
- The PD curves of Part 4.4 give the **shape** to hand to the device engineer: a two-sided vref window and an Idd step near 5.45 mA.
- The screen table gives both costs of any threshold, pooled and per lot.

**What this result does and does not support.** It supports "on lots the model never saw, the FT-fail risk is carried mostly by vref (both probes), Idd, leakage and offset, with a U-shaped vref effect and an Idd step". It does **not** support a causal claim (a parameter can be a symptom of the real cause), a statement about parameters that were not measured, a precise screen limit without the per-lot overkill/escape table, or confidence in effects that lie outside the training range.

### Summary
- Random forest = bagged deep trees + a random subset of `max_features` features per split, averaged.
- $\mathrm{Var}(\hat f) = \rho\sigma^2 + (1-\rho)\sigma^2/B$: more trees remove the second term; feature subsampling lowers $\rho$.
- About 36.8 % of dies are out of bag for each tree: OOB error is free validation, but optimistic for grouped (lot) data.
- MDI is biased (training data, noise columns, twins); use permutation importance on held-out lots, grouped for correlated tests; PD shows the shape.

Now open `assignment.ipynb`.
""")]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble._forest import _generate_sample_indices
from sklearn.inspection import partial_dependence
from sklearn.metrics import roc_auc_score
from dslearn.data import ws_ft_ensemble
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m16_random_forest")
df = ws_ft_ensemble(n=2000, fail_rate=0.08, seed=7)
feats = ["vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "chuck_temp_c",
         "noise_1", "noise_2", "noise_3", "noise_4"]
X = df[feats].to_numpy(np.float32).astype(np.float64)
y_reg = df["ft_gain_ppm"].to_numpy()
y_cls = df["ft_fail"].to_numpy()
train = (df["lot"] <= "D").to_numpy()
print(df.head(), "\nfail rate", y_cls.mean(), " train dies", train.sum())
"""

TASKS = [
    (r"""**Task 1 (the bootstrap).** Write `oob_fraction(n)` $= (1 - 1/n)^n$, the probability that a given die is out of bag in a bootstrap of size $n$ (Part 2.1).""",
     "def oob_fraction(n):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def oob_fraction(n):\n    return (1 - 1 / n) ** n",
     r"""check_function("T1 oob_fraction", oob_fraction, [(1, 0.0), (2, 0.25), (10, 0.9 ** 10), (100000, (1 - 1e-5) ** 100000)])
check("T1 limit is about e^-1", oob_fraction(10 ** 6), np.exp(-1), tol=1e-5)"""),
    (r"""**Task 2 (variance of the average).** Write `forest_variance(sigma2, rho, B)` $= \rho\sigma^2 + (1-\rho)\sigma^2/B$ (Part 2.2), and set `floor_09` = the variance that remains with $\sigma^2 = 4$, $\rho = 0.9$ and infinitely many trees.""",
     "def forest_variance(sigma2, rho, B):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nfloor_09 = None",
     "def forest_variance(sigma2, rho, B):\n    return rho * sigma2 + (1 - rho) * sigma2 / B\n\n\nfloor_09 = 0.9 * 4",
     r"""check_function("T2 forest_variance", forest_variance, [((1.0, 0.0, 10), 0.1), ((2.0, 1.0, 50), 2.0), ((4.0, 0.3, 100), 0.3 * 4 + 0.7 * 4 / 100)])
check("T2 floor_09", floor_09, 3.6)"""),
    (r"""**Task 3 (best SSE split).** Write `best_split(X, y)` returning `(j, t, gain)`: the feature index, the midpoint threshold and the SSE drop $S_L^2/n_L + S_R^2/n_R - S^2/n$ of the best split over all features (Part 3). Only consider thresholds between distinct values.""",
     "def best_split(X, y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def best_split(X, y):\n    n, S = len(y), y.sum()\n    best = (None, None, 0.0)\n    for j in range(X.shape[1]):\n        o = np.argsort(X[:, j], kind='stable')\n        xs = X[o, j]\n        SL = np.cumsum(y[o])[:-1]\n        nL = np.arange(1, n)\n        g = SL ** 2 / nL + (S - SL) ** 2 / (n - nL) - S ** 2 / n\n        g = np.where(xs[1:] > xs[:-1], g, -np.inf)\n        k = int(np.argmax(g))\n        if g[k] > best[2]:\n            best = (j, 0.5 * (xs[k] + xs[k + 1]), g[k])\n    return best",
     r"""_st = DecisionTreeRegressor(max_depth=1).fit(X, y_reg).tree_
_j, _t, _g = best_split(X, y_reg)
check("T3 feature", int(_j), int(_st.feature[0]))
check("T3 threshold", float(_t), float(_st.threshold[0]), tol=1e-6)
check("T3 SSE drop", float(_g), len(y_reg) * _st.impurity[0] - _st.weighted_n_node_samples[1:3] @ _st.impurity[1:3], tol=1e-6)"""),
    (r"""**Task 4 (OOB predictions by hand).** Fit `rf = RandomForestRegressor(n_estimators=40, max_features=0.5, min_samples_leaf=2, oob_score=True, random_state=0)` on all dies (`X`, `y_reg`). For each tree, get its bootstrap rows with `_generate_sample_indices(est.random_state, n, n, None)`, and build `oob_pred` = for each die, the mean prediction of the trees for which it was out of bag (Part 2.4).""",
     "rf = None          # YOUR CODE HERE\noob_pred = None",
     "rf = RandomForestRegressor(n_estimators=40, max_features=0.5, min_samples_leaf=2, oob_score=True, random_state=0).fit(X, y_reg)\nn = len(y_reg)\n_s, _c = np.zeros(n), np.zeros(n)\nfor est in rf.estimators_:\n    _in = np.bincount(_generate_sample_indices(est.random_state, n, n, None), minlength=n) > 0\n    _s[~_in] += est.predict(X[~_in])\n    _c[~_in] += 1\noob_pred = _s / _c",
     r"""_rf = RandomForestRegressor(n_estimators=40, max_features=0.5, min_samples_leaf=2, oob_score=True, random_state=0).fit(X, y_reg)
check_array("T4 oob_pred", oob_pred, _rf.oob_prediction_.ravel(), tol=1e-8)"""),
    (r"""**Task 5 (OOB R²).** From `oob_pred` compute `oob_r2` $= 1 - \sum(y - \hat y^{\text{OOB}})^2 / \sum(y - \bar y)^2$.""",
     "oob_r2 = None      # YOUR CODE HERE",
     "oob_r2 = 1 - np.sum((y_reg - oob_pred) ** 2) / np.sum((y_reg - y_reg.mean()) ** 2)",
     r"""check("T5 oob_r2", oob_r2, _rf.oob_score_, tol=1e-8)"""),
    (r"""**Task 6 (MDI by hand).** Write `mdi_tree(est)` returning the normalised impurity-decrease importance of one fitted sklearn tree from `est.tree_` (`children_left`, `children_right`, `feature`, `impurity`, `weighted_n_node_samples`), Part 4.2. Then `mdi_forest` = the mean of `mdi_tree` over `rf.estimators_`.""",
     "def mdi_tree(est):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nmdi_forest = None",
     "def mdi_tree(est):\n    t_ = est.tree_\n    imp = np.zeros(est.n_features_in_)\n    for k in range(t_.node_count):\n        L, R = t_.children_left[k], t_.children_right[k]\n        if L == -1:\n            continue\n        w = t_.weighted_n_node_samples\n        imp[t_.feature[k]] += w[k] * t_.impurity[k] - w[L] * t_.impurity[L] - w[R] * t_.impurity[R]\n    return imp / imp.sum()\n\n\nmdi_forest = np.mean([mdi_tree(e) for e in rf.estimators_], axis=0)",
     r"""check_array("T6 mdi_tree (first tree)", mdi_tree(_rf.estimators_[0]), _rf.estimators_[0].feature_importances_, tol=1e-8)
check_array("T6 mdi_forest", mdi_forest, _rf.feature_importances_, tol=1e-8)"""),
    (r"""**Task 7 (permutation importance, single and grouped).** Fit `clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0)` on the training lots (`X[train]`, `y_cls[train]`). On the held-out lots compute `auc_base`, then with `perm = np.random.default_rng(0).permutation(n_ho)` (`n_ho` = number of held-out dies): `drop_vref` = AUC drop when only column 0 is replaced by `Xh[perm, 0]`, and `drop_group` = AUC drop when columns 0 and 1 are both replaced with the **same** permutation (Part 4.3).""",
     "clf = None         # YOUR CODE HERE\nauc_base = None\ndrop_vref = None\ndrop_group = None",
     "clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0).fit(X[train], y_cls[train])\nXh, yh = X[~train], y_cls[~train]\nn_ho = len(yh)\nauc_base = roc_auc_score(yh, clf.predict_proba(Xh)[:, 1])\nperm = np.random.default_rng(0).permutation(n_ho)\n_X1 = Xh.copy()\n_X1[:, 0] = Xh[perm, 0]\ndrop_vref = auc_base - roc_auc_score(yh, clf.predict_proba(_X1)[:, 1])\n_X2 = Xh.copy()\n_X2[:, [0, 1]] = Xh[perm][:, [0, 1]]\ndrop_group = auc_base - roc_auc_score(yh, clf.predict_proba(_X2)[:, 1])",
     r"""_clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0).fit(X[train], y_cls[train])
_Xh, _yh = X[~train], y_cls[~train]
_b = roc_auc_score(_yh, _clf.predict_proba(_Xh)[:, 1])
_pm = np.random.default_rng(0).permutation(len(_yh))
_a = _Xh.copy(); _a[:, 0] = _Xh[_pm, 0]
_g = _Xh.copy(); _g[:, [0, 1]] = _Xh[_pm][:, [0, 1]]
check("T7 auc_base", auc_base, _b, tol=1e-8)
check("T7 drop_vref", drop_vref, _b - roc_auc_score(_yh, _clf.predict_proba(_a)[:, 1]), tol=1e-8)
check("T7 drop_group", drop_group, _b - roc_auc_score(_yh, _clf.predict_proba(_g)[:, 1]), tol=1e-8)
check("T7 grouped drop is larger (twin caveat)", bool(drop_group > drop_vref), True)"""),
    (r"""**Task 8 (partial dependence by hand).** For `clf` and the training dies `X[train]`, compute `pd_idd` = the partial dependence of $P(\text{fail})$ on `idd_ws_ma` (column 4) at the grid `grid_idd = np.linspace(4.6, 5.8, 13)` (Part 2.6 / 4.4).""",
     "grid_idd = np.linspace(4.6, 5.8, 13)\npd_idd = None      # YOUR CODE HERE",
     "grid_idd = np.linspace(4.6, 5.8, 13)\n_pd = []\nfor v in grid_idd:\n    _Xv = X[train].copy()\n    _Xv[:, 4] = v\n    _pd.append(clf.predict_proba(_Xv)[:, 1].mean())\npd_idd = np.array(_pd)",
     r"""_ref = partial_dependence(_clf, X[train], [4], method="brute", custom_values={4: np.linspace(4.6, 5.8, 13)})["average"][0]
check_array("T8 pd_idd", pd_idd, _ref, tol=1e-8)
check("T8 the Idd step raises the risk", bool(pd_idd[-1] > 1.5 * pd_idd[0]), True)"""),
    (r"""**Task 9 (balanced_subsample).** Fit `clf_bal` = the same classifier as Task 7 with `class_weight="balanced_subsample"`. On the held-out lots store `mean_p_plain` (mean $P$ of `clf`), `mean_p_bal` (of `clf_bal`) and `obs_rate` (observed fail rate).""",
     "clf_bal = None     # YOUR CODE HERE\nmean_p_plain = None\nmean_p_bal = None\nobs_rate = None",
     "clf_bal = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight='balanced_subsample', random_state=0).fit(X[train], y_cls[train])\nmean_p_plain = clf.predict_proba(X[~train])[:, 1].mean()\nmean_p_bal = clf_bal.predict_proba(X[~train])[:, 1].mean()\nobs_rate = y_cls[~train].mean()",
     r"""_cb = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample", random_state=0).fit(X[train], y_cls[train])
check("T9 mean_p_plain", mean_p_plain, _clf.predict_proba(_Xh)[:, 1].mean(), tol=1e-8)
check("T9 mean_p_bal", mean_p_bal, _cb.predict_proba(_Xh)[:, 1].mean(), tol=1e-8)
check("T9 obs_rate", obs_rate, _yh.mean())
check("T9 balanced raises the probabilities", bool(mean_p_bal > mean_p_plain), True)"""),
    (r"""**Task 10 (screen on the held-out lots).** With `clf` and threshold $t = 0.15$ on the held-out lots, compute `capture` (share of fails rejected), `overkill` (good dies rejected) and `escapes` (fails kept).""",
     "capture = None     # YOUR CODE HERE\noverkill = None\nescapes = None",
     "_p = clf.predict_proba(X[~train])[:, 1]\n_r = _p >= 0.15\n_y = y_cls[~train]\ncapture = _r[_y == 1].mean()\noverkill = int(np.sum(_r & (_y == 0)))\nescapes = int(np.sum(~_r & (_y == 1)))",
     r"""_pp = _clf.predict_proba(_Xh)[:, 1] >= 0.15
check("T10 capture", capture, _pp[_yh == 1].mean())
check("T10 overkill", overkill, int(np.sum(_pp & (_yh == 0))))
check("T10 escapes", escapes, int(np.sum(~_pp & (_yh == 1))))"""),
    (r"""**Task 11 (interpretation).** Answer with `True` / `False`:
- `more_trees_overfit`: does increasing `n_estimators` make a random forest overfit?
- `mdi_safe_for_root_cause`: is MDI (`feature_importances_`) alone a safe root-cause ranking?
- `oob_replaces_lot_holdout`: does the OOB score replace a held-out-lot evaluation when lots have their own fail level?
- `forest_extrapolates`: does a forest continue a trend beyond the training range?""",
     "more_trees_overfit = None  # YOUR CODE HERE\nmdi_safe_for_root_cause = None\noob_replaces_lot_holdout = None\nforest_extrapolates = None",
     "more_trees_overfit = False\nmdi_safe_for_root_cause = False\noob_replaces_lot_holdout = False\nforest_extrapolates = False",
     r"""check("T11 more_trees_overfit", more_trees_overfit, False)
check("T11 mdi_safe_for_root_cause", mdi_safe_for_root_cause, False)
check("T11 oob_replaces_lot_holdout", oob_replaces_lot_holdout, False)
check("T11 forest_extrapolates", forest_extrapolates, False)"""),
]


def build(kind: str):
    head = (f"# m16 Random forest: {kind}\n\n"
            "Data: 2000 dies with WS parameters (two vref probes, leakage, offset, Idd, chuck temperature, 4 noise columns), "
            "a continuous FT gain error `y_reg` and an FT fail flag `y_cls`, lots A-F. `train` selects lots A-D; lots E-F "
            "are held out. Write your code in the cells marked `# YOUR CODE HERE`, then run the check cell below it. "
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
