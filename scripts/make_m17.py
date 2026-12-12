"""Generate the m17 gradient boosting notebooks (lesson, assignment, solution) with nbformat.

Run: conda run -n ds_learning python scripts/make_m17.py
Idempotent: overwrites the three notebooks in modules/b2_kernels_trees/m17_gradient_boosting/.
Follows the full 8-part model template (course/module_template.md), same structure as make_m09.py.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent.parent / "modules" / "b2_kernels_trees" / "m17_gradient_boosting"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}


def md(text: str):
    return new_markdown_cell(text.strip("\n"))


def code(text: str):
    return new_code_cell(text.strip("\n"))


SETUP_LESSON = r"""
import json
import re
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, mean_squared_error
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from dslearn.data import ws_ft_ensemble
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m17_gradient_boosting")
use_style()
warnings.filterwarnings("ignore", message="The groups parameter is ignored")
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
"""

LESSON = []

# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m17 Gradient boosting (XGBoost / LightGBM / CatBoost): lesson

**Question the model answers:** the same as the random forest (m16), *"what FT result or fail probability do these WS readings predict?"*, but built in a different way. A forest averages many **independent** deep trees. Boosting adds many **small** trees **one after another**, each one fitted to the mistakes the sum of the previous trees still makes. It is the most accurate off-the-shelf method for tabular data (one row per die, columns = tests), and the one you will meet most often in yield and test analytics.

| Part | Content |
|---|---|
| 1 | How it thinks: fit the residuals, add a small correction, repeat |
| 2 | The math: boosting = gradient descent in function space (m05); residuals for MSE; gradient $p-y$ and hessian $p(1-p)$ for log-loss; shrinkage; XGBoost's regularised objective, leaf weight $-G/(H+\lambda)$ and split gain derived; subsampling; early stopping |
| 3 | Build it from scratch: gradient boosting matched to sklearn `GradientBoostingRegressor`; a second-order (XGBoost) booster matched to `xgboost` |
| 4 | Statistics: learning rate x number of trees, depth = interaction order, bias and variance, calibration |
| 5 | Data: no scaling, native missing values and categories, imbalance, monotone constraints |
| 6 | Library: XGBoost and LightGBM, every parameter explained; histogram vs exact; leaf-wise vs depth-wise; CatBoost in concept; GPU option |
| 7 | Failure modes with checks: overfitting without early stopping, early stopping on the test lot, lot leakage in random splits, `scale_pos_weight` probabilities |
| 8 | Apply to test data: WS -> FT fail prediction with lot-wise validation, and the screening threshold trade-off |

**Prerequisites:** m05 (gradient descent, Newton's method), m06 (log-loss), m09 (classification metrics, thresholds, overkill/escapes), m15 (trees), m16 (random forest, importance).

**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 6. Statistical Machine Learning › Boosting › p.288 (boosting vs bagging, "Porsche vs Honda Accord", key terms: AdaBoost, gradient boosting, stochastic gradient boosting).
- PSDS › Chapter 6 › Boosting / XGBoost › p.290 (`subsample` and `eta` as the two key parameters; shrinkage prevents overfitting).
- PSDS › Chapter 6 › Bagging and the Random Forest › p.277-288 (for the comparison with m16).
"""),
code(SETUP_LESSON)]

# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks

Same 1-D example as m16: FT gain error vs WS vref for 300 dies. Start from a constant prediction (the mean). Then repeat:
1. compute each die's **residual** $r_i = y_i - F(x_i)$ (what is still unexplained);
2. fit a **small** tree (depth 2) to the residuals;
3. add a **fraction** $\nu$ (the learning rate) of that tree to the prediction.

Each small tree is a weak, biased model; the sum of hundreds of them is a strong one. The right panel shows step 5: the residuals left after 4 trees and the 5th tree fitted to them.
"""),
code(r"""
df = ws_ft_ensemble(n=3000, fail_rate=0.08, seed=0)
sub = df.sample(300, random_state=0)
x1 = sub[["vref_ws_mv"]].to_numpy(np.float32).astype(np.float64)
y1 = sub["ft_gain_ppm"].to_numpy()
grid = np.linspace(1245.5, 1254.5, 400)[:, None]
nu = 0.3
F, Fg, snaps = np.full(len(y1), y1.mean()), np.full(len(grid), y1.mean()), {}
for m in range(1, 101):
    r = y1 - F
    t_m = DecisionTreeRegressor(max_depth=2).fit(x1, r)
    if m == 5:
        resid5, tree5 = r.copy(), t_m.predict(grid)
    F = F + nu * t_m.predict(x1)
    Fg = Fg + nu * t_m.predict(grid)
    if m in (1, 5, 20, 100):
        snaps[m] = Fg.copy()
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].scatter(x1[:, 0], y1, s=6, alpha=0.35, color="grey", label="dies")
for k, (m, f_) in enumerate(snaps.items()):
    axes[0].plot(grid[:, 0], f_, lw=1.8, color=f"C{k}", label=f"after {m} trees")
axes[0].set(title=rf"boosting with depth-2 trees, $\nu = {nu}$", xlabel="vref_ws (mV)", ylabel="ft_gain (ppm)")
axes[0].legend(fontsize=8)
axes[1].scatter(x1[:, 0], resid5, s=6, alpha=0.4, color="C3", label="residuals after 4 trees")
axes[1].plot(grid[:, 0], tree5, color="k", lw=2, label="tree 5 (fitted to these residuals)")
axes[1].axhline(0, color="grey", lw=0.8)
axes[1].set(title="what tree 5 learns", xlabel="vref_ws (mV)", ylabel="residual (ppm)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print(f"training RMSE after 100 trees: {np.sqrt(np.mean((y1 - F) ** 2)):.2f} ppm (the noise alone is 8 ppm plus the other inputs)")
"""),
md(r"""
**Key idea to keep:** bagging (m16) reduces **variance** by averaging strong, independent trees; boosting reduces **bias** by adding weak trees that correct each other. Because each new tree chases the remaining errors, boosting **can overfit** if you keep adding trees: the number of trees must be chosen (early stopping), unlike in a random forest (PSDS › Ch. 6 › Boosting › p.288: "bagging can be done with relatively little tuning, boosting requires much greater care").
""")]

# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math, step by step

**Notation.** Dies $i = 1..n$ with inputs $x_i$ and target $y_i$; a differentiable loss $\ell(y, F)$; the model after $m$ trees $F_m(x) = F_0 + \nu\sum_{k=1}^m f_k(x)$, where each $f_k$ is a regression tree and $\nu$ the learning rate (shrinkage).

### 2.1 Boosting is gradient descent in function space (link to m05)
In m05 we minimised $L(\theta)$ by $\theta \leftarrow \theta - \eta\nabla L(\theta)$. Here the "parameters" are the $n$ predictions $F(x_1), \dots, F(x_n)$ themselves. The total loss is $L = \sum_i \ell(y_i, F(x_i))$ and its gradient with respect to prediction $i$ is
$$g_i = \frac{\partial \ell(y_i, F)}{\partial F}\Big|_{F = F_{m-1}(x_i)}.$$
A gradient step would move every prediction by $-\nu g_i$. But we need a **function** that also works for new dies, so we fit a tree $f_m$ to the **negative gradients** $-g_i$ (the *pseudo-residuals*) and step along the tree:
$$F_m(x) = F_{m-1}(x) + \nu\,f_m(x),\qquad f_m \approx \arg\min_f \sum_i\big(-g_i - f(x_i)\big)^2.$$

### 2.2 Squared error: the pseudo-residuals are the residuals
With $\ell = \frac12(y - F)^2$: $g_i = \partial\ell/\partial F = -(y_i - F_{m-1}(x_i))$, so $-g_i = r_i$, the ordinary residual. "Fit a tree to the residuals" (Part 1) **is** gradient descent. Start: $F_0 = \arg\min_c \sum_i(y_i - c)^2 = \bar y$. Each leaf predicts the mean residual of its dies. This is exactly sklearn's `GradientBoostingRegressor(loss="squared_error")`.

### 2.3 Log-loss: gradient and hessian
For a 0/1 target the model works on the log-odds: $F$ = log-odds, $p = \sigma(F) = 1/(1+e^{-F})$ (m09). The log-loss of one die is $\ell(y, F) = -[y\log p + (1-y)\log(1-p)] = \log(1 + e^F) - yF$. Differentiate, using $\frac{d}{dF}\log(1+e^F) = \sigma(F)$:
$$g = \frac{\partial\ell}{\partial F} = p - y,\qquad h = \frac{\partial^2\ell}{\partial F^2} = \frac{d\sigma}{dF} = p(1-p).$$
The gradient is again "prediction minus label"; the hessian (the curvature) is largest for uncertain dies ($p \approx 0.5$) and tiny for dies the model is already sure about. Start: $F_0 = \log\frac{\bar y}{1 - \bar y}$, the log-odds of the fail rate.

### 2.4 Shrinkage and the number of trees
The learning rate $\nu \in (0, 1]$ multiplies every tree. Smaller $\nu$ = smaller steps = more trees needed, but a smoother path that generalises better (each tree commits less to the noise it fitted). In practice $\nu \times M$ is roughly constant for the same fit: halving $\nu$ roughly doubles the trees needed (Part 4.1). PSDS calls $\nu$ `eta` (Ch. 6 › XGBoost › p.290).

### 2.5 XGBoost: a regularised, second-order objective
XGBoost adds a penalty on each tree $f$ with $T$ leaves and leaf weights $w_1..w_T$:
$$\mathcal L^{(m)} = \sum_i \ell\big(y_i, F_{m-1}(x_i) + f(x_i)\big) + \gamma T + \frac12\lambda\sum_{j=1}^T w_j^2.$$
**Second-order Taylor expansion** of the loss around the current prediction (as in Newton's method, m05):
$$\ell(y_i, F_{m-1} + f) \approx \ell(y_i, F_{m-1}) + g_i f(x_i) + \frac12 h_i f(x_i)^2.$$
Drop the constant first term. A tree is piecewise constant: every die in leaf $j$ (set $I_j$) gets $f(x_i) = w_j$. Group the sum by leaves, with $G_j = \sum_{i\in I_j} g_i$ and $H_j = \sum_{i\in I_j} h_i$:
$$\tilde{\mathcal L} = \sum_{j=1}^T\Big[G_j w_j + \frac12(H_j + \lambda)w_j^2\Big] + \gamma T.$$
Each bracket is a parabola in $w_j$. Set its derivative to zero, $G_j + (H_j + \lambda)w_j = 0$:
$$\boxed{w_j^* = -\frac{G_j}{H_j + \lambda}}\qquad\Rightarrow\qquad \tilde{\mathcal L}^* = -\frac12\sum_{j=1}^T\frac{G_j^2}{H_j + \lambda} + \gamma T.$$
$w^*$ is one Newton step per leaf; $\lambda$ shrinks leaves with little hessian (few or very certain dies) toward 0. For squared error ($g = F - y$, $h = 1$, $\lambda = 0$) it gives the mean residual of the leaf, as in 2.2.

**The split gain.** Splitting a leaf into left $L$ and right $R$ replaces one term $-\frac12\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}$ by two terms and adds one leaf ($+\gamma$). The decrease of the objective is
$$\boxed{\text{Gain} = \frac12\Big[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\Big] - \gamma}$$
Split only if Gain > 0, so $\gamma$ is the minimum improvement a split must bring (pre-pruning). Implementation note: the `xgboost` library reports and compares $\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G^2}{H+\lambda}$ **without** the $\frac12$ against `gamma`, so its `gamma` equals $2\gamma$ of this formula (we verify this in Part 3). `min_child_weight` requires $H_L, H_R \ge$ that value: with log-loss, $H = \sum p(1-p)$ is roughly "the number of uncertain dies", so it stops leaves built on a handful of near-certain dies.

### 2.6 Subsampling (stochastic gradient boosting)
Fit each tree on a random fraction `subsample` of the dies (without replacement) and/or a random fraction of the columns (`colsample_bytree`). It decorrelates the trees as in m16, adds a little noise that regularises, and speeds up training (PSDS › Ch. 6 › XGBoost › p.290: "subsample makes boosting act like the random forest").

### 2.7 Early stopping
Keep a **validation** set (here: a whole lot the model does not train on). After every tree compute the validation loss; stop when it has not improved for `patience` rounds and keep the best round $M^* = \arg\min_m L_{\text{valid}}(m)$. The validation lot is then "used up": the final performance must be reported on yet another lot (Part 7.2).
"""),
code(r"""
yb_demo = np.array([0, 1, 1, 0])
F_demo = np.array([-2.0, 0.5, 1.5, 3.0])
loss = lambda F_: np.log1p(np.exp(F_)) - yb_demo * F_
eps = 1e-5
g_num = (loss(F_demo + eps) - loss(F_demo - eps)) / (2 * eps)
h_num = (loss(F_demo + eps) - 2 * loss(F_demo) + loss(F_demo - eps)) / eps ** 2
p_demo = 1 / (1 + np.exp(-F_demo))
print("g: formula p - y   ", (p_demo - yb_demo).round(6), "  numeric", g_num.round(6))
print("h: formula p(1 - p)", (p_demo * (1 - p_demo)).round(6), "  numeric", h_num.round(4))
G_, H_, lam_ = -3.0, 2.0, 1.0
w_grid = np.linspace(-3, 4, 701)
obj = G_ * w_grid + 0.5 * (H_ + lam_) * w_grid ** 2
print(f"leaf with G = {G_}, H = {H_}, lambda = {lam_}: w* = -G/(H+lambda) = {-G_ / (H_ + lam_):.4f}, "
      f"grid minimum at {w_grid[np.argmin(obj)]:.4f}; objective at w* = {obj.min():.4f} = -G^2/(2(H+lambda)) = {-G_ ** 2 / (2 * (H_ + lam_)):.4f}")
""")]

# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy only)

One tree builder covers both cases, because both are "minimise $\sum_j [G_jw_j + \frac12(H_j + \lambda)w_j^2]$":
- **squared error:** $g = F - y$, $h = 1$, $\lambda = 0$: the split score $G_L^2/H_L + G_R^2/H_R - G^2/H$ is exactly the SSE drop of m16 and the leaf value $-G/H$ the mean residual;
- **log-loss, XGBoost style:** $g = p - y$, $h = p(1-p)$, $\lambda$, `min_child_weight`.

For each feature, sort once and take cumulative sums of $g$ and $h$: that gives $G_L, H_L$ for every threshold at once. Inputs are rounded to float32 as in sklearn and XGBoost.
"""),
code(r"""
feats = ["vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "chuck_temp_c",
         "noise_1", "noise_2", "noise_3", "noise_4"]
X = df[feats].to_numpy(np.float32).astype(np.float64)
y_reg = df["ft_gain_ppm"].to_numpy()
y_cls = df["ft_fail"].to_numpy()


def best_split(X, g, h, lam, min_child_h=0.0):
    # returns (score, feature, threshold); score = G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam)  (no 1/2)
    n = len(g)
    G, H = g.sum(), h.sum()
    parent = G * G / (H + lam)
    best = (0.0, None, None)
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable")
        xs = X[o, j]
        GL, HL = np.cumsum(g[o])[:-1], np.cumsum(h[o])[:-1]
        ok = (xs[1:] > xs[:-1]) & (HL >= min_child_h) & (H - HL >= min_child_h)
        score = np.where(ok, GL ** 2 / (HL + lam) + (G - GL) ** 2 / (H - HL + lam) - parent, -np.inf)
        k = int(np.argmax(score))
        if score[k] > best[0] + 1e-12:
            best = (score[k], j, 0.5 * (xs[k] + xs[k + 1]))
    return best


def grow(X, g, h, lam, max_depth, min_gain=1e-12, min_child_h=0.0, depth=0):
    score, j, t = best_split(X, g, h, lam, min_child_h) if depth < max_depth else (0.0, None, None)
    if j is None or score <= min_gain:
        return ("leaf", -g.sum() / (h.sum() + lam))            # w* = -G / (H + lambda)
    m = X[:, j] <= t
    return ("node", j, t, grow(X[m], g[m], h[m], lam, max_depth, min_gain, min_child_h, depth + 1),
            grow(X[~m], g[~m], h[~m], lam, max_depth, min_gain, min_child_h, depth + 1))


def predict_tree(node, X):
    if node[0] == "leaf":
        return np.full(len(X), node[1])
    _, j, t, left, right = node
    out = np.empty(len(X))
    m = X[:, j] <= t
    out[m] = predict_tree(left, X[m])
    out[~m] = predict_tree(right, X[~m])
    return out


def boost_mse(X, y, lr, n_trees, max_depth):
    F = np.full(len(y), y.mean())
    for _ in range(n_trees):
        tree = grow(X, F - y, np.ones(len(y)), 0.0, max_depth)    # g = F - y, h = 1, lambda = 0
        F = F + lr * predict_tree(tree, X)
    return F


t_start = time.time()
F_ours = boost_mse(X, y_reg, 0.1, 60, 3)
gbr = GradientBoostingRegressor(learning_rate=0.1, n_estimators=60, max_depth=3, random_state=0).fit(X, y_reg)
print(f"from-scratch boosting (60 trees, depth 3) in {time.time() - t_start:.1f} s")
print(f"max |ours - sklearn GradientBoostingRegressor| = {np.abs(F_ours - gbr.predict(X)).max():.2e} ppm")
"""),
md(r"""
**The XGBoost booster from scratch.** Log-loss, start at the log-odds of `base_score` (we set it to the fail rate), `lambda` = 1, `eta` = 0.3, depth 3, `min_child_weight` = 1, exact greedy splits (`tree_method="exact"`). XGBoost also refuses splits whose score is below $10^{-6}$; we use the same `min_gain`.
"""),
code(r"""
lam, eta, n_rounds, depth = 1.0, 0.3, 10, 3
base = y_cls.mean()
F = np.full(len(y_cls), np.log(base / (1 - base)))
t_start = time.time()
for _ in range(n_rounds):
    p = 1 / (1 + np.exp(-F))
    tree = grow(X, p - y_cls, p * (1 - p), lam, depth, min_gain=1e-6, min_child_h=1.0)
    F = F + eta * predict_tree(tree, X)
params = {"objective": "binary:logistic", "tree_method": "exact", "max_depth": depth, "eta": eta, "lambda": lam,
          "base_score": base, "min_child_weight": 1.0}
bst = xgb.train(params, xgb.DMatrix(X, label=y_cls), n_rounds)
F_xgb = bst.predict(xgb.DMatrix(X), output_margin=True)
print(f"from scratch in {time.time() - t_start:.1f} s; max |margin ours - xgboost| = {np.abs(F - F_xgb).max():.2e}")
p0 = np.full(len(y_cls), base)
s0, j0, t0 = best_split(X, p0 - y_cls, p0 * (1 - p0), lam, 1.0)
root = bst.get_dump(with_stats=True)[0].splitlines()[0]
print("xgboost root of tree 1:", root)
print(f"ours: split f{j0} < {t0:.5f}, score (no 1/2) = {s0:.5f}  ->  paper gain = score/2 - gamma = {s0 / 2:.5f}")
"""),
md(r"""
**Checking the `gamma` convention.** Take the node with the smallest reported gain in a depth-2 tree; set `gamma` just below and just above that number. If `xgboost` compared against $\frac12[\cdot]$, the split would disappear already at half that value.
"""),
code(r"""
b2 = xgb.train({**params, "max_depth": 2}, xgb.DMatrix(X, label=y_cls), 1)
gains = [float(v) for v in re.findall(r"gain=([0-9.eE+-]+)", b2.get_dump(with_stats=True)[0])]
g_min = min(gains)
for gam in [0.6 * g_min, 0.99 * g_min, 1.01 * g_min]:
    b_g = xgb.train({**params, "max_depth": 2, "gamma": gam}, xgb.DMatrix(X, label=y_cls), 1)
    print(f"gamma = {gam:8.4f}: leaves {b_g.get_dump()[0].count('leaf=')}")
print(f"the weakest split (reported gain {g_min:.4f}) survives gamma = 0.6x and 0.99x its gain and is pruned at 1.01x:")
print("xgboost's gamma is compared with the bracket WITHOUT the 1/2")
""")]

# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. The statistics behind it

Split used from here on: **train** = lots A-D, **valid** (early stopping, tuning) = lot E, **test** (reported once) = lot F.

### 4.1 Learning rate x number of trees
Each curve is the validation log-loss after every tree. A large $\nu$ reaches its best quickly and then overfits (the curve turns up); a small $\nu$ needs many more trees, reaches a similar or slightly better minimum and overfits more slowly. Choose $\nu$ small enough (0.03-0.1) and let early stopping pick the number of trees.
"""),
code(r"""
lots = df["lot"].to_numpy()
tr, va, te = lots <= "D", lots == "E", lots == "F"
dtr, dva = xgb.DMatrix(X[tr], label=y_cls[tr]), xgb.DMatrix(X[va], label=y_cls[va])


def curves(params, n_rounds):
    ev = {}
    xgb.train({"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "seed": 0, **params},
              dtr, n_rounds, evals=[(dtr, "train"), (dva, "valid")], evals_result=ev, verbose_eval=False)
    return np.array(ev["train"]["logloss"]), np.array(ev["valid"]["logloss"])


fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for k, lr_ in enumerate([0.3, 0.1, 0.03]):
    c_tr, c_va = curves({"eta": lr_, "max_depth": 3}, 600)
    axes[0].plot(c_va, color=f"C{k}", label=rf"valid, $\nu = {lr_}$ (best {c_va.min():.4f} at {c_va.argmin() + 1})")
    axes[0].plot(c_tr, color=f"C{k}", ls=":", lw=1)
axes[0].set(xlabel="number of trees", ylabel="log-loss", title="learning rate: dotted = train, solid = valid lot E", ylim=(0.15, 0.3))
axes[0].legend(fontsize=8)
for k, d_ in enumerate([1, 2, 4, 6]):
    c_tr, c_va = curves({"eta": 0.05, "max_depth": d_}, 600)
    axes[1].plot(c_va, color=f"C{k}", label=f"depth {d_} (best {c_va.min():.4f})")
axes[1].set(xlabel="number of trees", ylabel="valid log-loss", title=r"tree depth, $\nu = 0.05$", ylim=(0.15, 0.3))
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
"""),
md(r"""
### 4.2 Depth = order of interaction
A sum of **stumps** (depth 1) is an *additive* model $F(x) = \sum_j g_j(x_j)$: it can learn the U-shape in vref and the Idd step, but not the "leakage matters only when vos > 0" interaction. Depth 2 allows two-way interactions, depth $d$ up to $d$-way. Test data usually need 2-6. Deeper trees fit faster and overfit faster.

### 4.3 Bias, variance, calibration
- Boosting starts from a high-bias model (a constant) and lowers the bias tree by tree; shrinkage, subsampling, $\lambda$, $\gamma$ and early stopping control the variance it accumulates.
- With log-loss and early stopping the probabilities are usually close to calibrated, because the model minimises log-loss directly. Check on the valid lot: mean predicted vs observed fail rate, and a reliability diagram (m09 Part 4.8).
"""),
code(r"""
m_es = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                         tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", random_state=0)
m_es.fit(X[tr], y_cls[tr], eval_set=[(X[va], y_cls[va])], verbose=False)
p_va = m_es.predict_proba(X[va])[:, 1]
print(f"early stopping kept {m_es.best_iteration + 1} trees; valid lot E: mean P {p_va.mean():.4f} vs observed {y_cls[va].mean():.4f}, "
      f"AUC {roc_auc_score(y_cls[va], p_va):.3f}")
q = np.quantile(p_va, np.linspace(0, 1, 6))
k_bin = np.clip(np.searchsorted(q, p_va, side="right") - 1, 0, 4)
display(pd.DataFrame({"mean predicted": [p_va[k_bin == b].mean() for b in range(5)],
                      "observed fail rate": [y_cls[va][k_bin == b].mean() for b in range(5)]},
                     index=[f"quintile {b + 1}" for b in range(5)]).round(4))
""")]

# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data: what gradient boosting needs and how to prepare it

| Need | Why | What to do |
|---|---|---|
| **No** scaling | trees split on order, not on distance | leave the native units |
| Missing values | XGBoost / LightGBM / HistGB learn a **default direction** per split for missing values | keep `NaN`; add a "skipped" flag if missingness is caused by a fail (stop-on-fail) |
| Categories | XGBoost (`enable_categorical=True` with pandas `category` dtype), LightGBM (`categorical_feature`) and CatBoost split categories natively | for a tester / probe-card id use native categories; never feed a lot id you want to generalise beyond (Part 7.3) |
| Class imbalance | log-loss works with 1-5 % fails | keep the data, move the threshold; `scale_pos_weight` = $n_0/n_1$ improves the ranking only sometimes and inflates the probabilities (7.4) |
| Monotone physics | e.g. "more leakage never lowers the fail risk" | `monotone_constraints` (+1 / -1 / 0 per feature): smaller variance, explainable |
| A grouped split | lots share hidden effects | validate and early-stop on whole lots |
"""),
code(r"""
X_nan = X.copy()
X_nan[np.random.default_rng(2).random(X.shape) < 0.05] = np.nan
m_nan = xgb.XGBClassifier(n_estimators=m_es.best_iteration + 1, learning_rate=0.05, max_depth=3, tree_method="hist", random_state=0)
m_nan.fit(X_nan[tr], y_cls[tr])
print(f"5 % missing cells, no imputation: valid AUC {roc_auc_score(y_cls[va], m_nan.predict_proba(X_nan[va])[:, 1]):.3f}")
mono = tuple(1 if f == "ileak_ws_na" else 0 for f in feats)
m_mono = xgb.XGBClassifier(n_estimators=m_es.best_iteration + 1, learning_rate=0.05, max_depth=3, tree_method="hist",
                           monotone_constraints=mono, random_state=0).fit(X[tr], y_cls[tr])
grid_leak = np.linspace(0.3, 4, 30)
X_probe = np.tile(np.median(X[tr], axis=0), (30, 1))
X_probe[:, feats.index("vos_ws_uv")] = 30.0
X_probe[:, feats.index("ileak_ws_na")] = grid_leak
pr = m_mono.predict_proba(X_probe)[:, 1]
print("monotone in leakage (non-decreasing along the grid):", bool(np.all(np.diff(pr) >= -1e-12)))
""")]

# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library versions: XGBoost and LightGBM (and sklearn, CatBoost)

### 6.1 XGBoost (`xgboost.XGBClassifier`, 3.x)

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `n_estimators` | maximum number of trees | `1000-3000` **with** `early_stopping_rounds` | the real number is chosen by early stopping |
| `learning_rate` (`eta`) | shrinkage $\nu$ | `0.05` (0.03-0.1) | small steps generalise better (4.1); 0.3 default is for quick tests |
| `early_stopping_rounds` | patience | `50` | stop when the valid loss has not improved for 50 trees |
| `eval_metric` | what early stopping watches | `"logloss"` (or `"aucpr"` for very rare fails) | log-loss also watches calibration |
| `max_depth` | depth of each tree = interaction order | `3`-`6` (start at 4) | test data rarely need more than 4-way interactions (4.2) |
| `min_child_weight` | minimum hessian sum $H$ per leaf | `1`-`10` | with log-loss $H \approx$ number of uncertain dies: stops leaves on a few dies |
| `gamma` (`min_split_loss`) | minimum gain per split (compared without the $\frac12$, Part 3) | `0` to start, `0.1`-`1` if trees are noisy | pre-pruning |
| `reg_lambda` ($\lambda$) | L2 shrinkage of leaf weights, in $-G/(H+\lambda)$ | `1` (default), try `5` | damps leaves with small $H$ |
| `reg_alpha` | L1 on leaf weights | `0` | rarely needed |
| `subsample` | share of dies per tree (no replacement) | `0.8` | stochastic boosting (2.6) |
| `colsample_bytree` / `_bynode` | share of features per tree / per split | `0.8` / `1.0` | decorrelates trees, helps with many correlated WS tests |
| `scale_pos_weight` | weight of the fails | `1` | $n_0/n_1$ inflates the probabilities (7.4) |
| `max_delta_step` | caps each leaf update | `0`; `1` for extreme imbalance | stabilises Newton steps when $H \to 0$ |
| `tree_method` | split finding | `"hist"` | 256-bin histograms: fast, as accurate as `"exact"` in practice |
| `max_bin` | number of histogram bins | `256` | more bins = finer thresholds, slower |
| `device` | CPU or GPU | `"cuda"` if available, else `"cpu"` | same result, much faster for large data |
| `monotone_constraints`, `interaction_constraints` | physics constraints | when known | Part 5 |
| `objective` | loss | `"binary:logistic"` (fail/pass), `"reg:squarederror"` (parametric), `"multi:softprob"` (bins) | |
| `random_state`, `n_jobs` | seed, CPU threads | `0`, `-1` | |

### 6.2 LightGBM (`lightgbm.LGBMClassifier`, 4.x)

LightGBM also uses histograms, but grows trees **leaf-wise**: it always splits the leaf with the largest gain anywhere in the tree, so trees are unbalanced and deep along the hard regions. XGBoost (and LightGBM's alternative) grows **depth-wise** (level by level). Leaf-wise reaches a lower loss with the same number of leaves, and overfits small data more easily, so its main size control is `num_leaves`, not `max_depth`.

| Parameter | Plain words | Recommended | Why |
|---|---|---|---|
| `num_leaves` | maximum leaves per tree | `15`-`31` (keep $<2^{\text{max\_depth}}$) | the main complexity knob of a leaf-wise tree |
| `max_depth` | depth limit | `-1` (none) or `6` as a safety net | |
| `min_child_samples` | minimum dies per leaf | `20` (default); `50` for rare fails | the most important guard against overfitting |
| `min_child_weight` | minimum hessian per leaf | `1e-3` (default) | as XGBoost |
| `learning_rate`, `n_estimators` | as XGBoost | `0.05`, `2000` + early stopping | |
| `subsample` + `subsample_freq` | row sampling (needs `subsample_freq=1`!) | `0.8`, `1` | otherwise `subsample` is ignored |
| `colsample_bytree` | feature sampling | `0.8` | |
| `reg_lambda`, `reg_alpha`, `min_split_gain` | $\lambda$, L1, $\gamma$ | `1`, `0`, `0` | |
| `max_bin` | histogram bins | `255` | |
| `is_unbalance` / `scale_pos_weight` | class weighting | off | same caveat as XGBoost |
| `verbose` | logging | `-1` | silence |
| `device_type` | `"cpu"` / `"gpu"` / `"cuda"` | `"cpu"` (the pip/conda build here is CPU) | |

### 6.3 sklearn and CatBoost
- `sklearn.ensemble.GradientBoostingRegressor/Classifier`: the textbook algorithm (exact splits, first-order trees, Newton leaf values); fine for $n$ up to ~$10^4$. `HistGradientBoostingClassifier`: sklearn's LightGBM-like histogram booster with native NaN and early stopping (`early_stopping=True`, `validation_fraction` is a **random** split, so pass your own lot split instead).
- **CatBoost** (not installed here, concepts only): (1) **ordered target statistics** for categorical features: a category is replaced by the mean target of the rows *before* it in a random order, so a row never sees its own label (no target leakage from encoding); (2) **ordered boosting**: the residual of a row is computed by a model that has not seen that row, which removes a subtle bias of plain boosting on small data; (3) **symmetric (oblivious) trees**: the same split is used at every node of a level, so a depth-6 tree is a lookup table of 64 cells: fast and strongly regularised. Good default when there are many categorical columns (tester, handler, probe card, site).
"""),
code(r"""
def fit_xgb(device):
    m = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", device=device, early_stopping_rounds=50, eval_metric="logloss", random_state=0)
    m.fit(X[tr], y_cls[tr], eval_set=[(X[va], y_cls[va])], verbose=False)
    return m


try:
    m_dev = fit_xgb("cuda")
    device_used = json.loads(m_dev.get_booster().save_config())["learner"]["generic_param"]["device"]
except Exception as exc:                                  # no CUDA build / no GPU: say so, then use the CPU
    print(f"GPU not available ({type(exc).__name__}: {str(exc)[:80]}); falling back to CPU")
    m_dev = fit_xgb("cpu")
    device_used = "cpu"
print("XGBoost ran on:", device_used, f"| best number of trees {m_dev.best_iteration + 1}")
lgbm = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
lgbm.fit(X[tr], y_cls[tr], eval_set=[(X[va], y_cls[va])], eval_metric="binary_logloss",
         callbacks=[lgb.early_stopping(50, verbose=False)])
p_x, p_l = m_es.predict_proba(X[va])[:, 1], lgbm.predict_proba(X[va])[:, 1]
print(f"valid lot E: XGBoost AUC {roc_auc_score(y_cls[va], p_x):.3f} ({m_es.best_iteration + 1} trees), "
      f"LightGBM AUC {roc_auc_score(y_cls[va], p_l):.3f} ({lgbm.best_iteration_} trees)")
""")]

# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes, each with a check you can run

| Failure | Symptom | Check |
|---|---|---|
| No early stopping / $\nu$ too large | valid loss rises while train loss keeps falling | plot train and valid curves (4.1, 7.1) |
| Early stopping on the test lot | the reported score is optimistic | stop on a valid lot, report on a third lot (7.2) |
| Random split with lot effects | a column that only names the lot (tester setting, date) looks predictive | compare random-split CV with lot-wise CV (7.3) |
| `scale_pos_weight` / `is_unbalance` | mean predicted P far above the fail rate | calibration-in-the-large (7.4) |
| Extrapolation | flat prediction outside the training range | as in m16 Part 7.2 |
| Target leakage | a column measured **after** FT (retest flag, FT bin) | ask for every column "is it known at WS time?" |

### 7.1 Overfitting without early stopping
"""),
code(r"""
c_tr, c_va = curves({"eta": 0.3, "max_depth": 6}, 400)
print(f"eta 0.3, depth 6: best valid log-loss {c_va.min():.4f} at tree {c_va.argmin() + 1}; after 400 trees {c_va[-1]:.4f} "
      f"(train {c_tr[-1]:.4f}): the extra trees fit the training noise")
"""),
md(r"""
### 7.2 Early stopping on the test lot
Choosing the number of trees on lot F and then reporting lot F reuses the test data for a decision. With a single lot the optimism is small but always in the same direction; with many tuned settings it grows.
"""),
code(r"""
d_te = xgb.DMatrix(X[te], label=y_cls[te])
ev = {}
bst_t = xgb.train({"objective": "binary:logistic", "eval_metric": "logloss", "eta": 0.05, "max_depth": 3, "tree_method": "hist", "seed": 0},
                  dtr, 1000, evals=[(dva, "valid"), (d_te, "test")], evals_result=ev, verbose_eval=False)
ll_va, ll_te = np.array(ev["valid"]["logloss"]), np.array(ev["test"]["logloss"])
print(f"honest: stop on lot E at {ll_va.argmin() + 1} trees -> test lot F log-loss {ll_te[ll_va.argmin()]:.4f}")
print(f"leaky : stop on lot F at {ll_te.argmin() + 1} trees -> test lot F log-loss {ll_te.min():.4f} (looks better, is not)")
"""),
md(r"""
### 7.3 Lot leakage in random splits
`chuck_temp_c` is a tester setting: constant within a lot, different between lots. It carries **no** die-level information, but with a random split the model learns "this temperature = that lot = that lot's fail level" and the score looks real. Here with a stronger lot effect (`lot_sd=3`) and a model that sees only the chuck temperature:
"""),
code(r"""
d_lot = ws_ft_ensemble(n=3000, lot_sd=3.0, seed=0)
temp_only = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)
auc_rand = cross_val_score(temp_only, d_lot[["chuck_temp_c"]], d_lot["ft_fail"], scoring="roc_auc",
                           cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
auc_lot = cross_val_score(temp_only, d_lot[["chuck_temp_c"]], d_lot["ft_fail"], scoring="roc_auc",
                          cv=GroupKFold(6), groups=d_lot["lot"]).mean()
print(f"chuck temperature only: random 5-fold AUC {auc_rand:.3f} vs lot-wise (leave one lot out) AUC {auc_lot:.3f}")
print("a random split rewards recognising the lot; on a new lot that knowledge is worth nothing (AUC ~0.5)")
"""),
md(r"""
### 7.4 `scale_pos_weight` inflates the probabilities
"""),
code(r"""
spw = (y_cls[tr] == 0).sum() / (y_cls[tr] == 1).sum()
for w in [1.0, spw]:
    m_w = xgb.XGBClassifier(n_estimators=m_es.best_iteration + 1, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                            tree_method="hist", scale_pos_weight=w, random_state=0).fit(X[tr], y_cls[tr])
    p_w = m_w.predict_proba(X[va])[:, 1]
    print(f"scale_pos_weight {w:5.1f}: AUC {roc_auc_score(y_cls[va], p_w):.3f}, mean P {p_w.mean():.3f} vs observed {y_cls[va].mean():.3f}")
""")]

# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: WS -> FT fail prediction with lot-wise validation

**Engineering question.** Can a boosted model on WS parameters flag the dies that will fail FT, on a lot it has never seen, and what does each threshold cost? Protocol:
1. **tune** `max_depth` by leave-one-lot-out CV on lots A-E (each fold: train on 4 lots, early-stop and score on the left-out lot);
2. **final fit** on lots A-D, early stopping on lot E;
3. **report once** on lot F: AUC, AP, calibration, and the screening table (capture, overkill, escapes, cost with escape:overkill = 20:1); choose the threshold on lot E, not F;
4. compare with the m16 random forest on the same split.
"""),
code(r"""
ae = lots <= "E"
cv_rows = []
for d_ in [2, 3, 4]:
    scores, trees = [], []
    for lot_out in "ABCDE":
        fit_m, out_m = ae & (lots != lot_out), lots == lot_out
        m_cv = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=d_, subsample=0.8, colsample_bytree=0.8,
                                 tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", random_state=0)
        m_cv.fit(X[fit_m], y_cls[fit_m], eval_set=[(X[out_m], y_cls[out_m])], verbose=False)
        scores.append(roc_auc_score(y_cls[out_m], m_cv.predict_proba(X[out_m])[:, 1]))
        trees.append(m_cv.best_iteration + 1)
    cv_rows.append({"max_depth": d_, "mean AUC (leave one lot out)": np.mean(scores), "sd": np.std(scores), "median trees": np.median(trees)})
cv_tab = pd.DataFrame(cv_rows).set_index("max_depth")
display(cv_tab.round(4))
best_depth = int(cv_tab["mean AUC (leave one lot out)"].idxmax())
print("chosen max_depth:", best_depth, "(the left-out lot also set the early stop, so these AUCs are slightly optimistic: only used to rank depths)")
"""),
code(r"""
final = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=best_depth, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", early_stopping_rounds=50, eval_metric="logloss", random_state=0)
final.fit(X[tr], y_cls[tr], eval_set=[(X[va], y_cls[va])], verbose=False)
p_E, p_F = final.predict_proba(X[va])[:, 1], final.predict_proba(X[te])[:, 1]
yE, yF = y_cls[va], y_cls[te]
grid_t = np.linspace(0.01, 0.6, 120)
cost_E = [20 * np.sum((p_E < t_) & (yE == 1)) + np.sum((p_E >= t_) & (yE == 0)) for t_ in grid_t]
t_E = grid_t[int(np.argmin(cost_E))]
rf_cmp = RandomForestClassifier(500, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(X[tr], y_cls[tr])
print(f"lot F: {len(yF)} dies, {yF.sum()} fails | boosting AUC {roc_auc_score(yF, p_F):.3f}, AP {average_precision_score(yF, p_F):.3f}; "
      f"random forest AUC {roc_auc_score(yF, rf_cmp.predict_proba(X[te])[:, 1]):.3f}")
print(f"calibration on F: mean P {p_F.mean():.4f} vs observed {yF.mean():.4f}; threshold chosen on lot E (cost 20:1): t = {t_E:.3f}")


def screen_table(p_, y_, thresholds):
    rows = []
    for name, t_ in thresholds:
        rej = p_ >= t_
        rows.append({"threshold": name, "t": t_, "rejected": int(rej.sum()), "capture": rej[y_ == 1].mean(),
                     "overkill (good rejected)": int((rej & (y_ == 0)).sum()), "escapes (bad kept)": int((~rej & (y_ == 1)).sum()),
                     "cost 20*esc + ovk": int(20 * (~rej & (y_ == 1)).sum() + (rej & (y_ == 0)).sum())})
    return pd.DataFrame(rows).set_index("threshold")


display(screen_table(p_F, yF, [("0.5 (default)", 0.5), ("chosen on lot E", t_E), ("1/21 (cost rule, m09)", 1 / 21), ("reject nothing", 1.01)]).round(3))
ovk_F = [int(np.sum((p_F >= t_) & (yF == 0))) for t_ in grid_t]
esc_F = [int(np.sum((p_F < t_) & (yF == 1))) for t_ in grid_t]
fig, ax = new_figure("Lot F: the threshold trades overkill against escapes", "threshold t (log)", "dies in lot F")
ax.plot(grid_t, ovk_F, label="overkill (good dies rejected)")
ax.plot(grid_t, esc_F, label="escapes (bad dies kept)")
ax.axvline(t_E, color="C3", ls="--", label=f"t chosen on lot E = {t_E:.3f}")
ax.set_xscale("log")
ax.legend()
plt.show()
"""),
md(r"""
**How to read it.**
- The leave-one-lot-out table ranks the depths on lots the model did not train on; the differences between depths are small compared with the lot-to-lot spread (the sd column). Do not over-tune.
- On lot F the boosted model and the forest rank dies about equally well here (the truth is a few simple shapes); boosting usually pulls ahead with many weak, interacting parameters and enough data.
- The default threshold 0.5 rejects almost nothing. The threshold chosen on lot E from the 20:1 cost catches most fails at the overkill the table states. Whether that is acceptable is a business decision: the table gives both costs.

**What this result does and does not support.** It supports "on one new lot (F) a WS-only boosted model ranks dies by FT-fail risk with the AUC above, and at a 20:1 escape:overkill cost a threshold chosen on lot E gives the capture/overkill/escapes shown". It does **not** support a production limit from one test lot (repeat on several new lots), claims about lots with a process shift outside the training range, or reading the trees as causes; for "which parameters" use m16 Part 8 (permutation importance on held-out lots) or SHAP (m43).

### Summary
- Boosting = gradient descent in function space: each tree fits the negative gradient (residuals for MSE, $y - p$ for log-loss), scaled by $\nu$.
- XGBoost: second-order objective, leaf weight $w^* = -G/(H+\lambda)$, gain $\frac12[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}]-\gamma$.
- Tune $\nu$ small, depth 3-6, subsample 0.8, and let early stopping on a **separate lot** choose the number of trees; report on a third lot.
- LightGBM: histograms + leaf-wise growth (`num_leaves`); CatBoost: ordered target statistics and symmetric trees.

Now open `assignment.ipynb`.
""")]

# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import re
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from dslearn.data import ws_ft_ensemble
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m17_gradient_boosting")
df = ws_ft_ensemble(n=2500, fail_rate=0.08, seed=11)
feats = ["vref_ws_mv", "vref_dup_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "chuck_temp_c",
         "noise_1", "noise_2", "noise_3", "noise_4"]
X = df[feats].to_numpy(np.float32).astype(np.float64)
y_reg = df["ft_gain_ppm"].to_numpy()
y_cls = df["ft_fail"].to_numpy()
lots = df["lot"].to_numpy()
tr, va, te = lots <= "D", lots == "E", lots == "F"
print(df.head(), "\nfail rate", y_cls.mean(), " train/valid/test dies", tr.sum(), va.sum(), te.sum())
"""

TASKS = [
    (r"""**Task 1 (gradient and hessian of log-loss).** Write `grad_hess(F, y)` returning the tuple `(g, h)` with $g = p - y$, $h = p(1-p)$, $p = \sigma(F)$ (Part 2.3). It must work on arrays.""",
     "def grad_hess(F, y):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def grad_hess(F, y):\n    p = 1 / (1 + np.exp(-np.asarray(F, dtype=float)))\n    return p - y, p * (1 - p)",
     r"""_F = np.array([-1.0, 0.0, 2.0]); _y = np.array([0, 1, 1])
_p = 1 / (1 + np.exp(-_F))
check_array("T1 g", grad_hess(_F, _y)[0], _p - _y)
check_array("T1 h", grad_hess(_F, _y)[1], _p * (1 - _p))"""),
    (r"""**Task 2 (leaf weight and split gain).** Write `leaf_weight(G, H, lam)` $= -G/(H+\lambda)$ and `split_gain(GL, HL, GR, HR, lam, gamma)` $= \frac12\big[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\big] - \gamma$ (Part 2.5).""",
     "def leaf_weight(G, H, lam):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\ndef split_gain(GL, HL, GR, HR, lam, gamma):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def leaf_weight(G, H, lam):\n    return -G / (H + lam)\n\n\ndef split_gain(GL, HL, GR, HR, lam, gamma):\n    return 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - (GL + GR) ** 2 / (HL + HR + lam)) - gamma",
     r"""check_function("T2 leaf_weight", leaf_weight, [((-3.0, 2.0, 1.0), 1.0), ((4.0, 1.0, 0.0), -4.0), ((0.5, 9.0, 1.0), -0.05)])
check_function("T2 split_gain", split_gain, [((-3.0, 2.0, 3.0, 2.0, 1.0, 0.0), 0.5 * (9 / 3 + 9 / 3 - 0 / 5)), ((2.0, 1.0, 2.0, 1.0, 0.0, 0.5), 0.5 * (4 + 4 - 16 / 2) - 0.5)])"""),
    (r"""**Task 3 (the root split of an XGBoost tree).** At the start (all $p$ = the training fail rate `base = y_cls[tr].mean()`), compute on the training dies `g, h` and find the best root split over all features: `root_j` (feature index), `root_t` (midpoint threshold) and `root_score` $= \frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}$ with $\lambda = 1$ (no $\frac12$: the number xgboost reports), only for splits with $H_L \ge 1$ and $H_R \ge 1$ (`min_child_weight`).""",
     "base = y_cls[tr].mean()\nroot_j = None     # YOUR CODE HERE\nroot_t = None\nroot_score = None",
     "base = y_cls[tr].mean()\n_Xt, _yt = X[tr], y_cls[tr]\n_g, _h = base - _yt, np.full(len(_yt), base * (1 - base))\n_G, _H = _g.sum(), _h.sum()\nroot_j, root_t, root_score = None, None, 0.0\nfor j in range(_Xt.shape[1]):\n    o = np.argsort(_Xt[:, j], kind='stable')\n    xs = _Xt[o, j]\n    GL, HL = np.cumsum(_g[o])[:-1], np.cumsum(_h[o])[:-1]\n    ok = (xs[1:] > xs[:-1]) & (HL >= 1) & (_H - HL >= 1)\n    s = np.where(ok, GL ** 2 / (HL + 1) + (_G - GL) ** 2 / (_H - HL + 1) - _G ** 2 / (_H + 1), -np.inf)\n    k = int(np.argmax(s))\n    if s[k] > root_score:\n        root_j, root_t, root_score = j, 0.5 * (xs[k] + xs[k + 1]), s[k]",
     r"""_b = xgb.train({"objective": "binary:logistic", "tree_method": "exact", "max_depth": 1, "lambda": 1.0, "min_child_weight": 1.0,
                "base_score": float(y_cls[tr].mean())}, xgb.DMatrix(X[tr], label=y_cls[tr]), 1)
_m = re.match(r"0:\[f(\d+)<([0-9.eE+-]+)\].*gain=([0-9.eE+-]+)", _b.get_dump(with_stats=True)[0].splitlines()[0])
check("T3 root_j", int(root_j), int(_m.group(1)))
check("T3 root_t", float(root_t), float(_m.group(2)), tol=1e-5)
check("T3 root_score", float(root_score), float(_m.group(3)), tol=1e-4)"""),
    (r"""**Task 4 (gradient boosting for squared error).** Write `gb_fit_predict(X, y, lr, n_trees, depth)`: start at $F_0 = \bar y$, then `n_trees` times fit `DecisionTreeRegressor(max_depth=depth, random_state=0)` to the residuals $y - F$ and add `lr` times its prediction (Part 2.2). Return the training predictions $F$.""",
     "def gb_fit_predict(X, y, lr, n_trees, depth):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def gb_fit_predict(X, y, lr, n_trees, depth):\n    F = np.full(len(y), y.mean())\n    for _ in range(n_trees):\n        F = F + lr * DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, y - F).predict(X)\n    return F",
     r"""_gbr = GradientBoostingRegressor(learning_rate=0.2, n_estimators=40, max_depth=2, random_state=0).fit(X, y_reg)
check_array("T4 gb_fit_predict == sklearn", gb_fit_predict(X, y_reg, 0.2, 40, 2), _gbr.predict(X), tol=1e-8)"""),
    (r"""**Task 5 (validation curve and best round).** Train with `xgb.train({"objective": "binary:logistic", "eval_metric": "logloss", "eta": 0.1, "max_depth": 3, "tree_method": "hist", "seed": 0}, dtrain, 300, evals=[(dvalid, "valid")], evals_result=ev, verbose_eval=False)` on the training lots with lot E as `dvalid`. Store `valid_curve` (the 300 valid log-losses as an array) and `best_round` = the 1-based number of trees with the lowest valid log-loss.""",
     "valid_curve = None  # YOUR CODE HERE\nbest_round = None",
     "dtrain = xgb.DMatrix(X[tr], label=y_cls[tr])\ndvalid = xgb.DMatrix(X[va], label=y_cls[va])\nev = {}\nxgb.train({'objective': 'binary:logistic', 'eval_metric': 'logloss', 'eta': 0.1, 'max_depth': 3, 'tree_method': 'hist', 'seed': 0}, dtrain, 300, evals=[(dvalid, 'valid')], evals_result=ev, verbose_eval=False)\nvalid_curve = np.array(ev['valid']['logloss'])\nbest_round = int(np.argmin(valid_curve)) + 1",
     r"""_ev = {}
xgb.train({"objective": "binary:logistic", "eval_metric": "logloss", "eta": 0.1, "max_depth": 3, "tree_method": "hist", "seed": 0},
          xgb.DMatrix(X[tr], label=y_cls[tr]), 300, evals=[(xgb.DMatrix(X[va], label=y_cls[va]), "valid")], evals_result=_ev, verbose_eval=False)
_c = np.array(_ev["valid"]["logloss"])
check_array("T5 valid_curve", valid_curve, _c, tol=1e-6)
check("T5 best_round", best_round, int(np.argmin(_c)) + 1)"""),
    (r"""**Task 6 (the early-stopping rule).** Write `early_stop(losses, patience)`: walk through the list; keep the best (lowest) loss so far; stop as soon as `patience` consecutive rounds bring no improvement. Return the 1-based round of the best loss at the moment you stop (or at the end of the list).""",
     "def early_stop(losses, patience):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def early_stop(losses, patience):\n    best, best_i, wait = np.inf, 0, 0\n    for i, l in enumerate(losses):\n        if l < best:\n            best, best_i, wait = l, i, 0\n        else:\n            wait += 1\n            if wait >= patience:\n                break\n    return best_i + 1",
     r"""check_function("T6 early_stop", early_stop, [(([5, 4, 3, 3.5, 3.6, 2.0], 2), 3), (([5, 4, 3, 3.5, 3.6, 2.0], 3), 6), (([1, 2, 3], 5), 1), (([3, 2, 1], 1), 3)])"""),
    (r"""**Task 7 (lot leakage).** With `d_lot = ws_ft_ensemble(n=3000, lot_sd=3.0, seed=0)` and the model `DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)` on the single column `chuck_temp_c`, compute `auc_random` = mean ROC-AUC with `StratifiedKFold(5, shuffle=True, random_state=0)` and `auc_lot` = mean ROC-AUC with `GroupKFold(6)` grouped by lot (Part 7.3).""",
     "auc_random = None  # YOUR CODE HERE\nauc_lot = None",
     "d_lot = ws_ft_ensemble(n=3000, lot_sd=3.0, seed=0)\n_mdl = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)\nauc_random = cross_val_score(_mdl, d_lot[['chuck_temp_c']], d_lot['ft_fail'], scoring='roc_auc', cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()\nauc_lot = cross_val_score(_mdl, d_lot[['chuck_temp_c']], d_lot['ft_fail'], scoring='roc_auc', cv=GroupKFold(6), groups=d_lot['lot']).mean()",
     r"""_d = ws_ft_ensemble(n=3000, lot_sd=3.0, seed=0)
_t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0)
_ar = cross_val_score(_t, _d[["chuck_temp_c"]], _d["ft_fail"], scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
_al = cross_val_score(_t, _d[["chuck_temp_c"]], _d["ft_fail"], scoring="roc_auc", cv=GroupKFold(6), groups=_d["lot"]).mean()
check("T7 auc_random", auc_random, _ar, tol=1e-8)
check("T7 auc_lot", auc_lot, _al, tol=1e-8)
check("T7 the random split is optimistic", bool(auc_random > auc_lot + 0.05), True)"""),
    (r"""**Task 8 (threshold chosen on lot E, judged on lot F).** Fit `clf = xgb.XGBClassifier(n_estimators=best_round, learning_rate=0.1, max_depth=3, tree_method="hist", random_state=0)` on the training lots. On lot E find `t_best` = the threshold in `np.linspace(0.01, 0.6, 60)` with the lowest cost $20\,n_{\text{esc}} + n_{\text{ovk}}$ (first one if tied). On lot F at `t_best` compute `capture_F`, `overkill_F` and `escapes_F`.""",
     "t_best = None      # YOUR CODE HERE\ncapture_F = None\noverkill_F = None\nescapes_F = None",
     "clf = xgb.XGBClassifier(n_estimators=best_round, learning_rate=0.1, max_depth=3, tree_method='hist', random_state=0).fit(X[tr], y_cls[tr])\n_pE, _pF = clf.predict_proba(X[va])[:, 1], clf.predict_proba(X[te])[:, 1]\n_yE, _yF = y_cls[va], y_cls[te]\n_grid = np.linspace(0.01, 0.6, 60)\n_cost = [20 * np.sum((_pE < t) & (_yE == 1)) + np.sum((_pE >= t) & (_yE == 0)) for t in _grid]\nt_best = _grid[int(np.argmin(_cost))]\n_r = _pF >= t_best\ncapture_F = _r[_yF == 1].mean()\noverkill_F = int(np.sum(_r & (_yF == 0)))\nescapes_F = int(np.sum(~_r & (_yF == 1)))",
     r"""_c8 = xgb.XGBClassifier(n_estimators=int(np.argmin(_c)) + 1, learning_rate=0.1, max_depth=3, tree_method="hist", random_state=0).fit(X[tr], y_cls[tr])
_pe, _pf = _c8.predict_proba(X[va])[:, 1], _c8.predict_proba(X[te])[:, 1]
_gr = np.linspace(0.01, 0.6, 60)
_tb = _gr[int(np.argmin([20 * np.sum((_pe < t) & (y_cls[va] == 1)) + np.sum((_pe >= t) & (y_cls[va] == 0)) for t in _gr]))]
_rf = _pf >= _tb
_yf = y_cls[te]
check("T8 t_best", t_best, _tb)
check("T8 capture_F", capture_F, _rf[_yf == 1].mean())
check("T8 overkill_F", overkill_F, int(np.sum(_rf & (_yf == 0))))
check("T8 escapes_F", escapes_F, int(np.sum(~_rf & (_yf == 1))))"""),
    (r"""**Task 9 (interpretation).** Answer with `True` / `False`:
- `smaller_lr_needs_more_trees`: does a smaller learning rate need more trees for the same fit?
- `boosting_never_overfits`: can you add boosting trees forever without overfitting?
- `early_stop_on_test_is_fine`: is it fine to early-stop on the lot you report?
- `stumps_capture_interactions`: can a sum of depth-1 trees capture the leakage x offset interaction?""",
     "smaller_lr_needs_more_trees = None  # YOUR CODE HERE\nboosting_never_overfits = None\nearly_stop_on_test_is_fine = None\nstumps_capture_interactions = None",
     "smaller_lr_needs_more_trees = True\nboosting_never_overfits = False\nearly_stop_on_test_is_fine = False\nstumps_capture_interactions = False",
     r"""check("T9 smaller_lr_needs_more_trees", smaller_lr_needs_more_trees, True)
check("T9 boosting_never_overfits", boosting_never_overfits, False)
check("T9 early_stop_on_test_is_fine", early_stop_on_test_is_fine, False)
check("T9 stumps_capture_interactions", stumps_capture_interactions, False)"""),
]


def build(kind: str):
    head = (f"# m17 Gradient boosting: {kind}\n\n"
            "Data: 2500 dies with WS parameters, a continuous FT gain error `y_reg` and an FT fail flag `y_cls`, lots A-F. "
            "`tr` = lots A-D (train), `va` = lot E (validation / early stopping), `te` = lot F (test, reported once). "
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
