"""Generate the m43 Explainability (SHAP) notebooks (lesson, assignment, solution) with nbformat.
Run: ~/miniforge3/envs/ds_learning/bin/python scripts/make_m43.py
Idempotent: overwrites the three notebooks in modules/b6_trustworthy/m43_explainability_shap/.
Follows the 8-part model template (course/module_template.md), same structure as make_m22.py.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b6_trustworthy" / "m43_explainability_shap"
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
import xgboost as xgb
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.metrics import roc_auc_score
from dslearn.data import ws_ft_ensemble
from dslearn.data_m43 import (ws_ft_shap, FEATS_M43, features_m43, true_logit_m43, all_masks, shapley_weight,
                              values_interventional, values_conditional_gauss, shapley_from_values, kernel_weight,
                              kernel_shap_from_values)
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m43_explainability_shap")
use_style()
warnings.filterwarnings("ignore", category=UserWarning)
np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.precision", 4)
def pick_device():
    try:
        xgb.XGBClassifier(n_estimators=2, device="cuda").fit(np.random.rand(50, 2), np.arange(50) % 2)
        return "cuda"
    except Exception:
        return "cpu"
DEVICE = pick_device()
print("shap", shap.__version__, "| xgboost", xgb.__version__, "| xgboost training device:", DEVICE)
"""
LESSON = []
# ---------------------------------------------------------------- intro
LESSON += [md(r"""
# m43 Explainability (SHAP): lesson
**Question this module answers:** *"My WS -> FT fail model rejects this die (or this lot fails at 3x the usual rate). **Which WS parameters** made the model say so, how much each one contributed, and can I trust that answer enough to act on it?"*
A model you cannot explain cannot be released as a screen: the product engineer must know *why* a die is killed, and failure analysis needs a short list of parameters to look at. This module builds the explanation tools from scratch, verifies each one against the library, and then shows where they lie.
| Part | Content |
|---|---|
| 1 | How it thinks: global vs local explanations; the WS -> FT data with lots, wafers and a vth excursion lot |
| 2 | The math: permutation importance, partial dependence / ICE, Shapley values (formula, 4 axioms), KernelSHAP as weighted least squares (kernel derived), TreeSHAP idea, interventional vs observational value functions |
| 3 | Build it from scratch (NumPy): permutation importance (matched to sklearn bit for bit), PD/ICE (matched to sklearn), exact Shapley enumeration (matched to `shap.TreeExplainer`), the axioms checked, KernelSHAP (matched to `shap.KernelExplainer`), path-dependent TreeSHAP by enumeration (matched to xgboost `pred_contribs`), conditional SHAP |
| 4 | Statistics: what a SHAP value is (and is not), global = mean abs SHAP, correlated features split credit, stability |
| 5 | Data: background set, link space (log-odds vs probability), transforms, grouped splits |
| 6 | Library: `shap.TreeExplainer`, `shap.KernelExplainer`, xgboost `pred_contribs`, sklearn `permutation_importance` / `partial_dependence`, every parameter |
| 7 | Failure modes, each with a check: the correlated proxy (SHAP is not causal), twin probes splitting credit, lot-identifying features, background choice, probability-space explanations |
| 8 | Apply to test data: cost-based screen on new lots, explain each rejected die and each lot, compare with m16 / m17 importances, graded assignment |
**Prerequisites:** m15 / m16 / m17 (trees, random forest, boosting and their importances), m03 (conditional expectation, multivariate normal), m07 (weighted least squares), m41 (lot-grouped validation), m42 (rare fails, cost-based thresholds).
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck, 2nd ed.) › Chapter 4. Regression and Prediction › Interpreting the Regression Equation / Correlated Predictors › p.188 (correlated predictors make the size and even the sign of a coefficient hard to interpret: the same trap hits importance and SHAP).
- Practical Statistics for Data Scientists › Chapter 4. Regression and Prediction › Interpreting the Regression Equation / Multicollinearity › p.190 (near-duplicate predictors; trees tolerate them, but "nonredundancy in predictor variables is still a virtue").
- Practical Statistics for Data Scientists › Chapter 1. Exploratory Data Analysis › Correlation › p.48 (the shuffling idea behind permutation tests, reused here as permutation importance).
- Primary literature (not in the course library, no page numbers): L. S. Shapley, "A value for n-person games" (1953); S. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions" (NeurIPS 2017, KernelSHAP); S. Lundberg et al., "From local explanations to global understanding with explainable AI for trees" (Nature Machine Intelligence 2020, TreeSHAP); D. Janzing et al., "Feature relevance quantification in explainable AI: a causal problem" (AISTATS 2020, interventional vs observational).
"""),
code(SETUP_LESSON)]
# ---------------------------------------------------------------- part 1
LESSON += [md(r"""
## Part 1. How it thinks
Two different questions hide behind "explain the model":
- **Global:** *over all dies, which WS parameters does the model rely on?* (a ranking, like the m16 permutation importance or the m17 gain).
- **Local:** *for this one die (or this one lot), why is its predicted fail risk what it is?* (a signed split of this die's score into per-parameter pieces).
SHAP answers the local question in a way that adds up: the pieces sum exactly to "this die's score minus the average score". Averaging the absolute pieces over dies then gives a global ranking for free, and averaging the signed pieces over one lot tells you which parameters push that lot's risk up.
**The data.** `ws_ft_shap`: 10 lots in test order (L01 ... L10) x 4 wafers x 500 dies = 20 000 dies, FT fail rate 2 %. The truth (known here, never in real life) is
$$\text{log-odds} = b_0 + 1.3\,z_{vth} + 1.1\,z_{leak}\,[v_{os} > 0] + 1.5\,[z_{rds} > 1.5]$$
`idd_ws_ua` is a **proxy**: it correlates with vth (r about 0.9) but has **no effect** on FT. `noise_1` carries nothing. Lot L07 has a +1 sd vth excursion (a lot-to-lot shift), so its fail rate is about 3x the others. Split by lot in time order: L01-L06 train, L07-L08 validation (threshold choice), L09-L10 test.
"""),
code(r"""
df = ws_ft_shap(dies_per_wafer=500, seed=0)
X = features_m43(df)
y = df["ft_fail"].to_numpy()
lots = df["lot"].to_numpy()
tr = (df["lot_seq"] <= 6).to_numpy(); va = df["lot_seq"].between(7, 8).to_numpy(); te = (df["lot_seq"] >= 9).to_numpy()
print(df.shape, "fail rate", round(y.mean(), 4), "| corr(vth, idd) =", round(np.corrcoef(X[:, 0], X[:, 1])[0, 1], 3))
print(df.groupby("lot")["ft_fail"].agg(["mean", "sum"]).T.round(3))
fig, ax = new_figure("FT fail rate per lot (test order): L07 is the vth excursion lot", "lot", "FT fail rate")
fr = df.groupby("lot")["ft_fail"].mean()
ax.bar(fr.index, fr.values, color=["C3" if l == "L07" else "C0" for l in fr.index])
plt.show()
"""),
md(r"""
The model: a small XGBoost classifier (150 trees, depth 3, `min_child_weight=20`: strong regularisation because only about 240 dies fail in the training lots). Every explanation below works on the **raw margin** $f(x)$ = log-odds, because that is where tree contributions add up; probability is a non-linear squash of it (Part 5).
"""),
code(r"""
PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, min_child_weight=20,
              reg_lambda=5.0, random_state=0, n_jobs=4)
model = xgb.XGBClassifier(device=DEVICE, **PARAMS).fit(X[tr], y[tr])
model.set_params(device="cpu")             # explain on the CPU (predictions on NumPy arrays)
print("trained on:", DEVICE)
f = lambda Z: model.predict(np.asarray(Z, float), output_margin=True)   # log-odds
p = model.predict_proba(X)[:, 1]
print("AUC  validation lots:", round(roc_auc_score(y[va], p[va]), 3), " test lots:", round(roc_auc_score(y[te], p[te]), 3),
      " (AUC of the true probability on the test lots:", round(roc_auc_score(y[te], df['p_true'][te]), 3), ")")
""")]
# ---------------------------------------------------------------- part 2
LESSON += [md(r"""
## Part 2. The math
### 2.1 Permutation importance (global)
For a fitted model $f$, a score $s$ (here ROC AUC) on held-out dies $(X, y)$ and a feature $j$, shuffle column $j$ (repeat $R$ times) and measure the drop:
$$PI_j = s(f; X, y) - \frac1R\sum_{r=1}^{R} s\big(f; X^{(j,\pi_r)}, y\big)$$
Shuffling keeps the marginal distribution of $x_j$ but breaks its link with $y$ **and with the other features**. **Trap with correlated features:** if vth and its proxy idd are both inputs, shuffling vth alone creates impossible dies (vth high, idd low) and the model can still read most of the vth information from idd, so *both* look less important than the pair really is. Permute correlated groups together (grouped permutation, as in m16).
### 2.2 Partial dependence and ICE (global shape, local curves)
The **individual conditional expectation** (ICE) curve of die $i$ sets feature $j$ to a grid value $t$ and keeps the die's other features: $\mathrm{ICE}_i(t) = f(t, x_{i,-j})$. The **partial dependence** is their average:
$$PD_j(t) = \frac1n \sum_{i=1}^{n} f\big(t, x_{i,-j}\big)$$
PD shows the *shape* (slope, step, U) of the effect; ICE curves that are not parallel reveal an **interaction** (the leakage effect exists only when vos > 0). The same correlated-feature trap applies: PD averages over impossible combinations.
### 2.3 Shapley values (local)
Cooperative game: $M$ players (features) produce a payout $v(S)$ for every coalition $S \subseteq \{1..M\}$. For explaining die $x$, $v(S)$ is "the model's expected output when only the features in $S$ are known to equal $x_S$". The Shapley value of feature $j$ is its marginal contribution $v(S \cup \{j\}) - v(S)$ averaged over all orders in which the features could join:
$$\phi_j = \sum_{S \subseteq \{1..M\}\setminus\{j\}} \frac{|S|!\,(M - |S| - 1)!}{M!}\,\Big[v(S \cup \{j\}) - v(S)\Big]$$
Why that weight: there are $M!$ join orders; in $|S|!\,(M-|S|-1)!$ of them exactly the players of $S$ come before $j$ and the rest after. It is the **only** attribution satisfying four axioms:
1. **Efficiency:** $\sum_j \phi_j = v(\text{all}) - v(\emptyset) = f(x) - E[f(X)]$. (For SHAP: the pieces add up to "this die minus the average die".)
2. **Symmetry:** if $v(S\cup\{i\}) = v(S\cup\{j\})$ for every $S$, then $\phi_i = \phi_j$.
3. **Dummy (null player):** if $v(S \cup \{j\}) = v(S)$ for every $S$, then $\phi_j = 0$.
4. **Additivity (linearity):** for two games, $\phi_j(v + w) = \phi_j(v) + \phi_j(w)$. A tree ensemble is a sum of trees, so its SHAP values are the sum of the per-tree SHAP values: this is what makes TreeSHAP possible.
Exact enumeration costs $2^M$ evaluations of $v$, fine for $M = 6$ (64 coalitions), impossible for $M = 300$ WS tests.
### 2.4 Two value functions: interventional vs observational
- **Interventional (marginal):** $v(S) = E_{X_{\bar S}}\big[f(x_S, X_{\bar S})\big]$, the unknown features are drawn from their **marginal** distribution (a background set), independently of $x_S$. With a background $B$ of rows $b$: $v(S) = \frac{1}{|B|}\sum_{b\in B} f(x_S, b_{\bar S})$. This explains **the model** ("which inputs does $f$ use?"), and is what `TreeExplainer(data=B, feature_perturbation="interventional")` computes exactly.
- **Observational (conditional):** $v(S) = E\big[f(X) \mid X_S = x_S\big]$, the unknown features follow their **conditional** distribution given $x_S$. If vth is known, idd is no longer free: it moves with vth. This explains **the data through the model** ("what does knowing $x_j$ tell me?"): credit spreads to correlated features **even if the model never uses them**.
Neither is causal. Interventional SHAP of the proxy is large whenever the *model* uses the proxy; observational SHAP of the proxy is large whenever the proxy is *correlated* with a cause.
### 2.5 KernelSHAP = weighted linear regression
Code each coalition as a binary vector $z \in \{0,1\}^M$. Look for the additive surrogate $g(z) = \phi_0 + \sum_j \phi_j z_j$ that fits $v(z)$ in weighted least squares:
$$\min_{\phi}\ \sum_{z} \pi(z)\,\Big[v(z) - \phi_0 - \textstyle\sum_j \phi_j z_j\Big]^2, \qquad \pi(z) = \frac{M - 1}{\binom{M}{|z|}\,|z|\,(M - |z|)}$$
**Where the kernel comes from.** Require the solution to equal the Shapley values for *every* game $v$. The weighted least-squares solution is linear in $v$, $\phi = (Z^\top W Z)^{-1} Z^\top W v$, so each $\phi_j$ is a weighted sum of the $v(z)$. Match it to the Shapley formula: the coefficient of $v(z)$ in $\phi_j$ must be $+w(|z|-1)$ if $j \in z$ and $-w(|z|)$ if not, with $w(s) = s!(M-s-1)!/M!$. By symmetry $\pi$ can only depend on $s = |z|$. Plugging $\pi(s)$ into the normal equations, the off-diagonal and diagonal sums $\sum_{z \ni i, j}\pi$ and $\sum_{z \ni i}\pi$ must make $Z^\top W Z$ invert into exactly those coefficients; solving gives $\pi(s) \propto 1/\big[\binom{M}{s} s (M-s)\big]$ (Lundberg & Lee 2017, Theorem 2). The ends $s = 0$ and $s = M$ get **infinite** weight: they pin $\phi_0 = v(\emptyset)$ and $\sum\phi = v(\text{all}) - v(\emptyset)$ (efficiency). In code: substitute $\phi_M = [v(\text{all}) - v(\emptyset)] - \sum_{j<M}\phi_j$ and solve the remaining $M-1$ unknowns by ordinary weighted least squares. With all $2^M - 2$ middle coalitions the answer is exactly Shapley (Part 3.5 checks it); with a random sample it is an unbiased-ish approximation whose error falls like $1/\sqrt{\text{samples}}$. KernelSHAP is **model-agnostic** (it only calls $f$).
### 2.6 TreeSHAP idea
For a tree the value function can be computed without a background loop. **Path-dependent** version: to evaluate $v(S)$, walk the tree; at a split on a feature in $S$ follow $x$'s branch; at a split on a feature not in $S$ go down **both** branches and weight them by the share of training dies (the "cover") that went each way. That gives $E[f \mid x_S]$ under the tree's own training distribution (a rough conditional expectation). Lundberg's algorithm then computes all $\phi_j$ in $O(T L D^2)$ (trees x leaves x depth squared) instead of $2^M$, by tracking, along each root-to-leaf path, the proportion of coalitions of each size that reach the leaf. Thanks to **additivity** it runs tree by tree and adds up. Xgboost's `pred_contribs=True` is this algorithm. The **interventional** TreeSHAP variant (with a background) runs the same path logic once per background row.
""")]
# ---------------------------------------------------------------- part 3
LESSON += [md(r"""
## Part 3. Build it from scratch (NumPy)
### 3.1 Permutation importance, matched to sklearn bit for bit
sklearn draws one seed from `random_state`, then for every column re-creates a `RandomState(seed)` and shuffles the **same** column cumulatively `n_repeats` times. Copying that recipe reproduces its numbers exactly.
"""),
code(r"""
prob = lambda Z: model.predict_proba(np.asarray(Z, float))[:, 1]
def perm_importance(prob_fn, X_, y_, n_repeats=5, random_state=0, groups=None):
    seed = np.random.RandomState(random_state).randint(np.iinfo(np.int32).max + 1)
    base = roc_auc_score(y_, prob_fn(X_))
    groups = [[j] for j in range(X_.shape[1])] if groups is None else groups
    out = np.zeros((len(groups), n_repeats))
    for g, cols in enumerate(groups):
        rs = np.random.RandomState(seed)
        Xp = X_.copy(); idx = np.arange(len(X_))
        for r in range(n_repeats):
            rs.shuffle(idx)
            Xp[:, cols] = Xp[idx][:, cols]        # same permutation for every column of the group
            out[g, r] = base - roc_auc_score(y_, prob_fn(Xp))
    return out
pi_mine = perm_importance(prob, X[te], y[te], n_repeats=5, random_state=0)
pi_sk = permutation_importance(model, X[te], y[te], scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=1)
print("max |from scratch - sklearn| =", np.abs(pi_mine - pi_sk.importances).max())
print(pd.DataFrame({"AUC drop (mean)": pi_mine.mean(1), "sd": pi_mine.std(1)}, index=FEATS_M43).round(4))
pi_grp = perm_importance(prob, X[te], y[te], n_repeats=5, random_state=0, groups=[[0, 1]])
print("vth alone + idd alone =", round(pi_mine[:2].mean(1).sum(), 4), "| vth and idd permuted together =", round(pi_grp.mean(), 4))
"""),
md(r"""
The grouped drop of the (vth, idd) pair is bigger than the sum of the two single drops: permuting vth alone leaves idd to carry part of its information (the correlated-feature trap of 2.1).
### 3.2 Partial dependence and ICE, matched to sklearn
"""),
code(r"""
Xs = X[te][:600]
pdr = partial_dependence(model, Xs, [0], kind="both", grid_resolution=20, method="brute")
grid = pdr["grid_values"][0]
ice = np.empty((len(Xs), grid.size))
for k, t in enumerate(grid):
    Xc = Xs.copy(); Xc[:, 0] = t
    ice[:, k] = prob(Xc)
pd_mine = ice.mean(0)
print("PD  max diff vs sklearn:", np.abs(pd_mine - pdr["average"][0]).max())
print("ICE max diff vs sklearn:", np.abs(ice - pdr["individual"][0]).max())
# leakage ICE split by the sign of vos (the interaction)
pdl = partial_dependence(model, Xs, [2], kind="individual", grid_resolution=20, method="brute")
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].plot(grid, ice[:60].T, color="grey", lw=0.5, alpha=0.6); axs[0].plot(grid, pd_mine, color="C3", lw=3, label="PD")
axs[0].set_xlabel("vth_ws_mv"); axs[0].set_ylabel("P(FT fail)"); axs[0].legend(); axs[0].set_title("ICE (grey) and PD (red) for vth")
pos = Xs[:, 3] > 0
axs[1].plot(pdl["grid_values"][0], pdl["individual"][0][pos][:40].T, color="C1", lw=0.5)
axs[1].plot(pdl["grid_values"][0], pdl["individual"][0][~pos][:40].T, color="C0", lw=0.5)
axs[1].set_xlabel("log_ileak"); axs[1].set_title("ICE for leakage: orange vos > 0, blue vos <= 0 (interaction)")
plt.tight_layout(); plt.show()
"""),
md(r"""
### 3.3 Exact Shapley values by enumerating all $2^M = 64$ coalitions
Background $B$: 100 random dies of the training lots. For one die $x$ we evaluate $v(S) = \frac{1}{|B|}\sum_b f(x_S, b_{\bar S})$ for all 64 masks, then apply the Shapley formula. `shap.TreeExplainer(model, data=B, feature_perturbation="interventional")` computes the same quantity with the tree algorithm.
"""),
code(r"""
from itertools import product
from math import factorial
rng = np.random.default_rng(0)
B = X[tr][rng.choice(tr.sum(), 100, replace=False)]
M = X.shape[1]
masks = np.array(list(product([False, True], repeat=M)))
def v_interventional(x, B_, masks_):
    Z = np.where(masks_[:, None, :], x[None, None, :], B_[None, :, :]).reshape(-1, len(x))
    return f(Z).reshape(len(masks_), len(B_)).mean(1)
def shapley(v, masks_):
    M_ = masks_.shape[1]; pos_ = {tuple(m): i for i, m in enumerate(masks_)}
    phi = np.zeros(M_)
    for i, m in enumerate(masks_):
        s = m.sum()
        for j in np.where(~m)[0]:
            m2 = m.copy(); m2[j] = True
            phi[j] += factorial(s) * factorial(M_ - s - 1) / factorial(M_) * (v[pos_[tuple(m2)]] - v[i])
    return phi
i_die = int(np.where((y == 1) & (lots == "L07"))[0][0])
x0 = X[i_die]
v0 = v_interventional(x0, B, masks)
phi0 = shapley(v0, masks)
tex = shap.TreeExplainer(model, data=B, feature_perturbation="interventional", model_output="raw")
phi_lib = tex.shap_values(x0[None, :])[0]
print("die", i_die, "lot", lots[i_die], "| phi from scratch:", phi0.round(4))
print("max |scratch - shap.TreeExplainer| =", np.abs(phi0 - phi_lib).max())
print("efficiency: sum phi =", round(phi0.sum(), 6), " f(x) - mean f(B) =", round(float(f(x0[None])[0] - f(B).mean()), 6),
      " | E[f] scratch", round(v0[0], 6), "vs shap expected_value", round(float(tex.expected_value), 6))
"""),
md(r"""
### 3.4 The four axioms, checked numerically
A hand-made function on 4 inputs: $g(x) = 1.5(x_0 + x_1) + (x_0 + x_1)x_3 + 0\cdot x_2$. Features 0 and 1 enter symmetrically and feature 2 is a dummy. Additivity is checked on the real model: the first 75 trees plus the last 75 trees.
"""),
code(r"""
g = lambda Z: 1.5 * (Z[:, 0] + Z[:, 1]) + (Z[:, 0] + Z[:, 1]) * Z[:, 3] + 0.0 * Z[:, 2]
rng4 = np.random.default_rng(1)
b0_ = rng4.normal(size=(50, 1)); Bg = np.hstack([b0_, b0_, rng4.normal(size=(50, 2))])   # symmetric background
xg = np.array([1.0, 1.0, 2.0, 0.5]); m4 = np.array(list(product([False, True], repeat=4)))
phig = shapley(np.array([g(np.where(m, xg, Bg)).mean() for m in m4]), m4)
print("phi(g) =", phig.round(6))
print("efficiency:", np.isclose(phig.sum(), g(xg[None])[0] - g(Bg).mean()), "| symmetry:", np.isclose(phig[0], phig[1]),
      "| dummy:", np.isclose(phig[2], 0.0))
def margin_range(Z, a, b):
    return model.predict(np.asarray(Z, float), output_margin=True, iteration_range=(a, b))
vA = np.array([margin_range(np.where(m, x0, B), 0, 75).mean() for m in masks])
vB = np.array([(f(np.where(m, x0, B)) - margin_range(np.where(m, x0, B), 0, 75)).mean() for m in masks])
print("additivity: max |phi(first 75 trees) + phi(last 75 trees) - phi(all)| =",
      np.abs(shapley(vA, masks) + shapley(vB, masks) - phi0).max())
"""),
md(r"""
### 3.5 KernelSHAP from scratch
Kernel weights by coalition size, then (a) the full set of the $2^M - 2 = 62$ middle coalitions gives exact Shapley values; (b) a random sample of coalitions (sizes drawn with probability $\propto \pi(s)\binom{M}{s}$, then unit weights) gives an approximation whose error shrinks with the sample size. Compared with `shap.KernelExplainer(f, B)` with `nsamples` large enough to enumerate.
"""),
code(r"""
def kweight(s, M_):
    return np.inf if s in (0, M_) else (M_ - 1) / (factorial(M_) / (factorial(s) * factorial(M_ - s)) * s * (M_ - s))
print("pi(s) for M = 6:", [round(kweight(s, 6), 4) for s in range(1, 6)])
def kernel_shap(v_sub, Zsub, v_empty, v_full, w):
    Zf = Zsub.astype(float); tot = v_full - v_empty
    A = Zf[:, :-1] - Zf[:, [-1]]; r = (v_sub - v_empty) - Zf[:, -1] * tot
    sw = np.sqrt(w)[:, None]                     # lstsq: also works when a small sample does not span all features
    beta = np.linalg.lstsq(A * sw, r * sw[:, 0], rcond=None)[0]
    return np.append(beta, tot - beta.sum())
mid = masks[1:-1]
phi_k = kernel_shap(v0[1:-1], mid, v0[0], v0[-1], np.array([kweight(m.sum(), M) for m in mid]))
print("KernelSHAP (all 62 coalitions) vs exact: max diff =", np.abs(phi_k - phi0).max())
kex = shap.KernelExplainer(f, B)
phi_ks = kex.shap_values(x0[None, :], nsamples=2 ** M, l1_reg=False, silent=True)[0]
print("shap.KernelExplainer vs exact: max diff =", np.abs(phi_ks - phi0).max())
sizes = np.arange(1, M); psz = np.array([kweight(s, M) * factorial(M) / (factorial(s) * factorial(M - s)) for s in sizes]); psz /= psz.sum()
rng5 = np.random.default_rng(5); errs = []
for n_s in [10, 30, 100, 300, 1000]:
    e_ = []
    for rep in range(20):
        ss = rng5.choice(sizes, n_s, p=psz)
        Zs = np.zeros((n_s, M), bool)
        for r_, s in enumerate(ss):
            Zs[r_, rng5.choice(M, s, replace=False)] = True
        vs = v_interventional(x0, B, Zs)
        e_.append(np.abs(kernel_shap(vs, Zs, v0[0], v0[-1], np.ones(n_s)) - phi0).max())
    errs.append(np.mean(e_))
print("sampled KernelSHAP, mean max error over 20 repeats:", dict(zip([10, 30, 100, 300, 1000], np.round(errs, 4))))
"""),
md(r"""
### 3.6 Path-dependent TreeSHAP by enumeration, matched to xgboost `pred_contribs`
We read every tree from `trees_to_dataframe()`, implement the "follow $x$ if known, otherwise split by cover" value function of 2.6, enumerate the 64 coalitions and apply the Shapley formula. Xgboost's `pred_contribs=True` (Lundberg's polynomial-time algorithm) must give the same numbers.
"""),
code(r"""
tdf = model.get_booster().trees_to_dataframe()
TREES = []
for _, gdf in tdf.groupby("Tree"):
    nodes = {}
    for r in gdf.itertuples():
        leaf = r.Feature == "Leaf"
        nodes[r.ID] = (leaf, r.Gain if leaf else int(r.Feature[1:]), r.Split, r.Yes, r.No, r.Cover)
    TREES.append((nodes, f"{gdf.Tree.iloc[0]}-0"))
def tree_value(nodes, nid, x, mask):
    leaf, a, split, yes, no, cover = nodes[nid]
    if leaf:
        return a
    if mask[a]:
        return tree_value(nodes, yes if x[a] < split else no, x, mask)
    cy, cn = nodes[yes][5], nodes[no][5]
    return (cy * tree_value(nodes, yes, x, mask) + cn * tree_value(nodes, no, x, mask)) / (cy + cn)
x32 = x0.astype(np.float32)
v_tree = np.array([sum(tree_value(nd, root, x32, m) for nd, root in TREES) for m in masks])
base = float(f(x0[None])[0]) - v_tree[-1]            # the constant base_score margin
phi_path = shapley(v_tree, masks)
contrib = model.get_booster().predict(xgb.DMatrix(x0[None, :]), pred_contribs=True)[0]
phi_tp = shap.TreeExplainer(model).shap_values(x0[None, :])[0]
print("path-dependent from scratch:", phi_path.round(4))
print("max |scratch - xgboost pred_contribs| =", np.abs(phi_path - contrib[:-1]).max(),
      "| bias column", round(float(contrib[-1]), 5), "vs base + v(empty)", round(base + v_tree[0], 5))
print("max |xgboost pred_contribs - shap.TreeExplainer (tree_path_dependent)| =", np.abs(contrib[:-1] - phi_tp).max())
"""),
md(r"""
### 3.7 Observational (conditional) SHAP from scratch
Fit a multivariate normal to the training dies' features. For each mask, draw the unknown features from their **conditional** normal given the known ones: mean $\mu_T + \Sigma_{TS}\Sigma_{SS}^{-1}(x_S - \mu_S)$, covariance $\Sigma_{TT} - \Sigma_{TS}\Sigma_{SS}^{-1}\Sigma_{ST}$, and average $f$ (Monte Carlo, 300 draws). The shap package has no exact conditional explainer for a tree model, so we check it against the helper `values_conditional_gauss` and compare interventional vs observational on 40 fail dies.
"""),
code(r"""
mu = X[tr].mean(0); Sig = np.cov(X[tr], rowvar=False)
def v_conditional(x, mu_, Sig_, masks_, n_mc=300, seed=0):
    E = np.random.default_rng(seed).standard_normal((n_mc, len(x))); out = []
    for m in masks_:
        S, T = np.where(m)[0], np.where(~m)[0]; Z = np.tile(x, (n_mc, 1))
        if T.size:
            if S.size:
                K = Sig_[np.ix_(T, S)] @ np.linalg.inv(Sig_[np.ix_(S, S)])
                mc, Cc = mu_[T] + K @ (x[S] - mu_[S]), Sig_[np.ix_(T, T)] - K @ Sig_[np.ix_(S, T)]
            else:
                mc, Cc = mu_[T], Sig_[np.ix_(T, T)]
            Z[:, T] = mc + E[:, :T.size] @ np.linalg.cholesky(Cc + 1e-10 * np.eye(T.size)).T
        out.append(f(Z).mean())
    return np.array(out)
vc0 = v_conditional(x0, mu, Sig, masks)
print("scratch vs helper (same seed): max diff =", np.abs(vc0 - values_conditional_gauss(f, x0, mu, Sig, masks, 300, 0)).max())
fails = np.where((y == 1) & te)[0][:40]
PHI_I = np.array([shapley(v_interventional(X[i], B, masks), masks) for i in fails])
PHI_O = np.array([shapley(v_conditional(X[i], mu, Sig, masks), masks) for i in fails])
cmp_io = pd.DataFrame({"interventional mean|phi|": np.abs(PHI_I).mean(0), "observational mean|phi|": np.abs(PHI_O).mean(0)}, index=FEATS_M43)
print(cmp_io.round(3))
print("share of the (vth + idd) credit given to the proxy idd: interventional",
      round(np.abs(PHI_I[:, 1]).sum() / np.abs(PHI_I[:, :2]).sum(), 3), "| observational",
      round(np.abs(PHI_O[:, 1]).sum() / np.abs(PHI_O[:, :2]).sum(), 3))
"""),
md(r"""
Interventional SHAP gives the proxy idd only the little credit the model actually uses it for; observational SHAP hands idd a much bigger share **although idd causes nothing**, because knowing idd tells you something about vth. Choose the value function for the question you ask: "what does the model use?" (interventional) or "what does this measurement reveal?" (observational). Neither answers "what should I change?".
""")]
# ---------------------------------------------------------------- part 4
LESSON += [md(r"""
## Part 4. Statistics behind it
- **What a SHAP value is:** a signed share, in log-odds, of "this die's score minus the average score", under a chosen value function and background. It is a property of the **model + background**, not of the device physics.
- **Global importance** = mean $|\phi_j|$ over dies. It agrees in rank with permutation importance when features are not strongly correlated; it does not need re-scoring and it is computed on any set of dies (no labels needed).
- **Dependence plot:** $\phi_j$ against $x_j$ shows the shape of the effect *as the model learned it* (here: about linear in vth, a step in rdson, leakage only when vos > 0). Spread at a given $x_j$ = interactions.
- **Interaction values** split $\phi_j$ into a main effect and pairwise terms $\phi_{jk}$ (Shapley interaction index); `TreeExplainer.shap_interaction_values`.
- **Correlated features split credit:** for two near-duplicates the model may use either, so the split between them is arbitrary (it changes with the seed); only their **sum** is stable (Practical Statistics › Ch. 4 › Correlated Predictors › p.188).
- **Stability:** SHAP values are estimates from one fitted model. Refit with another seed (or bootstrap lots) and compare the ranks.
"""),
code(r"""
SH = shap.TreeExplainer(model).shap_values(X)
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
axs[0].scatter(X[te, 0], SH[te, 0], s=3, alpha=0.4); axs[0].set_xlabel("vth_ws_mv"); axs[0].set_ylabel("SHAP (log-odds)")
axs[0].set_title("vth: about linear (truth slope 1.3 / 12 per mV)")
pos_te = X[te, 3] > 0
axs[1].scatter(X[te, 2][pos_te], SH[te, 2][pos_te], s=3, color="C1", label="vos > 0")
axs[1].scatter(X[te, 2][~pos_te], SH[te, 2][~pos_te], s=3, color="C0", label="vos <= 0")
axs[1].set_xlabel("log_ileak"); axs[1].legend(); axs[1].set_title("leakage: effect only when vos > 0")
axs[2].scatter(X[te, 4], SH[te, 4], s=3, alpha=0.4); axs[2].set_xlabel("rdson_ws_mohm"); axs[2].set_title("rdson: a step above +1.5 sd (124.5)")
plt.tight_layout(); plt.show()
slope = np.polyfit(X[te, 0], SH[te, 0], 1)[0]
print("fitted SHAP slope for vth:", round(slope, 4), "log-odds per mV (truth 1.3/12 =", round(1.3 / 12, 4), "): shrunk by the regularisation and the few fails")
inter = shap.TreeExplainer(model).shap_interaction_values(X[te][:400])
print("mean |interaction| leakage x vos =", round(np.abs(inter[:, 2, 3]).mean() * 2, 4),
      " vs vth x noise =", round(np.abs(inter[:, 0, 5]).mean() * 2, 4))
ranks = []
for sd in [0, 1, 2]:
    m_ = xgb.XGBClassifier(device="cpu", **{**PARAMS, "random_state": sd}).fit(X[tr], y[tr])
    ranks.append(np.abs(shap.TreeExplainer(m_).shap_values(X[te])).mean(0))
print(pd.DataFrame(ranks, columns=FEATS_M43, index=["seed 0", "seed 1", "seed 2"]).round(3))
""")]
# ---------------------------------------------------------------- part 5
LESSON += [md(r"""
## Part 5. Data
- **Background set** (the reference "average die"): 50-200 dies from known-good, representative lots (the training lots), never the lot being investigated. $\phi_0 = E_B[f]$ changes with it, and so do all $\phi_j$: a SHAP value always answers "compared with *which* dies?".
- **Link space:** explain the log-odds (`model_output="raw"`); there the tree contributions add. In probability space the same die gets different, non-additive-looking numbers because of the sigmoid; use `model_output="probability"` with a background if the audience needs probabilities.
- **Transforms:** trees do not need scaling, but log-transform leakage-type tests (a cleaner dependence plot and a Gaussian conditional for observational SHAP).
- **Grouped data:** fit and explain with lot-grouped splits (m41). Explaining a model trained on random splits explains its leakage too (Part 7.3).
- **Missing values:** xgboost routes NaN to a default branch; TreeSHAP handles it, but a missing test then gets credit as "missing" (often a tester-flow artefact).
"""),
code(r"""
B_L07 = X[lots == "L07"][:100]
phi_ref07 = shap.TreeExplainer(model, data=B_L07, feature_perturbation="interventional").shap_values(x0[None])[0]
print("phi vs training-lot background:", phi0.round(3), " phi0 =", round(v0[0], 3))
print("phi vs L07 background:         ", phi_ref07.round(3), " phi0 =", round(float(f(B_L07).mean()), 3))
tprob = shap.TreeExplainer(model, data=B, feature_perturbation="interventional", model_output="probability")
php = tprob.shap_values(x0[None])[0]
print("probability space: sum phi =", round(php.sum(), 5), " = p(x) - mean p(B) =", round(float(prob(x0[None])[0] - prob(B).mean()), 5))
""")]
# ---------------------------------------------------------------- part 6
LESSON += [md(r"""
## Part 6. Library version (every parameter)
**`shap.TreeExplainer(model, data=None, model_output="raw", feature_perturbation=...)`**
- `data`: background dies. `None` = path-dependent TreeSHAP using the trees' cover (fast, no background; a rough conditional). Recommended for root cause: 100 training-lot dies with `feature_perturbation="interventional"`, because it explains the model against a stated reference.
- `feature_perturbation`: `"interventional"` (needs `data`, exact marginal value function, Part 3.3) or `"tree_path_dependent"` (cover based, Part 3.6).
- `model_output`: `"raw"` (log-odds for a classifier; additive, recommended), `"probability"` (needs `data`), `"log_loss"` (explains the loss of each die; needs labels).
- `.shap_values(X, check_additivity=True)`: keep the additivity check on; it raises if $\sum\phi \ne f(x) - E[f]$. `.shap_interaction_values(X)`: $M \times M$ per die (only path-dependent).
**`shap.KernelExplainer(f, data, link="identity")`**: model-agnostic. `f` = any function of a NumPy array (use the margin for additivity), `data` = background (50-100 dies or `shap.kmeans(X, 20)`: cost grows linearly with it), `link="logit"` if `f` returns probabilities and you want log-odds attributions. `.shap_values(X, nsamples="auto", l1_reg="auto")`: `nsamples` = coalitions per die (auto = 2M + 2048; at $\ge 2^M$ it enumerates and is exact); `l1_reg` = feature pre-selection for large M (`False` for exact answers on few features).
**xgboost `Booster.predict(DMatrix, pred_contribs=True)`**: path-dependent TreeSHAP in C++/CUDA, last column = bias ($\phi_0$). `pred_interactions=True` gives interaction values; `approx_contribs=True` = the old Saabas approximation (not Shapley: avoid).
**sklearn `permutation_importance(est, X, y, scoring, n_repeats=5, random_state, n_jobs, max_samples)`**: use held-out lots, a ranking score (`"roc_auc"` or `"average_precision"` for rare fails), `n_repeats` 5-10 to see the spread. **`partial_dependence(est, X, features, kind="average"|"individual"|"both", grid_resolution=100, percentiles=(0.05, 0.95), method="brute")`**: `percentiles` trims the grid to where data exist; `method="brute"` is exact for any model.
"""),
code(r"""
contrib_all = model.get_booster().predict(xgb.DMatrix(X[te]), pred_contribs=True)
print("additivity over all test dies: max |sum contribs - margin| =", np.abs(contrib_all.sum(1) - f(X[te])).max())
gain = model.get_booster().get_score(importance_type="total_gain")
gain_v = np.array([gain.get(f"f{j}", 0.0) for j in range(M)]); gain_v /= gain_v.sum()
print(pd.DataFrame({"perm AUC drop": pi_mine.mean(1), "mean|SHAP|": np.abs(contrib_all[:, :-1]).mean(0),
                    "xgb total gain share": gain_v}, index=FEATS_M43).round(4))
""")]
# ---------------------------------------------------------------- part 7
LESSON += [md(r"""
## Part 7. Failure modes (each with a check)
| Failure | Symptom | Check |
|---|---|---|
| Correlated proxy taken as the cause | SHAP ranks a parameter top, but changing it does not change FT | 7.1: compare with a test where the proxy is moved alone (split lot, or truth in simulation); look at the correlation matrix |
| Twin probes split credit | two near-identical tests each look half as important | 7.2: group them (sum the SHAP values), or keep one |
| Lot-identifying feature | a tester setting gets credit | 7.3: explain a model trained on lot-grouped folds; check if the feature is constant within a lot |
| Background choice | $\phi_0$ and every $\phi_j$ change | Part 5: state the background in every report |
| Probability vs log-odds | rare-fail dies get tiny probability SHAP values | Part 5: explain in log-odds |
### 7.1 SHAP misleads: the WS program does not measure vth
Suppose vth was removed from the WS program to save test time. The model then learns from idd, its proxy. SHAP (any flavour) puts idd at the top. Simulate the action "lower idd" (e.g. trim the bias current): in the model the fail rate moves; in reality (the truth function, which ignores idd) it does not.
"""),
code(r"""
fp = [c for c in FEATS_M43 if c != "vth_ws_mv"]
Xp = features_m43(df, fp)
model_p = xgb.XGBClassifier(device="cpu", **PARAMS).fit(Xp[tr], y[tr])
shp = shap.TreeExplainer(model_p).shap_values(Xp[te])
print("proxy-only model mean|SHAP|:", dict(zip(fp, np.abs(shp).mean(0).round(3))))
Xd = Xp[te].copy(); Xd[:, 0] -= 40.0        # do(idd - 1 sd)
model_change = model_p.predict_proba(Xd)[:, 1].mean() - model_p.predict_proba(Xp[te])[:, 1].mean()
b0 = df.attrs["b0"]; dte = df[te]
sig = lambda z: 1 / (1 + np.exp(-z))
true_change_idd = 0.0                           # idd does not enter true_logit_m43
true_change_vth = (sig(true_logit_m43(dte.vth_ws_mv - 12, dte.log_ileak, dte.vos_ws_uv, dte.rdson_ws_mohm, b0)).mean()
                   - sig(true_logit_m43(dte.vth_ws_mv, dte.log_ileak, dte.vos_ws_uv, dte.rdson_ws_mohm, b0)).mean())
print(f"lower idd by 1 sd: model says fail rate {model_change:+.4f}, truth {true_change_idd:+.4f}")
print(f"lower vth by 1 sd (the real cause): truth {true_change_vth:+.4f}")
"""),
md(r"""
SHAP explained the model correctly: the model *does* use idd. The error is the jump from "the model uses idd" to "idd causes fails". Only an experiment (a split lot that moves idd without vth), physics, or a measured confounder settles it. With vth back in the model, interventional SHAP moves the credit to vth (Part 3.7); observational SHAP still shares it with idd.
### 7.2 Twin probes and 7.3 the lot-identifying feature (m16 / m17 data)
`ws_ft_ensemble` (the m16/m17 dataset) has `vref_dup_mv` (a second vref probe, r about 0.97) and `chuck_temp_c` (constant within a lot, so it identifies the lot and its unexplained lot effect).
"""),
code(r"""
de = ws_ft_ensemble(n=3000, fail_rate=0.08, seed=0)
fe = [c for c in de.columns if c not in ("lot", "ft_gain_ppm", "ft_fail")]
Xe, ye = de[fe].to_numpy(float), de["ft_fail"].to_numpy()
tre = de["lot"].isin(list("ABCD")).to_numpy()
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(Xe[tre], ye[tre])
xe = xgb.XGBClassifier(device="cpu", n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0).fit(Xe[tre], ye[tre])
pie = permutation_importance(rf, Xe[~tre], ye[~tre], scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=1)
she = shap.TreeExplainer(xe).shap_values(Xe[~tre])
ge = xe.get_booster().get_score(importance_type="total_gain"); ge = np.array([ge.get(f"f{j}", 0) for j in range(len(fe))])
cmp16 = pd.DataFrame({"m16 RF MDI": rf.feature_importances_, "m16 RF perm AUC drop": pie.importances_mean,
                      "m17 xgb gain share": ge / ge.sum(), "xgb mean|SHAP|": np.abs(she).mean(0)}, index=fe)
print(cmp16.round(4))
print("vref + vref_dup SHAP (grouped):", round(np.abs(she[:, 0] + she[:, 1]).mean(), 4), "| separately:",
      np.abs(she[:, :2]).mean(0).round(4))
rand = np.random.default_rng(0).uniform(size=len(de)) < 0.67
xe_r = xgb.XGBClassifier(device="cpu", n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0).fit(Xe[rand], ye[rand])
sh_r = np.abs(shap.TreeExplainer(xe_r).shap_values(Xe[~rand])).mean(0)
print("chuck_temp_c (lot-grouped split): mean|SHAP|", round(np.abs(she[:, fe.index('chuck_temp_c')]).mean(), 4),
      "vs held-out permutation drop", round(pie.importances_mean[fe.index('chuck_temp_c')], 4))
print("chuck_temp_c mean|SHAP| with a random split:", round(sh_r[fe.index("chuck_temp_c")], 4),
      "| share of total:", round(sh_r[fe.index("chuck_temp_c")] / sh_r.sum(), 3))
""")]
# ---------------------------------------------------------------- part 8
LESSON += [md(r"""
## Part 8. Apply to test data: explain a WS -> FT screen per die and per lot
1. **Screen.** Choose the reject threshold on the validation lots (L07-L08) by minimising cost $= 20\times\text{escapes} + \text{overkill}$ (an FT escape costs about 20 good dies scrapped, as in m17 / m19 / m40); report capture, overkill and escapes on the test lots L09-L10.
2. **Per die.** For every rejected test die, the top positive SHAP parameter is its "reason code" (what the FA engineer looks at first).
3. **Per lot.** Average the SHAP values over a lot's dies. By efficiency, the sum of these averages = the lot's mean log-odds minus the background mean: it decomposes **why this lot is riskier** into parameters.
"""),
code(r"""
pv = p[va]; ths = np.unique(np.quantile(pv, np.linspace(0.5, 0.999, 400)))
costs = np.array([20 * ((pv < t) & (y[va] == 1)).sum() + ((pv >= t) & (y[va] == 0)).sum() for t in ths])
thr = float(ths[costs.argmin()])
rej = p[te] >= thr; yt = y[te]
capture = (rej & (yt == 1)).sum() / yt.sum(); overkill = int((rej & (yt == 0)).sum()); escapes = int((~rej & (yt == 1)).sum())
print(f"threshold {thr:.4f} | test lots: rejected {rej.sum()}, capture {capture:.1%}, overkill {overkill}, escapes {escapes},"
      f" cost {20 * escapes + overkill} (no screen: {20 * yt.sum()})")
SH_te = SH[te]
reason = np.array(FEATS_M43)[SH_te[rej].argmax(1)]
print("reason codes of the rejected dies:", pd.Series(reason).value_counts().to_dict())
k_top = int(np.argmax(p[te])); print("highest-risk test die:", dict(zip(FEATS_M43, SH_te[k_top].round(3))))
lot_tab = pd.DataFrame(SH, columns=FEATS_M43).groupby(lots).mean()
lot_tab["sum = mean margin - E[f]"] = lot_tab.sum(1)
lot_tab["fail rate"] = df.groupby("lot")["ft_fail"].mean()
print(lot_tab.round(3))
print("L07 top driver:", lot_tab.loc["L07", FEATS_M43].idxmax())
fig, ax = new_figure("Per-lot mean SHAP (log-odds): which WS parameters push each lot's risk", "lot", "mean SHAP")
bottom_p = np.zeros(len(lot_tab)); bottom_n = np.zeros(len(lot_tab))
for j, c in enumerate(FEATS_M43):
    vals = lot_tab[c].to_numpy()
    ax.bar(lot_tab.index, np.clip(vals, 0, None), bottom=bottom_p, color=f"C{j}", label=c)
    ax.bar(lot_tab.index, np.clip(vals, None, 0), bottom=bottom_n, color=f"C{j}")
    bottom_p += np.clip(vals, 0, None); bottom_n += np.clip(vals, None, 0)
ax.axhline(0, color="k", lw=0.8); ax.legend(fontsize=8, ncol=3)
plt.show()
"""),
md(r"""
**Reading the result.** The excursion lot L07 is pushed up almost entirely by vth: the per-lot SHAP bar points the FA team at the threshold-voltage implant, not at leakage. On the m16/m17 data the four importance measures broadly agree on the informative tests, but MDI over-credits noise and the twin vref probes split their credit (the pair's grouped SHAP is the stable number). The lot-identifying chuck temperature gets a mean |SHAP| comparable to a real parameter while its permutation drop on **new** lots is about 0: SHAP faithfully explains what the model learned on the training lots (recognising lots and their unexplained lot effect), not what generalises. Always pair SHAP with a held-out-lot check.
**Try it on your own data.** (1) Fit the WS -> FT model with lot-grouped folds (m41); (2) background = 100 dies of good training lots; (3) `TreeExplainer(model, data=B, feature_perturbation="interventional").shap_values(X)` in log-odds with the additivity check on; (4) reason code per rejected die, per-lot mean SHAP table; (5) before acting, look up every top parameter in the WS correlation matrix: if it has a highly correlated partner, treat the pair as one suspect and confirm with a split lot.
**Key takeaways**
- Shapley values are the unique fair split (efficiency, symmetry, dummy, additivity) of $f(x) - E[f]$; exact enumeration costs $2^M$, KernelSHAP is weighted least squares with $\pi(s) = (M-1)/[\binom{M}{s}s(M-s)]$, TreeSHAP is polynomial for trees.
- Interventional SHAP explains the model; observational SHAP explains what a measurement reveals; neither is causal.
- Correlated WS parameters split credit; group them. A proxy can carry all the credit of a cause it is correlated with.
- Explain in log-odds against a stated background; per-lot mean SHAP decomposes a lot's excess risk.
""")]
# ---------------------------------------------------------------- assignment
SETUP_ASSIGN = r"""
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.metrics import roc_auc_score
from dslearn.data_m43 import (ws_ft_shap, FEATS_M43, features_m43, true_logit_m43, all_masks, shapley_weight,
                              values_interventional, shapley_from_values, kernel_weight, kernel_shap_from_values)
from dslearn.grader import check, check_array, check_function, set_module, summary
set_module("m43_explainability_shap")
warnings.filterwarnings("ignore", category=UserWarning)
df = ws_ft_shap(dies_per_wafer=500, seed=0)
X = features_m43(df); y = df["ft_fail"].to_numpy(); lots = df["lot"].to_numpy()
tr = (df["lot_seq"] <= 6).to_numpy(); va = df["lot_seq"].between(7, 8).to_numpy(); te = (df["lot_seq"] >= 9).to_numpy()
PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, min_child_weight=20,
              reg_lambda=5.0, random_state=0, n_jobs=4)
model = xgb.XGBClassifier(device="cpu", **PARAMS).fit(X[tr], y[tr])
f = lambda Z: model.predict(np.asarray(Z, float), output_margin=True)
prob = lambda Z: model.predict_proba(np.asarray(Z, float))[:, 1]
rng = np.random.default_rng(0)
B = X[tr][rng.choice(tr.sum(), 100, replace=False)]
masks = all_masks(6)
i_die = int(np.where((y == 1) & (lots == "L07"))[0][0]); x0 = X[i_die]
print(df.shape, "fail rate", round(y.mean(), 4), "| die to explain:", i_die)
"""
TASKS = [
    (r"""**Task 1 (permutation importance from scratch).** Write `perm_drop(j, n_repeats=3, random_state=0)` returning the **mean** AUC drop on the test lots when column `j` is shuffled, reproducing sklearn's recipe: `seed = np.random.RandomState(random_state).randint(np.iinfo(np.int32).max + 1)`, then `rs = np.random.RandomState(seed)` and, `n_repeats` times, `rs.shuffle(idx)` followed by `Xp[:, j] = Xp[idx, j]` (cumulative on a copy). Use `prob` and `roc_auc_score`.""",
     "def perm_drop(j, n_repeats=3, random_state=0):\n    # YOUR CODE HERE\n    return None",
     "def perm_drop(j, n_repeats=3, random_state=0):\n    seed = np.random.RandomState(random_state).randint(np.iinfo(np.int32).max + 1)\n    Xt, yt = X[te], y[te]\n    base = roc_auc_score(yt, prob(Xt))\n    rs = np.random.RandomState(seed); Xp = Xt.copy(); idx = np.arange(len(Xt)); d = []\n    for _ in range(n_repeats):\n        rs.shuffle(idx)\n        Xp[:, j] = Xp[idx, j]\n        d.append(base - roc_auc_score(yt, prob(Xp)))\n    return float(np.mean(d))",
     r"""_pi = permutation_importance(model, X[te], y[te], scoring="roc_auc", n_repeats=3, random_state=0, n_jobs=1)
check_function("T1 perm_drop", perm_drop, [((0,), float(_pi.importances_mean[0])), ((2,), float(_pi.importances_mean[2])), ((5,), float(_pi.importances_mean[5]))], tol=1e-12)"""),
    (r"""**Task 2 (partial dependence from scratch).** On the first 500 test dies `Xs = X[te][:500]`, compute `pd_vth` = the PD of `vth_ws_mv` (column 0) in **probability** at the grid `grid = np.linspace(420, 480, 7)`: for each grid value set column 0 to it for all dies and average `prob`.""",
     "Xs = X[te][:500]\ngrid = np.linspace(420, 480, 7)\npd_vth = None  # YOUR CODE HERE",
     "Xs = X[te][:500]\ngrid = np.linspace(420, 480, 7)\npd_vth = np.array([prob(np.where(np.arange(6) == 0, t, Xs)).mean() for t in grid])",
     r"""_pd = partial_dependence(model, X[te][:500], [0], custom_values={0: np.linspace(420, 480, 7)}, kind="average", method="brute")
check_array("T2 pd_vth", pd_vth, _pd["average"][0], tol=1e-7)
check("T2 PD rises with vth (trees plateau, so compare the ends)", bool(pd_vth[-1] > 2 * pd_vth[0]), True)"""),
    (r"""**Task 3 (Shapley weight).** Write `w_shap(s, M)` = $|S|!\,(M-|S|-1)!/M!$ (use `math.factorial`).""",
     "from math import factorial\ndef w_shap(s, M):\n    # YOUR CODE HERE\n    return None",
     "from math import factorial\ndef w_shap(s, M):\n    return factorial(s) * factorial(M - s - 1) / factorial(M)",
     r"""check_function("T3 w_shap", w_shap, [((0, 6), 1 / 6), ((2, 6), 2 * 6 / 720), ((5, 6), 1 / 6), ((1, 3), 1 / 6)], tol=1e-12)
check("T3 weights of one player sum to 1 over all coalitions", float(sum(w_shap(s, 6) * __import__('math').comb(5, s) for s in range(6))), 1.0, tol=1e-12)"""),
    (r"""**Task 4 (interventional value function).** Store `v` = an array of length 64 with $v(S) = \frac{1}{|B|}\sum_b f(x_{0,S}, b_{\bar S})$ for every row `masks[k]` (use `np.where(masks[k], x0, B)`).""",
     "v = None  # YOUR CODE HERE",
     "v = np.array([f(np.where(m, x0, B)).mean() for m in masks])",
     r"""check_array("T4 v", v, values_interventional(f, x0, B, masks), tol=1e-5)
check("T4 v(empty) = mean f(B)", float(v[0]), float(f(B).mean()), tol=1e-5)
check("T4 v(all) = f(x0)", float(v[-1]), float(f(x0[None])[0]), tol=1e-5)"""),
    (r"""**Task 5 (exact Shapley values).** From `v` compute `phi` (length 6) with the Shapley formula (loop over masks; the index of a mask in `masks` can be found with a dict of tuples). Do not call `shapley_from_values`.""",
     "phi = None  # YOUR CODE HERE",
     "_pos = {tuple(m): i for i, m in enumerate(masks)}\nphi = np.zeros(6)\nfor i, m in enumerate(masks):\n    for j in np.where(~m)[0]:\n        m2 = m.copy(); m2[j] = True\n        phi[j] += w_shap(int(m.sum()), 6) * (v[_pos[tuple(m2)]] - v[i])",
     r"""_ref = shap.TreeExplainer(model, data=B, feature_perturbation="interventional").shap_values(x0[None])[0]
check_array("T5 phi vs shap.TreeExplainer", phi, _ref, tol=1e-4)
check("T5 efficiency", float(phi.sum()), float(f(x0[None])[0] - f(B).mean()), tol=1e-4)"""),
    (r"""**Task 6 (Shapley kernel).** Write `pi_k(s, M)` = $(M-1)/[\binom{M}{s}\,s\,(M-s)]$ for $0 < s < M$ (use `math.comb`).""",
     "from math import comb\ndef pi_k(s, M):\n    # YOUR CODE HERE\n    return None",
     "from math import comb\ndef pi_k(s, M):\n    return (M - 1) / (comb(M, s) * s * (M - s))",
     r"""check_function("T6 pi_k", pi_k, [((1, 6), kernel_weight(1, 6)), ((3, 6), kernel_weight(3, 6)), ((2, 4), kernel_weight(2, 4))], tol=1e-12)
check("T6 kernel is U-shaped (s=1 > s=3)", bool(pi_k(1, 6) > pi_k(3, 6)), True)"""),
    (r"""**Task 7 (KernelSHAP = weighted least squares).** With all 62 middle coalitions `Z = masks[1:-1]`, weights `pi_k`, store `phi_kernel` from `kernel_shap_from_values(v[1:-1], Z, v[0], v[-1], weights)`. It must equal `phi`.""",
     "phi_kernel = None  # YOUR CODE HERE",
     "Z = masks[1:-1]\nphi_kernel = kernel_shap_from_values(v[1:-1], Z, v[0], v[-1], np.array([pi_k(int(m.sum()), 6) for m in Z]))",
     r"""check_array("T7 phi_kernel = exact", phi_kernel, shapley_from_values(values_interventional(f, x0, B, masks), masks), tol=1e-5)"""),
    (r"""**Task 8 (per-lot explanation).** With `SH = shap.TreeExplainer(model).shap_values(X)` store `lot_mean` = the mean SHAP row of lot L07 (length 6) and `l07_driver` = the feature name with the largest mean SHAP in L07.""",
     "SH = shap.TreeExplainer(model).shap_values(X)\nlot_mean = None  # YOUR CODE HERE\nl07_driver = None",
     "SH = shap.TreeExplainer(model).shap_values(X)\nlot_mean = SH[lots == 'L07'].mean(0)\nl07_driver = FEATS_M43[int(np.argmax(lot_mean))]",
     r"""_c = model.get_booster().predict(xgb.DMatrix(X[lots == "L07"]), pred_contribs=True)[:, :-1].mean(0)
check_array("T8 lot_mean", lot_mean, _c, tol=1e-4)
check("T8 l07_driver", l07_driver, "vth_ws_mv")"""),
    (r"""**Task 9 (the proxy trap).** Fit `model_p` (same `PARAMS`, `device="cpu"`) on the training lots **without** `vth_ws_mv` (features `fp`). Store `top_proxy` = the feature with the largest mean |SHAP| on the test lots, `model_change` = mean predicted fail probability on the test lots after `idd_ws_ua -= 40` minus before, and `true_change` = the same change in the **true** probability (use `true_logit_m43`, which does not take idd).""",
     "fp = [c for c in FEATS_M43 if c != 'vth_ws_mv']\nXp = features_m43(df, fp)\nmodel_p = None  # YOUR CODE HERE\ntop_proxy = None\nmodel_change = None\ntrue_change = None",
     "fp = [c for c in FEATS_M43 if c != 'vth_ws_mv']\nXp = features_m43(df, fp)\nmodel_p = xgb.XGBClassifier(device='cpu', **PARAMS).fit(Xp[tr], y[tr])\n_s = shap.TreeExplainer(model_p).shap_values(Xp[te])\ntop_proxy = fp[int(np.abs(_s).mean(0).argmax())]\nXd = Xp[te].copy(); Xd[:, 0] -= 40\nmodel_change = float(model_p.predict_proba(Xd)[:, 1].mean() - model_p.predict_proba(Xp[te])[:, 1].mean())\ntrue_change = 0.0",
     r"""check("T9 top_proxy", top_proxy, "idd_ws_ua")
check("T9 the model believes lowering idd helps", bool(model_change < -0.002), True)
check("T9 true_change", true_change, 0.0, tol=1e-12)"""),
    (r"""**Task 10 (screen on new lots).** Choose `thr` on the validation lots among `ths = np.unique(np.quantile(prob(X[va]), np.linspace(0.5, 0.999, 400)))` minimising `20*escapes + overkill`; then store `cost_test` = `20*escapes + overkill` on the test lots at `thr` (reject when `prob >= thr`).""",
     "thr = None  # YOUR CODE HERE\ncost_test = None",
     "pv = prob(X[va]); ths = np.unique(np.quantile(pv, np.linspace(0.5, 0.999, 400)))\ncs = [20 * ((pv < t) & (y[va] == 1)).sum() + ((pv >= t) & (y[va] == 0)).sum() for t in ths]\nthr = float(ths[int(np.argmin(cs))])\npt = prob(X[te]); cost_test = int(20 * ((pt < thr) & (y[te] == 1)).sum() + ((pt >= thr) & (y[te] == 0)).sum())",
     r"""_pv = prob(X[va]); _ths = np.unique(np.quantile(_pv, np.linspace(0.5, 0.999, 400)))
_cs = np.array([20 * ((_pv < t) & (y[va] == 1)).sum() + ((_pv >= t) & (y[va] == 0)).sum() for t in _ths]); _t = float(_ths[_cs.argmin()])
_pt = prob(X[te])
check("T10 thr", thr, _t, tol=1e-9)
check("T10 cost_test", cost_test, int(20 * ((_pt < _t) & (y[te] == 1)).sum() + ((_pt >= _t) & (y[te] == 0)).sum()))
check("T10 screen beats no screen", bool(cost_test < 20 * y[te].sum()), True)"""),
    (r"""**Task 11 (interpretation).** Answer `True` / `False`:
- `shap_is_causal`: does a large SHAP value prove that changing that WS parameter changes FT yield?
- `sum_rule`: do the SHAP values of one die sum to $f(x) - E[f]$ (in log-odds)?
- `twins_split`: do two near-duplicate WS probes tend to split their credit?
- `obs_credits_proxy`: can observational SHAP give credit to a feature the model never uses?""",
     "shap_is_causal = None  # YOUR CODE HERE\nsum_rule = None\ntwins_split = None\nobs_credits_proxy = None",
     "shap_is_causal = False\nsum_rule = True\ntwins_split = True\nobs_credits_proxy = True",
     r"""check("T11 shap_is_causal", shap_is_causal, False)
check("T11 sum_rule", sum_rule, True)
check("T11 twins_split", twins_split, True)
check("T11 obs_credits_proxy", obs_credits_proxy, True)"""),
]
def build(kind: str):
    head = (f"# m43 Explainability (SHAP): {kind}\n\n"
            "Data: `ws_ft_shap(dies_per_wafer=500, seed=0)`: 10 time-ordered lots x 4 wafers x 500 dies, FT fail rate 2 %, "
            "lot L07 has a vth excursion, `idd_ws_ua` is a correlated proxy of vth with no effect on FT. Train L01-L06, "
            "validation L07-L08, test L09-L10. Write your code in the cells marked `# YOUR CODE HERE`, then run the "
            "check cell below it. Tasks build on each other: run them in order.")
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
