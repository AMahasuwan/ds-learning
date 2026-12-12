"""Generate the m48 capstone notebooks (trees & boosting): lesson, assignment, solution.
Run: ~/miniforge3/envs/ds_learning/bin/python scripts/make_m48.py
Idempotent: overwrites the three notebooks in modules/b7_capstones/m48_capstone_trees_boosting/.
Uses only dslearn/capstone.py (shared problem) and dslearn/data_m48.py (helpers of this module).
Running the lesson saves six models with save_result to modules/b7_capstones/results/.
The assignment and solution save to a temporary registry, so they never overwrite the lesson's results.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b7_capstones" / "m48_capstone_trees_boosting"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
MOD = "m48_capstone_trees_boosting"
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP = r"""
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb
import shap
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import average_precision_score, brier_score_loss
from dslearn import capstone as C
from dslearn import data_m48 as M
from dslearn.grader import check, check_array, check_function, set_module
from dslearn.plotting import use_style
set_module("m48_capstone_trees_boosting")
use_style()
warnings.filterwarnings("ignore")
pd.set_option("display.precision", 4)
DEVICE = M.pick_device()
print("xgboost", xgb.__version__, "| lightgbm", lgb.__version__, "| shap", shap.__version__,
      "| xgboost training device:", DEVICE)
tr, va = M.add_neighbours(C.get_train()), M.add_neighbours(C.get_val())   # never C.get_test(): m52 only
C.assert_no_test_lots(tr); C.assert_no_test_lots(va)
FS = M.feature_sets()
F0, F1 = FS["WS only"], FS["WS + neighbours"]
y, g, yv = tr[C.TARGET].to_numpy(), tr["lot"].to_numpy(), va[C.TARGET].to_numpy()
CV = C.LotGroupKFold(5)
_reg = C.load_results()
_base = _reg[(_reg["module_id"] == "m46_capstone_problem_data") & (_reg["model_name"] != "no screen")] if len(_reg) else _reg
AP_BAR = float(_base["ap"].max()) if len(_base) else 0.118     # best m46 baseline (validation AP)
COST_BAR = C.COST_ESCAPE * int(yv.sum())                        # no screen
print(f"train {len(tr)} dies ({y.sum()} fails) | validation {len(va)} dies ({yv.sum()} fails)")
print(f"pass bar: validation AP > {AP_BAR:.3f} (best m46 baseline) and cost < {COST_BAR} (no screen)")
def lot_cv_ap(model, F):
    "AP of each of the 5 lot folds of the train lots (the pipeline is refitted inside every fold)."
    return cross_val_score(model, tr[F], y, groups=g, cv=CV, scoring="average_precision")
def val_eval(model, F):
    "Validation scores, the cost-optimal threshold chosen on the validation lots, and C.score there."
    p = model.predict_proba(va[F])[:, 1]
    t = C.choose_threshold(yv, p)
    return p, t, C.score(yv, p, t)
"""
LESSON = [md(r"""
# m48 Capstone: trees & boosting (lesson)
**The capstone question (m46):** using only the wafer-sort (WS) readings of a die, which dies should be rejected at WS so that the cost $20\,n_{esc} + n_{ovk}$ on new lots is as low as possible?
This module attacks the shared problem of `dslearn/capstone.py` with the tree family: a single **decision tree** (m15) that a test engineer can read as a screening rule, a **random forest** (m16), and **gradient boosting** with XGBoost and LightGBM (m17), each tuned with lot-grouped cross-validation (m41) on the train lots, with and without the label-free **neighbour features**, then explained with **SHAP reason codes** (m43) for the dies the screen still lets through (the escapes).
| Part | Content |
|---|---|
| 1 | Recap of the tree family and why it suits this problem |
| 2 | Data preparation decisions for trees (and why) |
| 3 | Decision tree: tuning, readable screening rules, survivor view on the validation dies |
| 4 | Random forest: tuning and importance |
| 5 | Gradient boosting: XGBoost on the GPU and LightGBM, tuned with lot-grouped CV |
| 6 | With vs without neighbour features |
| 7 | Threshold on the validation lots, lot-bootstrap confidence intervals, the pass bar |
| 8 | Diagnostics: calibration, per-lot metrics, SHAP reason codes of the escapes |
| 9 | Save to the registry, and the capstone rules for the assignment |
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck) › Chapter 6. Statistical Machine Learning › Bagging and the Random Forest / Hyperparameters › p.287 (`min_samples_leaf` and `max_leaf_nodes` are the two key random-forest knobs; defaults overfit noisy data; larger leaves give fewer spurious rules).
- Practical Statistics for Data Scientists › Chapter 6. Statistical Machine Learning › Bagging and the Random Forest / Hyperparameters › p.288 (random forest = bagging + feature sampling at each split; tune the hyperparameters with cross-validation).
- Practical Statistics for Data Scientists › Chapter 6. Statistical Machine Learning › Boosting / Hyperparameters and Cross-Validation › p.297 (choose `eta` and `max_depth` of xgboost by cross-validation over a grid).
- Practical Statistics for Data Scientists › Chapter 6. Statistical Machine Learning › Boosting / Hyperparameters and Cross-Validation › p.298 (meaning and defaults of `learning_rate`, `n_estimators`, `max_depth`, `subsample`, `colsample_bytree`, `reg_lambda`, `reg_alpha`; boosting uses shallow trees).
- Practical Statistics for Data Scientists › Chapter 6. Statistical Machine Learning › Boosting / Hyperparameters and Cross-Validation › p.300 (boosting overfits unless tuned; cross-validation matters most for boosting).
- Not in the course library: Breiman, *Random forests* (Machine Learning 2001); Chen & Guestrin, *XGBoost* (KDD 2016); Ke et al., *LightGBM* (NeurIPS 2017); Lundberg et al., *From local explanations to global understanding with explainable AI for trees* (Nature MI 2020); Field & Welsh, *Bootstrapping clustered data* (JRSS-B 2007).
"""), code(SETUP)]
LESSON += [md(r"""
## Part 1. Recap: the tree family on a screening problem
- **Decision tree (m15).** Splits the dies again and again on one test at a time, choosing the split that most lowers the Gini impurity $G = 1 - \sum_k p_k^2$ of the two children (weighted by their sizes). A leaf is a box in WS-test space; its fail rate is the score. A shallow tree **is** a screening rule ("reject when `ileak > a` AND `rcont > b`").
- **Random forest (m16).** Averages $B$ deep trees, each grown on a bootstrap sample of the dies and allowed to look at only a random fraction of the tests at each split: $\hat p(x) = \frac1B\sum_b T_b(x)$. Averaging decorrelated trees removes most of the variance of a single tree.
- **Gradient boosting (m17).** Adds shallow trees one after another, each fitted to the gradient of the log-loss of the current model: $F_m(x) = F_{m-1}(x) + \eta\, f_m(x)$, $\hat p = \sigma(F_M)$. XGBoost adds a second-order (Newton) step and an L2 penalty on the leaf values; LightGBM grows leaf-wise with histogram splits.
- **SHAP (m43).** Splits each die's log-odds into one additive contribution per input: $F(x) = \phi_0 + \sum_j \phi_j(x)$. For an escape the most negative $\phi_j$ are its **reason codes**: what made the model think it was good.
**Why trees fit this problem (m46 Part 3).** The FT fail mechanism contains an **AND interaction** (high leakage AND high contact resistance), a **ring** in the $v_{th,n}$-$v_{th,p}$ plane (fails far out in either direction), linear drifts (Idd, bandgap, PSRR) and **local wafer blobs**. A tree draws the AND as two consecutive splits and the ring as a few boxes; a linear model can do neither. Trees also ignore monotone rescaling and resist outliers. Their weak point is smooth linear trends (a staircase is needed), which boosting fixes by adding many small steps.
"""), md(r"""
## Part 2. Data preparation decisions (and why)
| Decision | What we do | Why |
|---|---|---|
| Leak trap `ft_idd_ma` | dropped (`M.feature_sets()` asserts it) | measured at FT: it is partly the outcome and does not exist when the WS screen decides (m46 3.4) |
| Scaling | **off**: `M.tree_preprocessor` = `C.make_preprocessor(..., scale=False)` | a split "x > a" is unchanged by any monotone rescaling, so scaling cannot help a tree; turning it off keeps the rules in physical units |
| Log of the leakages | kept | does not change the tree either (monotone), but the rules read in decades: `log10_ileak_vdd_na > 0.36` = leakage above 2.3 nA |
| Median imputation + missing flags | kept, fitted inside each fold | XGBoost/LightGBM could route NaN themselves, but sklearn trees cannot; one shared pipeline keeps the families comparable, and the flag `gain_db_missing` lets a tree split on "missing" (edge dies) |
| Robust clipping (k = 5) | kept | harmless for trees (a split inside the normal range is unchanged); it stops a contact glitch from creating a leaf of its own |
| Nuisance columns | kept (they are allowed features) | under lot-grouped CV a lot fingerprint (`chuck_temp_c`) cannot help; Part 8 checks that the models do not lean on it |
| Neighbour features | `M.add_neighbours`: mean of `ileak_io_na`, `ileak_vdd_na` (in log10), `rcont_ohm`, `idd_q_ma` over the 8 wafer neighbours | WS readings only, available at WS time for the whole wafer, so not leakage; a single die hides the blob in its noise, the neighbourhood mean does not (m46 3.2) |
| Class imbalance | no re-weighting | the threshold is chosen afterwards by cost on the validation lots (m42), so the ranking is what matters; re-weighting would only bend the probabilities |
"""), code(r"""
pre0 = M.tree_preprocessor(F0).fit(tr[F0])
pre1 = M.tree_preprocessor(F1).fit(tr[F1])
names0, names1 = M.output_names(pre0, F0), M.output_names(pre1, F1)
print("WS only:", len(F0), "features ->", len(names0), "columns; with neighbours:", len(F1), "->", len(names1))
print("indicator columns:", [n for n in names1 if n.endswith("_missing")])
print("neighbour columns:", [n for n in names1 if n.endswith("_nb")])
nb_auc = {c: max(a, 1 - a) for c in [c + "_nb" for c in M.NB_COLS]
          for a in [__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, tr[c])]}
print("single-column AUC of the neighbour means (train lots):", {k: round(v, 3) for k, v in nb_auc.items()})
check("leak trap never a feature", bool(set(F1) & set(C.LEAK_COLUMNS)), False)
check("22 + 3 indicator columns without neighbours", len(names0), 25)
check("26 + 3 indicator columns with neighbours", len(names1), 29)
check("no NaN after the tree preprocessor", int(np.isnan(pre1.transform(va[F1])).sum()), 0)
""")]
LESSON += [md(r"""
## Part 3. Decision tree: a screening rule a test engineer can read
### 3.1 Hyperparameters in plain words
| Parameter | Plain words | Grid / value | Recommended and why |
|---|---|---|---|
| `max_depth` | how many questions in a row one rule may ask (one AND per level) | 2, 3, 4, 5, 6 | 3-6: the AND interaction needs 2 levels, the ring a few more; with `min_samples_leaf=50` lot-CV still improves up to 6, beyond that the rules stop being readable |
| `min_samples_leaf` | the smallest group of dies a rule may end in | 50 | 50 (about 0.3 % of the train dies): with 1.5 % fails, a leaf of 50 dies holds about 1 fail on average, so smaller leaves are noise; p.287 |
| `criterion` | impurity measure of a split | `"gini"` | Gini and entropy pick almost the same splits; Gini is cheaper |
| `class_weight` | up-weights the rare fails | `None` | the threshold is set by cost afterwards (m42) |
| `ccp_alpha` | cost-complexity pruning strength | 0 | `max_depth` + `min_samples_leaf` already bound the size and are easier to explain |
| `random_state` | tie-breaking between equally good splits | 0 | reproducible rules |
"""), code(r"""
t0 = time.time()
dt_rows = []
for fs_name, F in FS.items():
    for d in [2, 3, 4, 5, 6]:
        m = make_pipeline(M.tree_preprocessor(F), DecisionTreeClassifier(max_depth=d, min_samples_leaf=50, random_state=0))
        a = lot_cv_ap(m, F)
        dt_rows.append({"features": fs_name, "max_depth": d, "cv_ap": a.mean(), "cv_ap_sd": a.std()})
dt_grid = pd.DataFrame(dt_rows)
display(dt_grid.pivot(index="max_depth", columns="features", values="cv_ap").round(4))
best_dt = dt_grid.loc[dt_grid["cv_ap"].idxmax()]
DT_FS, DT_D = best_dt["features"], int(best_dt["max_depth"])
print(f"best: {DT_FS}, max_depth={DT_D}, lot-CV AP {best_dt['cv_ap']:.3f} +- {best_dt['cv_ap_sd']:.3f}  ({time.time() - t0:.1f} s)")
check("the tree is tuned on 10 configurations of lot-CV", len(dt_grid), 10)
check("depth 2 is too shallow (the best depth is deeper)", bool(DT_D > 2), True)
"""), md(r"""
### 3.2 The rules
Fit the chosen tree on all train lots and list every leaf as a rule, with its training counts. `M.tree_rules` walks the tree from the root to each leaf; the thresholds are in the physical units of the preprocessor output (log10 for the leakages).
"""), code(r"""
F_DT = FS[DT_FS]
dt = make_pipeline(M.tree_preprocessor(F_DT), DecisionTreeClassifier(max_depth=DT_D, min_samples_leaf=50, random_state=0)).fit(tr[F_DT], y)
names_dt = M.output_names(dt[0], F_DT)
rules = M.tree_rules(dt[-1], names_dt)
show = rules[rules["n"] >= 50].head(6)
for _, r in show.iterrows():
    print(f"leaf {r['leaf']:3d}: n={r['n']:5d} fails={r['fails']:3d} rate={r['fail_rate']:.1%} | {r['text']}")
top_rule = show[show["rule"].map(len) >= 2].iloc[0]["rule"]   # riskiest rule with 2+ tests
p_dt, t_dt, s_dt = val_eval(dt, F_DT)
print(f"decision tree on the validation lots: AP {s_dt['ap']:.3f}, AUC {s_dt['auc']:.3f}, cost {s_dt['cost']} (no screen {COST_BAR})")
check("the leaves partition the train dies", int(rules["n"].sum()), len(tr))
check("the riskiest rule fails far above the base rate (train)", bool(show.iloc[0]["fail_rate"] > 5 * y.mean()), True)
check("repeated tests are merged (no feature twice on one side)", all(len(set((f, o) for f, o, _ in r)) == len(r) for r in rules["rule"]), True)
""")]
LESSON += [md(r"""
### 3.3 Survivor view of the riskiest two-test rule on the validation dies
Repeated tests on one feature are merged into the tightest bound (`M.simplify_rule`), and the riskiest rule with at least two different tests is shown. A rule is judged on dies it has never seen. The survivor view applies the rule **one step at a time** to the 5 706 validation dies: each panel shows the dies still inside the rule before that step (x = die index in lot order, y = the step's parameter), the dashed split threshold and the shaded side the rule keeps. The title gives what is left after the step: total, pass, fail, fail rate and capture (share of all validation fails).
"""), code(r"""
Zv_dt = dt[0].transform(va[F_DT])
surv = M.survivor_steps(Zv_dt, yv, names_dt, top_rule)
display(surv)
fig = M.plot_survivor(Zv_dt, yv, names_dt, top_rule, lots=va["lot"].to_numpy())
plt.show()
inside = M.rule_mask(Zv_dt, names_dt, top_rule)
print(f"rule on the validation lots: {inside.sum()} dies, fail rate {yv[inside].mean():.1%} vs base {yv.mean():.2%}, "
      f"capture {yv[inside].sum() / yv.sum():.1%}")
check("the last survivor step equals the full rule", int(surv["total"].iloc[-1]), int(inside.sum()))
check("the rule still enriches fails on new lots", bool(yv[inside].mean() > 2 * yv.mean()), True)
"""), md(r"""
**Reading the result.** Each step narrows the group and raises its fail rate; the last panel is the rule. On new lots the rule keeps its enrichment but catches only a small share of all fails: one box of WS space covers one mechanism. A whole tree is a set of such boxes, and its validation AP is printed above. This is the honest limit of a readable rule, and the reason for forests and boosting.
""")]
LESSON += [md(r"""
## Part 4. Random forest
### 4.1 Hyperparameters in plain words
| Parameter | Plain words | Grid / value | Recommended and why |
|---|---|---|---|
| `n_estimators` | number of trees averaged | 150 | more trees never overfit, they only cost time; the AP is flat beyond about 100-200 here |
| `min_samples_leaf` | smallest group of dies at the end of each tree | 5, 20 | the key knob (p.287): smaller leaves = deeper trees that see rare AND regions; averaging removes their noise |
| `max_features` | share of the tests each split may choose from | 0.33 | about a third decorrelates the trees; `sqrt` (5 of 25) often misses the 2 tests of the AND interaction |
| `max_samples` | share of the dies in each bootstrap sample | 0.5 | halves the time and decorrelates the trees further with no loss in AP here |
| `max_depth` | depth limit | None | depth is controlled by `min_samples_leaf` |
| `class_weight` | up-weights the rare fails | None | the threshold is set by cost (m42) |
| `n_jobs`, `random_state` | CPU cores, seed | -1, 0 | sklearn forests run on the CPU (all cores); seeded for reproducibility |
"""), code(r"""
t0 = time.time()
def rf_model(F, msl):
    return make_pipeline(M.tree_preprocessor(F), RandomForestClassifier(n_estimators=150, min_samples_leaf=msl, max_features=0.33,
                                                                        max_samples=0.5, n_jobs=-1, random_state=0))
rf_rows = [{"features": "WS only", "min_samples_leaf": msl, "cv_ap": lot_cv_ap(rf_model(F0, msl), F0).mean()} for msl in [5, 20]]
RF_MSL = int(max(rf_rows, key=lambda r: r["cv_ap"])["min_samples_leaf"])
rf_rows.append({"features": "WS + neighbours", "min_samples_leaf": RF_MSL, "cv_ap": lot_cv_ap(rf_model(F1, RF_MSL), F1).mean()})
rf_grid = pd.DataFrame(rf_rows)
display(rf_grid.round(4))
rf0, rf1 = rf_model(F0, RF_MSL).fit(tr[F0], y), rf_model(F1, RF_MSL).fit(tr[F1], y)
p_rf0, t_rf0, s_rf0 = val_eval(rf0, F0)
p_rf1, t_rf1, s_rf1 = val_eval(rf1, F1)
imp = pd.Series(rf1[-1].feature_importances_, index=names1).sort_values(ascending=False)
print(f"min_samples_leaf={RF_MSL} | validation AP: WS only {s_rf0['ap']:.3f}, + neighbours {s_rf1['ap']:.3f} ({time.time() - t0:.1f} s)")
print("top impurity importances (with neighbours):", imp.head(6).round(3).to_dict())
check("the forest beats the single tree on the validation lots", bool(max(s_rf0["ap"], s_rf1["ap"]) > s_dt["ap"]), True)
"""), md(r"""
**Reading the result.** Small leaves win: the forest needs deep trees to reach the rare AND corner, and the averaging over 150 decorrelated trees removes the noise a single deep tree would carry. The impurity importance is biased toward continuous, noisy columns (m16); Part 8 uses SHAP instead for the explanations.
""")]
LESSON += [md(r"""
## Part 5. Gradient boosting: XGBoost (GPU) and LightGBM
### 5.1 XGBoost hyperparameters in plain words
| Parameter | Plain words | Grid / value | Recommended and why |
|---|---|---|---|
| `n_estimators` | number of trees added one after another | 300 | with a small learning rate many rounds are needed; together with `learning_rate` it sets the total learning (p.298) |
| `learning_rate` ($\eta$) | how much of each new tree is added | 0.05, 0.1 | small (0.05-0.1) for noisy data: many small steps generalise better than few big ones (p.298) |
| `max_depth` | depth of each tree = order of interactions it can model | 2, 3, 4 | shallow (2-4): depth 2 already holds a pairwise AND; deeper trees invent spurious interactions on rare fails (p.298) |
| `min_child_weight` | minimum Hessian sum in a leaf, about $n\,p(1-p)$ | 5 | with $p \approx 0.015$ a leaf needs roughly 300 dies: it forbids leaves built on 1-2 fails |
| `subsample` | share of the dies drawn for each tree | 0.8 | stochastic boosting: less variance, some regularisation (p.298) |
| `colsample_bytree` | share of the tests each tree may use | 0.8 | spreads the work over the twins and correlated tests |
| `reg_lambda` | L2 penalty on the leaf values | 1 | the default; shrinks leaves with little evidence |
| `scale_pos_weight` | up-weights the fails | 1 | not needed: the threshold is chosen by cost (m42) |
| `tree_method`, `device` | histogram split finding, where to train | `"hist"`, `"cuda"` | GPU-first: the course rule; the printed device proves where it trained |
| `eval_metric` | metric logged during training | `"aucpr"` | the PR curve is the metric of a rare class (m42) |
"""), code(r"""
t0 = time.time()
def xgb_model(F, depth, lr, n=300):
    return make_pipeline(M.tree_preprocessor(F), xgb.XGBClassifier(
        n_estimators=n, learning_rate=lr, max_depth=depth, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, tree_method="hist", device=DEVICE, eval_metric="aucpr", random_state=0))
xg_rows = []
for depth in [2, 3, 4]:
    for lr in [0.05, 0.1]:
        a = lot_cv_ap(xgb_model(F0, depth, lr), F0)
        xg_rows.append({"max_depth": depth, "learning_rate": lr, "cv_ap": a.mean(), "cv_ap_sd": a.std(), "folds": a.round(3).tolist()})
xg_grid = pd.DataFrame(xg_rows)
display(xg_grid.pivot(index="max_depth", columns="learning_rate", values="cv_ap").round(4))
bx = xg_grid.loc[xg_grid["cv_ap"].idxmax()]
XG_D, XG_LR = int(bx["max_depth"]), float(bx["learning_rate"])
xg_cv1 = lot_cv_ap(xgb_model(F1, XG_D, XG_LR), F1)
print(f"best: max_depth={XG_D}, learning_rate={XG_LR}; lot-CV AP WS only {bx['cv_ap']:.3f}, + neighbours {xg_cv1.mean():.3f}")
print("AP per lot fold (WS only):", bx["folds"], "-> the fold with the excursion lot L06 differs")
xg0, xg1 = xgb_model(F0, XG_D, XG_LR).fit(tr[F0], y), xgb_model(F1, XG_D, XG_LR).fit(tr[F1], y)
print("trained on device:", xg1[-1].get_params()["device"], f"({time.time() - t0:.1f} s)")
p_xg0, t_xg0, s_xg0 = val_eval(xg0, F0)
p_xg1, t_xg1, s_xg1 = val_eval(xg1, F1)
print(f"validation AP: WS only {s_xg0['ap']:.3f}, + neighbours {s_xg1['ap']:.3f}")
check("XGBoost was tuned on 6 lot-CV configurations", len(xg_grid), 6)
check("shallow boosting trees are chosen (depth <= 3)", bool(XG_D <= 3), True)
check("boosting beats the single tree on lot-CV", bool(bx["cv_ap"] > best_dt["cv_ap"]), True)
"""), md(r"""
### 5.2 LightGBM hyperparameters in plain words
LightGBM grows each tree **leaf-wise** (always splitting the leaf with the largest gain) on histogram bins, so its size knob is the number of leaves, not the depth. This build trains on the CPU (`n_jobs=4`: on a 19 000-row table more threads only add overhead).
| Parameter | Plain words | Value | Recommended and why |
|---|---|---|---|
| `num_leaves` | leaves per tree | 7 | about the size of a depth-3 tree (8 leaves); leaf-wise trees with many leaves overfit rare fails quickly |
| `min_child_samples` | smallest number of dies in a leaf | 50 | the same reasoning as `min_samples_leaf` of the tree |
| `learning_rate`, `n_estimators` | step size, number of trees | the XGBoost choice, 300 | the same trade-off as XGBoost, so the two libraries are comparable |
| `subsample` + `subsample_freq`, `colsample_bytree` | row and column sampling per tree | 0.8, 1, 0.8 | stochastic boosting; `subsample_freq=1` is needed, otherwise LightGBM ignores `subsample` |
| `verbose` | log level | -1 | silent |
"""), code(r"""
t0 = time.time()
def lgb_model(F):
    return make_pipeline(M.tree_preprocessor(F), lgb.LGBMClassifier(
        n_estimators=300, learning_rate=XG_LR, num_leaves=7, min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, n_jobs=4, verbose=-1, random_state=0))
lg_cv1 = lot_cv_ap(lgb_model(F1), F1)
lg0, lg1 = lgb_model(F0).fit(tr[F0], y), lgb_model(F1).fit(tr[F1], y)
p_lg0, t_lg0, s_lg0 = val_eval(lg0, F0)
p_lg1, t_lg1, s_lg1 = val_eval(lg1, F1)
print(f"LightGBM lot-CV AP (+ neighbours) {lg_cv1.mean():.3f} | validation AP: WS only {s_lg0['ap']:.3f}, "
      f"+ neighbours {s_lg1['ap']:.3f} ({time.time() - t0:.1f} s)")
r_xl = np.corrcoef(p_xg1, p_lg1)[0, 1]
print(f"correlation of the XGBoost and LightGBM validation scores: {r_xl:.3f}")
check("two boosting libraries agree closely", bool(r_xl > 0.85), True)
""")]
LESSON += [md(r"""
## Part 6. With vs without neighbour features
The same model, the same hyperparameters, two feature sets. Lot-CV on the train lots says whether the neighbour means help *in general*; the validation lots show it on new lots.
"""), code(r"""
cmp = pd.DataFrame([
    {"family": "decision tree", "features": DT_FS, "val_ap": s_dt["ap"], "val_cost": s_dt["cost"]},
    {"family": "random forest", "features": "WS only", "val_ap": s_rf0["ap"], "val_cost": s_rf0["cost"]},
    {"family": "random forest", "features": "WS + neighbours", "val_ap": s_rf1["ap"], "val_cost": s_rf1["cost"]},
    {"family": "XGBoost", "features": "WS only", "val_ap": s_xg0["ap"], "val_cost": s_xg0["cost"]},
    {"family": "XGBoost", "features": "WS + neighbours", "val_ap": s_xg1["ap"], "val_cost": s_xg1["cost"]},
    {"family": "LightGBM", "features": "WS only", "val_ap": s_lg0["ap"], "val_cost": s_lg0["cost"]},
    {"family": "LightGBM", "features": "WS + neighbours", "val_ap": s_lg1["ap"], "val_cost": s_lg1["cost"]},
])
display(cmp.round(4))
fig, ax = plt.subplots(figsize=(7, 3))
for k, (fs, col) in enumerate([("WS only", "#0072B2"), ("WS + neighbours", "#D55E00")]):
    sub = cmp[(cmp["features"] == fs) & (cmp["family"] != "decision tree")]
    ax.bar(np.arange(len(sub)) + 0.38 * k, sub["val_ap"], width=0.38, color=col, label=fs)
ax.set_xticks(np.arange(3) + 0.19); ax.set_xticklabels(["random forest", "XGBoost", "LightGBM"])
ax.axhline(AP_BAR, color="k", ls=":", label=f"best m46 baseline {AP_BAR:.3f}")
ax.set(ylabel="validation AP"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()
gain = cmp[cmp["features"] == "WS + neighbours"]["val_ap"].mean() - cmp[(cmp["features"] == "WS only") & (cmp["family"] != "decision tree")]["val_ap"].mean()
print(f"mean validation AP gain from the neighbour means (3 ensembles): {gain:+.3f}")
check("every ensemble beats the best m46 baseline", bool((cmp[cmp["family"] != "decision tree"]["val_ap"] > AP_BAR).all()), True)
"""), md(r"""
**Reading the result.** The neighbour means carry the blob signal a single die hides, so they tend to help, but the gain is small next to the gap between the families and next to the lot-to-lot spread (Part 7). A change this small has to be judged with a confidence interval, not by a single validation number.
""")]
LESSON += [md(r"""
## Part 7. Threshold, confidence intervals and the pass bar
**Champion choice.** The champion is chosen by **lot-CV AP on the train lots** (not by the validation AP, which would turn the validation lots into a second training set). The threshold of every model is `C.choose_threshold` on the validation lots, as m46 requires.
**Why a lot bootstrap.** The validation lots hold only about 75 fails, so an AP or a cost from them is noisy. Resampling **whole lots** with replacement is the honest unit (a screen is deployed lot by lot, and lots differ); with 3 lots it gives only 10 distinct resamples, so a two-stage **lot-then-wafer** bootstrap is shown next to it as the finer view (Field & Welsh 2007). The threshold stays fixed: the interval is for the screen as frozen.
"""), code(r"""
cands = {"xgboost": (bx["cv_ap"], p_xg0, t_xg0, s_xg0), "xgboost + neighbours": (xg_cv1.mean(), p_xg1, t_xg1, s_xg1)}
CHAMP = max(cands, key=lambda k: cands[k][0])
_, p_ch, t_ch, s_ch = cands[CHAMP]
print(f"champion by lot-CV AP: {CHAMP} | validation AP {s_ch['ap']:.3f}, cost {s_ch['cost']}, capture {s_ch['capture']:.1%}, "
      f"overkill {s_ch['overkill']}, escapes {s_ch['escapes']}, DPPM {s_ch['dppm']:.0f}, reject rate {s_ch['reject_rate']:.2%}")
models = {"decision tree": (p_dt, t_dt, s_dt), "random forest": (p_rf0, t_rf0, s_rf0),
          "random forest + neighbours": (p_rf1, t_rf1, s_rf1), "xgboost": (p_xg0, t_xg0, s_xg0),
          "xgboost + neighbours": (p_xg1, t_xg1, s_xg1), "lightgbm + neighbours": (p_lg1, t_lg1, s_lg1)}
ci_rows = []
for name, (p, t, s) in models.items():
    lb = M.lot_bootstrap(yv, p, va["lot"], t, n_boot=500, seed=0)
    wb = M.wafer_bootstrap(yv, p, va["lot"], va["wafer"], t, n_boot=500, seed=0)
    ci_rows.append({"model": name, "val_ap": s["ap"], "ap_lot_ci": lb["ap_ci"], "ap_wafer_ci": wb["ap_ci"],
                    "cost": s["cost"], "cost_lot_ci": lb["cost_ci"], "cost_wafer_ci": wb["cost_ci"]})
ci = pd.DataFrame(ci_rows).set_index("model")
display(ci.map(lambda v: tuple(round(x, 3) for x in v) if isinstance(v, tuple) else round(v, 4)))
check("champion AP above the best m46 baseline", bool(s_ch["ap"] > AP_BAR), True)
check("champion cost below no screen", bool(s_ch["cost"] < COST_BAR), True)
check("the threshold is the validation-lot cost optimum", t_ch, C.choose_threshold(yv, p_ch), tol=0)
check("the lot-bootstrap AP interval of the champion stays above the baseline", bool(ci.loc[CHAMP, "ap_lot_ci"][0] > AP_BAR), True)
"""), md(r"""
**Reading the result.** The intervals are wide: lot-to-lot variation is the biggest uncertainty of a WS screen. The lot-then-wafer interval is the wider one, because it adds the wafer-to-wafer variation inside each lot; the lot-only interval has just 10 distinct resamples of 3 lots and understates the spread. Two models whose intervals overlap widely (for example with and without the neighbour means) are not shown to differ by these 3 lots; m52 decides on the held-out lots. What *is* robust is the gap between the ensembles and the m46 baselines.
""")]
LESSON += [md(r"""
## Part 8. Diagnostics
### 8.1 Calibration and per-lot metrics
A screen is a ranking plus a threshold, so calibration is not required for the decision, but a calibrated score can be read as an FT-fail probability (and a threshold of 0.05 then means "reject when the fail risk is 5 % or more", which is exactly the break-even of a 20:1 cost: $1/(1+20) \approx 0.048$).
"""), code(r"""
def reliability(p, yy, bins=8):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return np.array([p[b == k].mean() for k in range(bins)]), np.array([yy[b == k].mean() for k in range(bins)])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for name, col in [("random forest + neighbours", "#009E73"), (CHAMP, "#D55E00"), ("decision tree", "#0072B2")]:
    mp, fr = reliability(models[name][0], yv)
    axes[0].plot(mp, fr, "o-", color=col, label=f"{name} (Brier {brier_score_loss(yv, models[name][0]):.4f})")
lim = max(axes[0].get_xlim()[1], axes[0].get_ylim()[1])
axes[0].plot([0, lim], [0, lim], "k:", lw=1); axes[0].set(xlabel="mean predicted p (bin)", ylabel="observed fail rate", title="reliability (validation lots)")
axes[0].legend(fontsize=7)
lot_rows = []
for lot in C.SPLIT["val"]:
    mk = va["lot"].to_numpy() == lot
    s_l = C.score(yv[mk], p_ch[mk], t_ch)
    lot_rows.append({"lot": lot, "n_fail": s_l["n_fail"], "ap": s_l["ap"], "capture": s_l["capture"], "escapes": s_l["escapes"],
                     "overkill": s_l["overkill"], "cost": s_l["cost"], "dppm": s_l["dppm"]})
per_lot = pd.DataFrame(lot_rows).set_index("lot")
axes[1].bar(per_lot.index, per_lot["ap"], color="#0072B2"); axes[1].axhline(AP_BAR, color="k", ls=":")
axes[1].set(title=f"{CHAMP}: AP per validation lot", ylabel="AP")
plt.tight_layout(); plt.show()
display(per_lot.round(4))
check("per-lot costs add up to the total cost", int(per_lot["cost"].sum()), int(s_ch["cost"]))
"""), md(r"""
### 8.2 Which inputs the champion uses, and the nuisance check
"""), code(r"""
F_CH = F1 if CHAMP.endswith("neighbours") else F0
champ = xg1 if CHAMP.endswith("neighbours") else xg0
names_ch = M.output_names(champ[0], F_CH)
booster = champ[-1]
booster.set_params(device="cpu")               # explain on the CPU (NumPy input, no device-mismatch copies)
Zv = champ[0].transform(va[F_CH])
explainer = shap.TreeExplainer(booster)
phi = explainer.shap_values(Zv)
margin = booster.predict(Zv, output_margin=True)
print("SHAP additivity: max |phi_0 + sum(phi) - margin| =", float(np.abs(explainer.expected_value + phi.sum(1) - margin).max()))
glob = pd.Series(np.abs(phi).mean(0), index=names_ch).sort_values(ascending=False)
display(glob.head(10).round(4).to_frame("mean |SHAP| (log-odds), validation dies"))
rank_nuis = {c: int(list(glob.index).index(c)) + 1 for c in C.NUISANCE}
print("rank of the nuisance columns (of", len(glob), "):", rank_nuis)
check_array("SHAP values add up to the model margin", explainer.expected_value + phi.sum(1), margin, tol=1e-3)
check("no nuisance column in the top 5", bool(min(rank_nuis.values()) > 5), True)
"""), md(r"""
**Reading the result.** The champion relies on the physics the generator put in: the two threshold voltages (the ring), Idd, the bandgap, PSRR, the contact chain and the leakages. The chuck temperature is not in the top 5 but is not zero either: it is constant per lot, so the model has learned a lot-level offset from the 10 train lots. Under lot-grouped CV such an offset cannot be tuned to the held-out lots, but it can still be wrong for a new lot; dropping the nuisance columns is a candidate experiment for m52.
"""), md(r"""
### 8.3 Failure analysis of the escapes: SHAP reason codes
An **escape** is an FT fail the screen shipped ($p < t$). Its most negative SHAP values say *why the model thought it was good*: which readings looked healthy. Comparing escapes with captured fails tells whether the escapes are a different mechanism (fixable with a new feature) or the same mechanism with weaker readings (only fixable with a lower threshold, at the price of overkill).
"""), code(r"""
esc = np.flatnonzero((yv == 1) & (p_ch < t_ch))
cap = np.flatnonzero((yv == 1) & (p_ch >= t_ch))
codes = M.reason_codes(phi[esc], names_ch, k=3)
codes.insert(0, "die_id", va["die_id"].to_numpy()[esc])
codes.insert(1, "p", p_ch[esc].round(4))
display(codes.sort_values("p", ascending=False).head(10))
d_esc, d_cap = pd.Series(phi[esc].mean(0), index=names_ch), pd.Series(phi[cap].mean(0), index=names_ch)
top = (d_cap - d_esc).sort_values(ascending=False).head(8).index
fig, ax = plt.subplots(figsize=(8, 3.4))
xx = np.arange(len(top))
ax.bar(xx - 0.2, d_cap[top], width=0.4, color="#D55E00", label=f"captured fails (n={len(cap)})")
ax.bar(xx + 0.2, d_esc[top], width=0.4, color="#0072B2", label=f"escapes (n={len(esc)})")
ax.set_xticks(xx); ax.set_xticklabels(top, rotation=30, ha="right", fontsize=8); ax.axhline(0, color="k", lw=0.8)
ax.set(ylabel="mean SHAP (log-odds)", title="what separates captured fails from escapes"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
first_down = pd.Series([r.split(" (")[0] for r in codes["down"]]).value_counts()
print("most common first 'down' reason code of the escapes:", first_down.head(5).to_dict())
check("escapes + captured = validation fails", len(esc) + len(cap), int(yv.sum()))
check("escapes are scored lower than captured fails on average", bool(margin[esc].mean() < margin[cap].mean()), True)
"""), md(r"""
**Reading the result.** The escapes are mostly the *same* mechanisms with weaker readings: their contributions point the same way as the captured fails, only smaller, and their reason codes are the healthy-looking readings of the strongest inputs. Part of the FT fail risk is the hidden lot and wafer effect and the true randomness of the outcome, which no WS feature explains. So the remaining levers are the threshold (more overkill), better spatial features (m49, m51), and the cost ratio itself, a business decision. SHAP explains the **model**, not the physics (m43): a reason code tells which reading the model relied on, not what broke the die.
""")]
LESSON += [md(r"""
## Part 9. Save to the registry, and the capstone rules
Every model is saved with `C.save_result` (validation predictions in `get_val()` row order, the threshold from the validation lots, hyperparameters, lot-CV scores and the bootstrap intervals in `extra`). The test lots are never touched: m52 scores them once.
"""), code(r"""
cv_of = {"decision tree": float(best_dt["cv_ap"]), "random forest": float(rf_grid.iloc[:2]["cv_ap"].max()),
         "random forest + neighbours": float(rf_grid.iloc[2]["cv_ap"]), "xgboost": float(bx["cv_ap"]),
         "xgboost + neighbours": float(xg_cv1.mean()), "lightgbm + neighbours": float(lg_cv1.mean())}
hyper = {"decision tree": {"features": DT_FS, "max_depth": DT_D, "min_samples_leaf": 50, "top_rule": show.iloc[0]["text"]},
         "random forest": {"n_estimators": 150, "min_samples_leaf": RF_MSL, "max_features": 0.33, "max_samples": 0.5},
         "random forest + neighbours": {"n_estimators": 150, "min_samples_leaf": RF_MSL, "max_features": 0.33, "max_samples": 0.5},
         "xgboost": {"n_estimators": 300, "max_depth": XG_D, "learning_rate": XG_LR, "min_child_weight": 5, "subsample": 0.8,
                     "colsample_bytree": 0.8, "device": DEVICE},
         "xgboost + neighbours": {"n_estimators": 300, "max_depth": XG_D, "learning_rate": XG_LR, "min_child_weight": 5,
                                  "subsample": 0.8, "colsample_bytree": 0.8, "device": DEVICE},
         "lightgbm + neighbours": {"n_estimators": 300, "num_leaves": 7, "learning_rate": XG_LR, "min_child_samples": 50}}
paths = []
for name, (p, t, s) in models.items():
    feats = F1 if name.endswith("neighbours") or (name == "decision tree" and DT_FS == "WS + neighbours") else F0
    paths.append(C.save_result(MOD := "m48_capstone_trees_boosting", name, s, p, extra={
        "features": feats, "hyperparameters": hyper[name], "cv_ap": cv_of[name], "champion": name == CHAMP,
        "ap_lot_ci": list(ci.loc[name, "ap_lot_ci"]), "cost_lot_ci": list(ci.loc[name, "cost_lot_ci"])}))
print("saved:", [p.name for p in paths])
reg = C.load_results()
mine = reg[reg["module_id"] == MOD]
display(pd.concat([reg[reg["module_id"] == "m46_capstone_problem_data"], mine])[["module_id", "model_name", "ap", "auc", "cost", "dppm", "reject_rate"]].round(4))
check("six m48 models in the registry", len(mine), 6)
check("every saved threshold is the validation cost optimum",
      all(abs(models[r["model_name"]][1] - r["threshold"]) < 1e-12 for _, r in mine.iterrows()), True)
print(f"DPPM target {C.DPPM_TARGET}: champion {s_ch['dppm']:.0f} DPPM -> {'met' if s_ch['dppm'] <= C.DPPM_TARGET else 'not met on the validation lots'}")
"""), md(r"""
| Rule (checked by the grader) | How this module satisfies it |
|---|---|
| No test-lot use before m52 | only `C.get_train()` / `C.get_val()`; `C.assert_no_test_lots` on both |
| CV grouped by lot | every tuning call uses `C.LotGroupKFold(5)` with `groups=lot` |
| Threshold from the validation lots | `C.choose_threshold(y_val, p_val)`, checked against the saved value |
| Leak trap dropped | `M.feature_sets()` asserts `ft_idd_ma` is absent |
| Quality bar | validation AP above the best m46 baseline and cost below no screen |
Now open `assignment.ipynb`: build your own tree-family screen and pass the same rules.
""")]
SETUP_ASSIGN = SETUP + r"""
import os
import tempfile
os.environ["DSLEARN_CAPSTONE_RESULTS"] = tempfile.mkdtemp(prefix="m48_assign_")   # your saves stay out of the course registry
"""
TASKS = [
    (r"""**Task 1 (feature list).** Store `features` = the list with the 22 WS/nuisance features plus the 4 neighbour means (`M.feature_sets()["WS + neighbours"]`). It must not contain the leak trap.""",
     "features = None  # YOUR CODE HERE",
     "features = M.feature_sets()['WS + neighbours']",
     r"""check("T1 26 features", len(features), 26)
check("T1 leak trap absent", bool(set(features) & set(C.LEAK_COLUMNS)), False)
check("T1 neighbour means present", all(c + "_nb" in features for c in M.NB_COLS), True)"""),
    (r"""**Task 2 (Gini from scratch).** Write `gini(labels)` returning $1 - \sum_k p_k^2$ for a 0/1 array (0 for an empty array).""",
     "def gini(labels):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def gini(labels):\n    a = np.asarray(labels)\n    if a.size == 0:\n        return 0.0\n    p = a.mean()\n    return float(1 - p ** 2 - (1 - p) ** 2)",
     r"""check_function("T2 gini", gini, [((np.array([0, 0, 1, 1]),), 0.5), ((np.array([0, 0, 0]),), 0.0),
                                    ((np.array([1, 0, 0, 0]),), 0.375), ((np.array([]),), 0.0)])"""),
    (r"""**Task 3 (best split from scratch).** Write `best_split(x, labels)` returning the threshold $a$ (a midpoint between consecutive distinct sorted values) that minimises the size-weighted Gini of the two groups `x <= a` and `x > a`. Ties: the smallest threshold.""",
     "def best_split(x, labels):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def best_split(x, labels):\n    x, labels = np.asarray(x, float), np.asarray(labels)\n    u = np.unique(x)\n    best, best_t = np.inf, None\n    for a in (u[1:] + u[:-1]) / 2:\n        l, r = labels[x <= a], labels[x > a]\n        w = (len(l) * gini(l) + len(r) * gini(r)) / len(x)\n        if w < best - 1e-15:\n            best, best_t = w, a\n    return float(best_t)",
     r"""_rng = np.random.default_rng(3); _x = _rng.normal(size=300); _l = (_x + 0.4 * _rng.normal(size=300) > 0.8).astype(int)
_st = DecisionTreeClassifier(max_depth=1).fit(_x[:, None], _l)
check("T3 matches the sklearn stump", best_split(_x, _l), float(_st.tree_.threshold[0]), tol=1e-6)
check("T3 toy", best_split(np.array([1., 2, 3, 4]), np.array([0, 0, 1, 1])), 2.5)"""),
    (r"""**Task 4 (depth by lot-CV).** For `max_depth` in 2, 3, 4, store `cv_ap_by_depth[d]` = mean lot-CV AP (`lot_cv_ap`) of `make_pipeline(M.tree_preprocessor(F0), DecisionTreeClassifier(max_depth=d, min_samples_leaf=50, random_state=0))` on `F0`, and `best_depth` = the depth with the highest value.""",
     "cv_ap_by_depth = None  # YOUR CODE HERE\nbest_depth = None",
     "cv_ap_by_depth = {d: lot_cv_ap(make_pipeline(M.tree_preprocessor(F0), DecisionTreeClassifier(max_depth=d, min_samples_leaf=50, random_state=0)), F0).mean() for d in [2, 3, 4]}\nbest_depth = max(cv_ap_by_depth, key=cv_ap_by_depth.get)",
     r"""_ref = {d: cross_val_score(make_pipeline(M.tree_preprocessor(F0), DecisionTreeClassifier(max_depth=d, min_samples_leaf=50, random_state=0)),
                            tr[F0], y, groups=g, cv=C.LotGroupKFold(5), scoring="average_precision").mean() for d in [2, 3, 4]}
check("T4 cv_ap_by_depth", [cv_ap_by_depth[d] for d in [2, 3, 4]], [_ref[d] for d in [2, 3, 4]], tol=1e-9)
check("T4 best_depth", best_depth, max(_ref, key=_ref.get))"""),
    (r"""**Task 5 (a readable rule on new lots).** Fit `tree_model` = the Task 4 pipeline with `best_depth` on all train lots. With `names = M.output_names(tree_model[0], F0)` and `rules = M.tree_rules(tree_model[-1], names)`, store `top_rule` = the `rule` of the first row with `n >= 50`, and `val_rule_rate` = the FT fail rate of the validation dies inside it (use `M.rule_mask` on `tree_model[0].transform(va[F0])`).""",
     "tree_model = None  # YOUR CODE HERE\ntop_rule = None\nval_rule_rate = None",
     "tree_model = make_pipeline(M.tree_preprocessor(F0), DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=50, random_state=0)).fit(tr[F0], y)\nnames = M.output_names(tree_model[0], F0)\nrules = M.tree_rules(tree_model[-1], names)\ntop_rule = rules[rules['n'] >= 50].iloc[0]['rule']\nval_rule_rate = yv[M.rule_mask(tree_model[0].transform(va[F0]), names, top_rule)].mean()",
     r"""_m = make_pipeline(M.tree_preprocessor(F0), DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=50, random_state=0)).fit(tr[F0], y)
_n = M.output_names(_m[0], F0); _r = M.tree_rules(_m[-1], _n); _top = _r[_r["n"] >= 50].iloc[0]["rule"]
check("T5 top_rule", [(f, o, round(t, 9)) for f, o, t in top_rule], [(f, o, round(t, 9)) for f, o, t in _top])
check("T5 val_rule_rate", val_rule_rate, float(yv[M.rule_mask(_m[0].transform(va[F0]), _n, _top)].mean()), tol=1e-9)
check("T5 the rule enriches fails on the validation lots", bool(val_rule_rate > 2 * yv.mean()), True)"""),
    (r"""**Task 6 (random forest).** Fit `rf_pipe = make_pipeline(M.tree_preprocessor(features), RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_features=0.33, max_samples=0.5, n_jobs=-1, random_state=0))` on the train lots with `features`, and store `p_rf` (validation scores) and `ap_rf` (validation AP).""",
     "rf_pipe = None  # YOUR CODE HERE\np_rf = None\nap_rf = None",
     "rf_pipe = make_pipeline(M.tree_preprocessor(features), RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_features=0.33, max_samples=0.5, n_jobs=-1, random_state=0)).fit(tr[features], y)\np_rf = rf_pipe.predict_proba(va[features])[:, 1]\nap_rf = average_precision_score(yv, p_rf)",
     r"""check("T6 ap_rf matches p_rf", ap_rf, float(average_precision_score(yv, p_rf)), tol=1e-12)
check("T6 one score per validation die", len(p_rf), len(va))
check("T6 the forest beats the best m46 baseline", bool(ap_rf > AP_BAR), True)"""),
    (r"""**Task 7 (XGBoost on the GPU).** Fit `xgb_pipe = make_pipeline(M.tree_preprocessor(features), xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=2, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, tree_method="hist", device=DEVICE, random_state=0))` on the train lots. Store `p_xgb`, `t_xgb = C.choose_threshold(yv, p_xgb)` and `metrics_xgb = C.score(yv, p_xgb, t_xgb)`. Print the device it trained on.""",
     "xgb_pipe = None  # YOUR CODE HERE\np_xgb = None\nt_xgb = None\nmetrics_xgb = None",
     "xgb_pipe = make_pipeline(M.tree_preprocessor(features), xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=2, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, tree_method='hist', device=DEVICE, random_state=0)).fit(tr[features], y)\nprint('trained on', xgb_pipe[-1].get_params()['device'])\np_xgb = xgb_pipe.predict_proba(va[features])[:, 1]\nt_xgb = C.choose_threshold(yv, p_xgb)\nmetrics_xgb = C.score(yv, p_xgb, t_xgb)",
     r"""check("T7 threshold from the validation lots", t_xgb, C.choose_threshold(yv, p_xgb), tol=0)
check("T7 metrics = C.score", metrics_xgb["cost"], C.score(yv, p_xgb, t_xgb)["cost"])
check("T7 AP above the best m46 baseline", bool(metrics_xgb["ap"] > AP_BAR), True)
check("T7 cost below no screen", bool(metrics_xgb["cost"] < COST_BAR), True)"""),
    (r"""**Task 8 (lot-grouped CV by hand).** Store `splits = C.lot_cv_splits(tr, 5)`, check them with `C.assert_lot_grouped(splits, tr["lot"])`, and store `fold_ap` = list of the 5 validation-fold APs of a fresh copy of `xgb_pipe` (use `sklearn.base.clone`) fitted on each training part.""",
     "splits = None  # YOUR CODE HERE\nfold_ap = None",
     "from sklearn.base import clone\nsplits = C.lot_cv_splits(tr, 5)\nC.assert_lot_grouped(splits, tr['lot'])\nfold_ap = []\nfor _a, _b in splits:\n    _mm = clone(xgb_pipe).fit(tr[features].iloc[_a], y[_a])\n    fold_ap.append(average_precision_score(y[_b], _mm.predict_proba(tr[features].iloc[_b])[:, 1]))",
     r"""C.assert_lot_grouped(splits, tr["lot"])
check("T8 five folds", len(fold_ap), 5)
check("T8 each fold holds out 2 whole lots", [len(set(tr["lot"].to_numpy()[te])) for _, te in splits], [2] * 5)
check("T8 mean lot-CV AP above the baseline", bool(np.mean(fold_ap) > AP_BAR), True)"""),
    (r"""**Task 9 (lot bootstrap from scratch).** Write `lot_boot_ap(yy, p, lots, n_boot, seed)`: with `rng = np.random.default_rng(seed)` and `L = sorted(set(lots))`, repeat `n_boot` times: draw `rng.integers(len(L), size=len(L))`, concatenate the rows of the drawn lots (in draw order), append the AP. Return the NumPy array of APs. Then store `ap_ci = (5th, 95th percentile)` for `p_xgb` with `n_boot=300, seed=0`.""",
     "def lot_boot_ap(yy, p, lots, n_boot, seed):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nap_ci = None",
     "def lot_boot_ap(yy, p, lots, n_boot, seed):\n    yy, p, lots = np.asarray(yy), np.asarray(p), np.asarray(lots)\n    rng = np.random.default_rng(seed)\n    L = sorted(set(lots.tolist()))\n    rows = [np.flatnonzero(lots == l) for l in L]\n    out = []\n    for _ in range(n_boot):\n        idx = np.concatenate([rows[i] for i in rng.integers(len(L), size=len(L))])\n        out.append(average_precision_score(yy[idx], p[idx]))\n    return np.array(out)\n\n\n_b = lot_boot_ap(yv, p_xgb, va['lot'], 300, 0)\nap_ci = (float(np.quantile(_b, 0.05)), float(np.quantile(_b, 0.95)))",
     r"""_ref = M.lot_bootstrap(yv, p_xgb, va["lot"], t_xgb, n_boot=300, seed=0, level=0.9)["ap_ci"]
check("T9 matches M.lot_bootstrap", list(ap_ci), list(_ref), tol=1e-12)
check("T9 the interval contains the validation AP", bool(ap_ci[0] <= metrics_xgb["ap"] <= ap_ci[1]), True)"""),
    (r"""**Task 10 (SHAP reason codes of the escapes).** Explain `xgb_pipe[-1]` (first `set_params(device="cpu")`) with `shap.TreeExplainer` on `Zv = xgb_pipe[0].transform(va[features])`. Store `esc_idx` = positions of the escapes (`yv == 1` and `p_xgb < t_xgb`), `phi_esc` = their SHAP values, and `top_down` = the output-column name with the most negative SHAP value for the first escape (`M.output_names(xgb_pipe[0], features)`).""",
     "esc_idx = None  # YOUR CODE HERE\nphi_esc = None\ntop_down = None",
     "xgb_pipe[-1].set_params(device='cpu')\nZv = xgb_pipe[0].transform(va[features])\n_ex = shap.TreeExplainer(xgb_pipe[-1])\nesc_idx = np.flatnonzero((yv == 1) & (p_xgb < t_xgb))\nphi_esc = _ex.shap_values(Zv[esc_idx])\ntop_down = M.output_names(xgb_pipe[0], features)[int(np.argmin(phi_esc[0]))]",
     r"""_Z = xgb_pipe[0].transform(va[features])
_mg = xgb_pipe[-1].predict(_Z[esc_idx], output_margin=True)
_c = xgb_pipe[-1].get_booster().predict(xgb.DMatrix(_Z[esc_idx]), pred_contribs=True)   # xgboost's own TreeSHAP
check("T10 escapes", len(esc_idx), int(metrics_xgb["escapes"]))
check_array("T10 phi_esc = xgboost pred_contribs", phi_esc, _c[:, :-1], tol=1e-3)
check_array("T10 contributions + bias add up to the margin", _c.sum(1), _mg, tol=1e-3)
check("T10 top_down", top_down, M.output_names(xgb_pipe[0], features)[int(np.argmin(phi_esc[0]))])"""),
    (r"""**Task 11 (save your model).** Save it with `path = C.save_result(MOD, "learner xgboost", metrics_xgb, p_xgb, extra={"features": features})` (this registry is a temporary folder, see the setup cell) and store `saved = C.load_results()`.""",
     "MOD = 'm48_capstone_trees_boosting'\npath = None  # YOUR CODE HERE\nsaved = None",
     "MOD = 'm48_capstone_trees_boosting'\npath = C.save_result(MOD, 'learner xgboost', metrics_xgb, p_xgb, extra={'features': features})\nsaved = C.load_results()",
     r"""check("T11 one saved model", len(saved), 1)
check("T11 saved threshold = validation optimum", float(saved["threshold"].iloc[0]), C.choose_threshold(yv, p_xgb), tol=1e-12)
check("T11 no test predictions", C.load_results(with_predictions=True)["test_predictions"].iloc[0] is None, True)"""),
    (r"""**Task 12 (interpretation).** Answer `True` / `False`:
- `trees_need_scaling`: does a decision tree need standardised inputs?
- `shap_is_physics`: does a SHAP reason code prove which defect broke the die?
- `nb_is_leakage`: are the neighbour means of WS leakage target leakage?
- `pick_by_val_ap`: should the champion be chosen by the validation AP rather than the lot-CV AP?
- `deeper_is_better`: is a deeper boosting tree always better on rare fails?""",
     "trees_need_scaling = None  # YOUR CODE HERE\nshap_is_physics = None\nnb_is_leakage = None\npick_by_val_ap = None\ndeeper_is_better = None",
     "trees_need_scaling = False\nshap_is_physics = False\nnb_is_leakage = False\npick_by_val_ap = False\ndeeper_is_better = False",
     r"""for _k in ["trees_need_scaling", "shap_is_physics", "nb_is_leakage", "pick_by_val_ap", "deeper_is_better"]:
    check(f"T12 {_k}", globals()[_k], False)"""),
]
def build(kind: str):
    head = (f"# m48 Capstone: trees & boosting ({kind})\n\n"
            "Data: the shared capstone problem of `dslearn/capstone.py` (train lots L01-L10, validation lots L11-L13; "
            "the test lots stay untouched). Write your code in the cells marked `# YOUR CODE HERE`, then run the check "
            "cell below it. Tasks build on each other: run them in order.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("from dslearn.grader import summary\nsummary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nbformat.write(new_notebook(cells=LESSON, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
if __name__ == "__main__":
    main()
