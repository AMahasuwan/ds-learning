"""Generate the m46 capstone notebooks (problem framing & test data): lesson, assignment, solution.
Run: conda run -n ds_learning python scripts/make_m46.py
Idempotent: overwrites the three notebooks in modules/b7_capstones/m46_capstone_problem_data/.
The shared problem lives in dslearn/capstone.py (dataset, frozen lot split, LotGroupKFold, score, registry).
Running the lesson saves the three baselines with save_result to modules/b7_capstones/results/.
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
OUT = Path(__file__).resolve().parent.parent / "modules" / "b7_capstones" / "m46_capstone_problem_data"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
SETUP = r"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from dslearn import capstone as C
from dslearn.grader import check, check_array, set_module
from dslearn.plotting import new_figure, use_style
set_module("m46_capstone_problem_data")
use_style()
warnings.filterwarnings("ignore", message=".*groups parameter is ignored.*")
pd.set_option("display.precision", 4)
"""
LESSON = [md(r"""
# m46 Capstone: problem framing & test data (lesson)
**The capstone question:** *"Using only the wafer-sort (WS) readings of a die, can we decide at wafer sort which dies to ink out, so that fewer bad dies reach the customer, without throwing away too many good ones?"*
Block 7 is one project solved seven times. This module builds the shared problem that m47-m51 attack with every model family (linear and probabilistic, trees and boosting, SVM and kNN, unsupervised/anomaly, deep learning) and that m52 compares on held-out lots. Everything shared lives in `dslearn/capstone.py`:
| Object | What it gives you |
|---|---|
| `make_dataset()`, `get_train()`, `get_val()` | the seeded die table; the 10 train lots; the 3 validation lots |
| `get_test(allow_test=True, caller=...)` | the 3 held-out test lots: **only m52**, every access is logged |
| `LotGroupKFold(5)`, `lot_cv_splits` | cross-validation grouped by lot (m41) |
| `make_preprocessor()` | log of the currents, median imputation + missing flags, robust clipping, scaling |
| `score(y, p, threshold)`, `choose_threshold(y, p)` | AUC, AP, capture, overkill, escapes, cost, DPPM; the cost-optimal threshold |
| `save_result(...)`, `load_results()` | the results registry every capstone writes to |
| Part | Content |
|---|---|
| 1 | Problem framing: the business question, escapes vs overkill, the DPPM target, what "done" means |
| 2 | Data dictionary: every column and its physical meaning |
| 3 | EDA: fail rate by lot and wafer, wafer maps, correlated twins, the excursion lot, the leak-trap column |
| 4 | Data preparation: missing values, scaling, outliers, all inside the CV |
| 5 | Validation scheme: frozen lot split, lot-grouped CV, threshold on the validation lots (m41, m42) |
| 6 | Baselines: no screen, the best single-parameter limit, logistic regression on the top parameters |
| 7 | The capstone rules and the graded assignment |
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck) › Chapter 5. Classification › Evaluating Classification Models › p.237 (train several models, compare on a holdout, then use a third untouched holdout to estimate performance on completely new data: our validation and test lots).
- Practical Statistics for Data Scientists › Chapter 5. Classification › Evaluating Classification Models / Precision, Recall, and Specificity › p.241 (recall = our *capture*; precision = share of rejected dies that are real fails).
- Practical Statistics for Data Scientists › Chapter 5. Classification › Strategies for Imbalanced Data / Exploring the Predictions › p.252 (with rare 1s the value ratio of the two errors should be built into the assessment metric: our cost $20\,n_{esc} + n_{ovk}$).
- Not in the course library: Kaufman, Rosset & Perlich, *Leakage in data mining* (ACM TKDD 2012); Roberts et al., *Cross-validation strategies for data with temporal, spatial, hierarchical structure* (Ecography 2017).
"""), code(SETUP)]
LESSON += [md(r"""
## Part 1. Problem framing
**Process.** Every die is probed at wafer sort (WS): about 20 parametric tests (voltages, currents, speed monitors, analog specs). Dies that pass WS limits are packaged and tested again at final test (FT). About 1.5 % fail FT. Packaging a die that later fails costs the package and the test time; a die that fails *in the field* costs far more.
**Decision.** At WS, after all WS tests, a screen gives each die a score $p$ (an estimated FT-fail probability) and **rejects** it when $p \ge t$. Two errors:
| | FT good | FT fail |
|---|---|---|
| rejected at WS | **overkill** (a good die thrown away) | **captured** fail |
| shipped | correct | **escape** (a fail goes on) |
**Cost.** One escape costs as much as 20 overkilled dies (package, FT time, risk of a field return), so the capstone cost is
$$\text{cost}(t) = 20\,n_{\text{esc}}(t) + 1\cdot n_{\text{ovk}}(t).$$
Rejecting nothing costs $20\times$ the number of fails; rejecting everything costs every good die. The best threshold lies in between.
**DPPM.** Quality is reported as defective parts per million shipped: $\text{DPPM} = 10^6\, n_{\text{esc}} / n_{\text{shipped}}$. With no screen, DPPM $\approx 10^6\times 0.015 = 15\,000$. The capstone target is `C.DPPM_TARGET` = 4000 DPPM on the validation lots, with less than 5 % of the dies rejected.
**What "done" means for a capstone model.**
1. Tuned with `LotGroupKFold` on the train lots only; every data-dependent step inside the pipeline.
2. Threshold chosen on the validation lots by `choose_threshold` (minimum cost), then scored with `score`.
3. Validation AP above the best baseline of this module (single limit or logistic), and cost below the no-screen cost.
4. Saved with `save_result`; the test lots are never touched (m52 scores them once).
"""), code(r"""
df_all = C.make_dataset()
tr, va = C.get_train(), C.get_val()
print(f"{len(df_all)} dies, {df_all['lot'].nunique()} lots x {df_all.groupby('lot')['wafer'].nunique().iloc[0]} wafers x "
      f"{df_all.groupby('wafer').size().iloc[0]} dies, FT fail rate {df_all[C.TARGET].mean():.2%}")
print("split:", {k: v for k, v in C.SPLIT.items()})
print(f"train {len(tr)} dies ({tr[C.TARGET].sum()} fails), validation {len(va)} dies ({va[C.TARGET].sum()} fails)")
no_screen = C.score(va[C.TARGET], np.zeros(len(va)), 0.5)
print("no screen on the validation lots:", {k: no_screen[k] for k in ["escapes", "overkill", "cost", "dppm"]})
check("no-screen cost = 20 x fails", no_screen["cost"], 20 * int(va[C.TARGET].sum()))
check("no-screen DPPM = 1e6 x fail rate", no_screen["dppm"], 1e6 * va[C.TARGET].mean(), tol=1e-6)
""")]
LESSON += [md(r"""
## Part 2. Data dictionary
Every column, its unit, its physical meaning and its role. Three roles matter for modelling: **WS test** (allowed features), **nuisance** (allowed, but carry no physics: a model that relies on them is learning the lot or the prober), and the **leak trap** `ft_idd_ma`, measured at final test, which is partly the outcome itself and must never be a feature.
"""), code(r"""
dd = C.data_dictionary_frame()
display(dd)
check("every column of the table is documented", sorted(dd.index) == sorted(df_all.columns), True)
check("22 allowed features (19 WS tests + 3 nuisance)", len(C.FEATURES), 22)
print("summary of the WS tests (train lots):")
display(tr[C.WS_TESTS].describe().T[["mean", "std", "min", "max"]])
""")]
LESSON += [md(r"""
## Part 3. Exploratory data analysis of the shared data
EDA is done on the **train lots** (the validation lots are only for decisions at the end; looking at them now would leak our choices into them). The full table is used only for the lot-level picture, without the labels of the held-out lots.
### 3.1 Fail rate by lot and by wafer: the excursion lot
"""), code(r"""
lot_rate = tr.groupby("lot")[C.TARGET].mean()
wafer_rate = tr.groupby("wafer")[C.TARGET].mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
axes[0].bar(lot_rate.index, 100 * lot_rate.values, color=["#D55E00" if l == C.EXCURSION_LOT else "#0072B2" for l in lot_rate.index])
axes[0].set(title="FT fail rate by train lot", ylabel="fail rate (%)")
axes[1].bar(range(len(wafer_rate)), 100 * wafer_rate.values, color="#0072B2")
axes[1].set(title="FT fail rate by wafer (60 train wafers)", xlabel="wafer (lot order)", ylabel="fail rate (%)")
plt.tight_layout(); plt.show()
exc = lot_rate.idxmax()
print(f"highest lot: {exc} at {lot_rate.max():.2%} vs median lot {lot_rate.median():.2%}")
shift = tr.groupby("lot")[["ileak_vdd_na", "vth_n_mv"]].median()
display(shift.loc[[exc, "L05", "L07"]])
check("the excursion lot is L06", exc, C.EXCURSION_LOT)
"""), md(r"""
**Reading the result.** L06 fails about 3-4 times more often than the other lots and its leakage and NMOS threshold are shifted: a **process excursion**. Questions a test engineer must answer: keep it in training (the model learns what an excursion looks like, but the lot dominates the fails) or not? The capstone keeps it in the train lots, and every capstone reports its per-lot CV metrics so the excursion fold is visible. The lot-to-lot spread among the normal lots (1.0-1.8 %) is the hidden lot effect, which no WS test explains.
### 3.2 Wafer maps: edge ring and local blobs
"""), code(r"""
def wafer_grid(frame, col):
    G = np.full((21, 21), np.nan)
    G[frame["y"].to_numpy() + 10, frame["x"].to_numpy() + 10] = frame[col].to_numpy()
    return G
stack = tr.groupby(["x", "y"])[C.TARGET].mean().reset_index()
blob_wafer = tr.groupby("wafer")[C.TARGET].sum().idxmax()
w = tr[tr["wafer"] == blob_wafer].reset_index(drop=True)
nb = C.neighbour_features(w, ["ileak_io_na"])
w["log_ileak_io"] = np.log10(w["ileak_io_na"])
w["log_ileak_io_nb"] = nb["ileak_io_na_nb"]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, (G, title, cmap) in zip(axes, [(wafer_grid(stack, C.TARGET), "fail rate per die position (60 wafers)", "viridis"),
                                       (wafer_grid(w, C.TARGET), f"FT fails on {blob_wafer}", "Reds"),
                                       (wafer_grid(w, "log_ileak_io"), "log10 ileak_io (one die)", "magma"),
                                       (wafer_grid(w, "log_ileak_io_nb"), "mean of the 8 neighbours", "magma")]):
    im = ax.imshow(G, origin="lower", cmap=cmap); ax.set(title=title, xticks=[], yticks=[]); plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout(); plt.show()
r = np.sqrt(tr["x"] ** 2 + tr["y"] ** 2) / 10
edge_ratio = tr.loc[r > 0.92, C.TARGET].mean() / tr.loc[r <= 0.92, C.TARGET].mean()
print(f"edge-ring fail rate / centre fail rate = {edge_ratio:.2f}")
check("the edge ring fails more often", bool(edge_ratio > 1.3), True)
"""), md(r"""
**Reading the maps.** The stacked map shows a brighter **edge ring** (a radial process effect: thinner films and worse contacts at the edge). The single wafer shows a **local blob** of fails (a particle or scratch). The leakage of one die barely shows the blob (its noise is larger than the blob effect), but the **mean of its 8 neighbours** does: that is the signal kNN-style and GNN-style features (m13, m39, m49, m51) can use. `C.neighbour_features` builds it from WS readings only, so it is not leakage.
### 3.3 Correlated twins
"""), code(r"""
Xlog = tr[C.FEATURES].copy()
for c in C.LOG_FEATURES:
    Xlog[c] = np.log10(Xlog[c])
R = Xlog.corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(R))); ax.set_xticklabels(R.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(R))); ax.set_yticklabels(R.columns, fontsize=7)
plt.colorbar(im, ax=ax, shrink=0.8); ax.set_title("correlation of the features (log10 of the leakages)")
plt.tight_layout(); plt.show()
pairs = sorted(tuple(sorted((a, b))) for i, a in enumerate(R.columns) for b in R.columns[i + 1:] if abs(R.loc[a, b]) > 0.9)
print("pairs with |r| > 0.9:", pairs)
check("the twins found are exactly C.TWINS", pairs, sorted(tuple(sorted(t)) for t in C.TWINS))
"""), md(r"""
**Why twins matter.** Two readings of almost the same physical quantity (vref before and after trim read-back; supply- and IO-pin leakage; oscillator and ring oscillator). For a linear model they make the coefficients unstable (m08: ridge shares the weight); for trees they split the importance between the twins (m43: SHAP of one twin is halved); for kNN and SVMs they count the same direction twice in the distance. Keep both only if the model handles it; otherwise keep one, or average them.
### 3.4 The leak-trap column and the single-column scan
"""), code(r"""
def scan(frame, cols):
    out = {}
    for c in cols:
        v = frame[c].fillna(frame[c].median())
        a = roc_auc_score(frame[C.TARGET], v)
        out[c] = max(a, 1 - a)
    return pd.Series(out).sort_values(ascending=False)
auc_scan = scan(tr, C.FEATURES + C.LEAK_COLUMNS)
display(auc_scan.round(3).to_frame("single-column AUC").head(8))
lot_cv = C.LotGroupKFold(5)
lr_pipe = lambda cols: make_pipeline(C.make_preprocessor(cols), LogisticRegression(max_iter=3000))
lr_pipe_c = lambda cols, Cc: make_pipeline(C.make_preprocessor(cols), LogisticRegression(C=Cc, max_iter=3000))
ap_ok = cross_val_score(lr_pipe(C.FEATURES), tr[C.FEATURES], tr[C.TARGET], groups=tr["lot"], cv=lot_cv, scoring="average_precision").mean()
ap_leak = cross_val_score(lr_pipe(C.FEATURES + C.LEAK_COLUMNS), tr[C.FEATURES + C.LEAK_COLUMNS], tr[C.TARGET], groups=tr["lot"],
                          cv=lot_cv, scoring="average_precision").mean()
print(f"lot-CV AP of logistic regression: WS features {ap_ok:.3f}, with ft_idd_ma {ap_leak:.3f}")
check("the scan flags exactly the leak-trap column", list(auc_scan[auc_scan > 0.95].index), C.LEAK_COLUMNS)
check("the leak inflates the AP enormously", bool(ap_leak > ap_ok + 0.3), True)
"""), md(r"""
**Why it must be dropped.** `ft_idd_ma` is the supply current measured **at final test**; FT fails are partly defined by it, so it scores AP ~0.9. But the screen decides at wafer sort, before FT exists: in production the column is empty. A model trained with it would look excellent in every validation and screen nothing. Every single WS test alone is weak (AUC 0.5-0.6): the signal is in **combinations** (interactions, a ring-shaped boundary in the threshold voltages, the spatial neighbourhood), which is why the capstone needs several model families.
### 3.5 Missing values and outliers
"""), code(r"""
miss = tr[C.FEATURES].isna().mean().loc[lambda s: s > 0]
print("share missing:", miss.round(4).to_dict())
edge_miss = tr.loc[r > 0.9, "gain_db"].isna().mean(); centre_miss = tr.loc[r <= 0.9, "gain_db"].isna().mean()
print(f"gain_db missing at the edge {edge_miss:.2%} vs centre {centre_miss:.2%} (not at random: missing where the probe lifts)")
med = tr["rcont_ohm"].median()
print(f"rcont_ohm: median {med:.3f} ohm, max {tr['rcont_ohm'].max():.1f} ohm, glitches > 5 x median: {(tr['rcont_ohm'] > 5 * med).sum()}")
check("three columns have missing values", sorted(miss.index), ["gain_db", "inl_lsb", "psrr_db"])
check("gain_db is missing more at the edge", bool(edge_miss > 3 * centre_miss), True)
""")]
LESSON += [md(r"""
## Part 4. The data-preparation pipeline (always inside the CV)
`C.make_preprocessor(features)` is an sklearn `Pipeline`; put the model after it, and the whole thing is refitted inside every training fold (m41 Part 7.2):
| Step | What | Why | Fitted on |
|---|---|---|---|
| `log` | $\log_{10}$ of `ileak_vdd_na`, `ileak_io_na` | leakage is log-normal; on the log scale it is symmetric and a linear model sees a linear effect | nothing to fit |
| `impute` | median of the training fold, plus a 0/1 "was missing" column per column with NaN | the median is robust to glitches; the flag lets a model learn that missingness itself carries information (gain at the edge) | training fold |
| `clip` | `RobustClipper(k=5)`: clip to median $\pm 5\times1.4826\,$MAD | contact glitches (x5-x40) would dominate a mean, a variance and a distance; 1.4826 MAD is a robust sd, 5 sd keeps genuine tails | training fold |
| `scale` | `StandardScaler` (optional, `scale=False` for trees) | logistic, SVM, kNN and neural nets need comparable units; trees do not | training fold |
**Recommended:** `clip_k=5` (lower clips real tails, higher lets glitches through), median imputation with indicators (mean imputation is pulled by outliers), scaling on for every distance- or gradient-based model.
"""), code(r"""
pre = C.make_preprocessor(C.FEATURES).fit(tr[C.FEATURES])
Z = pre.transform(tr[C.FEATURES])
print("output columns:", Z.shape[1], "= 22 features + 3 missing indicators | NaN left:", int(np.isnan(Z).sum()))
k_rc = C.FEATURES.index("rcont_ohm")
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
axes[0].hist(tr["rcont_ohm"], bins=200, color="#0072B2"); axes[0].set(yscale="log", title="rcont_ohm raw", xlabel="ohm")
axes[1].hist(Z[:, k_rc], bins=80, color="#009E73"); axes[1].set(yscale="log", title="after clip + scale", xlabel="z")
plt.tight_layout(); plt.show()
check("no NaN after the pipeline", int(np.isnan(Z).sum()), 0)
check("the glitches are clipped to within 6 sd", bool(np.abs(Z[:, k_rc]).max() < 6), True)
""")]
LESSON += [md(r"""
## Part 5. The validation scheme and why
1. **Frozen lot split** (`C.SPLIT`): lots L01-L10 train, L11-L13 validation, L14-L16 test. Lots are in time order, so the validation and test lots are the *future* of the training lots, exactly like deployment (m41 4.3). The split is by lot because a screen is used on **new lots** (m41 4.2).
2. **Tuning** with `C.LotGroupKFold(5)` on the train lots only: each fold holds out 2 whole lots. Random folds would let a model learn each lot's fingerprint (the chuck temperature is constant per lot) and overstate the score.
3. **Threshold** chosen on the validation lots with `C.choose_threshold` (minimum cost), then everything is reported there with `C.score`. With 1.5 % fails, AUC hides the rare class; **AP** (area under the precision-recall curve, m42) is the main ranking metric, cost and DPPM the decision metrics.
4. **Test lots** are scored once, in m52, after every model is frozen: `C.get_test()` raises unless `allow_test=True` and logs who asked.
The demonstration: a flexible model (histogram gradient boosting) with the lot fingerprint `chuck_temp_c`, scored with random folds and with lot folds.
"""), code(r"""
hgb = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, random_state=0)
Xtr, ytr, gtr = tr[C.FEATURES], tr[C.TARGET], tr["lot"]
ap_rand = cross_val_score(hgb(), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="average_precision")
ap_lot = cross_val_score(hgb(), Xtr, ytr, groups=gtr, cv=C.LotGroupKFold(5), scoring="average_precision")
splits = C.lot_cv_splits(tr)
C.assert_lot_grouped(splits, gtr)
print("lots held out per fold:", [sorted(set(gtr.to_numpy()[te])) for _, te in splits])
print(f"AP random folds {ap_rand.mean():.3f} +- {ap_rand.std():.3f} | lot folds {ap_lot.mean():.3f} +- {ap_lot.std():.3f}")
check("5 lot folds, 2 lots each", [len(set(gtr.to_numpy()[te])) for _, te in splits], [2] * 5)
check("random folds look better than lot folds", bool(ap_rand.mean() > ap_lot.mean()), True)
try:
    C.get_test()
    guarded = False
except PermissionError as e:
    guarded = True
    print("get_test() without permission:", e)
check("the test lots are guarded", guarded, True)
"""), md(r"""
The lot folds also vary much more (the fold with the excursion lot L06 is easy, the others hard): report the spread, not only the mean.
""")]
LESSON += [md(r"""
## Part 6. Baselines (saved to the registry)
Every capstone must beat these on the validation lots.
### 6.1 No screen
Ship everything: AUC 0.5 by definition, cost $= 20\times$ fails, DPPM = the fail rate in ppm.
### 6.2 The best single-parameter limit
What a test engineer does first: one WS test, one limit. For each feature, a one-feature logistic regression (log and impute as in the pipeline) is scored with lot-CV AP on the train lots; the best feature is fitted on all train lots, its limit chosen on the validation lots by cost. A one-feature logistic is monotone, so "reject when $p \ge t$" is exactly a limit on the raw test.
"""), code(r"""
def one_feature_ap(c):
    return cross_val_score(lr_pipe([c]), tr[[c]], ytr, groups=gtr, cv=C.LotGroupKFold(5), scoring="average_precision").mean()
single_ap = pd.Series({c: one_feature_ap(c) for c in C.WS_TESTS}).sort_values(ascending=False)
display(single_ap.round(4).head(6).to_frame("lot-CV AP"))
best = single_ap.index[0]
m_single = lr_pipe([best]).fit(tr[[best]], ytr)
p_single = m_single.predict_proba(va[[best]])[:, 1]
t_single = C.choose_threshold(va[C.TARGET], p_single)
s_single = C.score(va[C.TARGET], p_single, t_single)
rej = p_single >= t_single
coef = m_single[-1].coef_[0][0]
limit = va.loc[rej, best].min() if coef > 0 else va.loc[rej, best].max()
print(f"best single test: {best}; reject when {best} {'>=' if coef > 0 else '<='} {limit:.4g} {C.DATA_DICTIONARY[best][0]}")
print({k: round(v, 4) if isinstance(v, float) else v for k, v in s_single.items()})
check("the single limit costs no more than no screen", bool(s_single["cost"] <= no_screen["cost"]), True)
"""), md(r"""
### 6.3 Logistic regression on the top parameters
The "top parameters" are the first $k$ WS tests of the single-test ranking of 6.2 (that ranking used only the train lots and lot-CV, so choosing from it is honest for the validation lots; a selection by the labels of *all* train dies would have to be repeated inside each fold, m41 7.4). The pipeline: `make_preprocessor(top k)` -> `LogisticRegression(C)`. Hyperparameters, in plain words:
| Parameter | Plain words | Grid | Recommended and why |
|---|---|---|---|
| `k` | how many of the ranked WS tests the model may use | 2, 4, 8, 19 | the lot-CV picks it; fewer columns = more stable, more = can use weak signals |
| `C` | inverse L2 penalty: small C shrinks the coefficients (m08) | 0.01, 0.1, 1 | 0.1-1: twins make the unpenalised fit unstable |
| `class_weight` | up-weights the rare fails | None | the threshold is tuned by cost afterwards, so re-weighting is not needed (m42) |
| `max_iter` | optimiser steps | 3000 | enough to converge on scaled data |
"""), code(r"""
rows = []
for k in [2, 4, 8, 19]:
    cols = list(single_ap.index[:k])
    for Cc in [0.01, 0.1, 1.0]:
        ap = cross_val_score(lr_pipe_c(cols, Cc), tr[cols], ytr, groups=gtr, cv=C.LotGroupKFold(5), scoring="average_precision").mean()
        rows.append({"k": k, "C": Cc, "lot-CV AP": ap})
grid = pd.DataFrame(rows)
display(grid.pivot(index="k", columns="C", values="lot-CV AP").round(4))
bestrow = grid.loc[grid["lot-CV AP"].idxmax()]
k_best, C_best = int(bestrow["k"]), float(bestrow["C"])
top_cols = list(single_ap.index[:k_best])
m_lr = lr_pipe_c(top_cols, C_best).fit(tr[top_cols], ytr)
p_lr = m_lr.predict_proba(va[top_cols])[:, 1]
t_lr = C.choose_threshold(va[C.TARGET], p_lr)
s_lr = C.score(va[C.TARGET], p_lr, t_lr)
print(f"best: k={k_best}, C={C_best}, columns {top_cols}")
print({k: round(v, 4) if isinstance(v, float) else v for k, v in s_lr.items()})
print(f"validation AP: single limit {s_single['ap']:.3f}, logistic top-k {s_lr['ap']:.3f}")
check("logistic costs less than no screen", bool(s_lr["cost"] < no_screen["cost"]), True)
check("logistic AP is far above chance (the fail rate)", bool(s_lr["ap"] > 3 * va[C.TARGET].mean()), True)
"""), md(r"""
### 6.4 The baseline table and the registry
"""), code(r"""
base = pd.DataFrame([no_screen, s_single, s_lr], index=["no screen", f"single limit ({best})", "logistic top-k"])
display(base[["auc", "ap", "capture", "overkill", "escapes", "cost", "dppm", "reject_rate"]].round(4))
paths = [C.save_result("m46_capstone_problem_data", "no screen", no_screen, np.zeros(len(va))),
         C.save_result("m46_capstone_problem_data", "single limit", s_single, p_single,
                       extra={"feature": best, "limit": float(limit), "direction": ">=" if coef > 0 else "<="}),
         C.save_result("m46_capstone_problem_data", "logistic top-k", s_lr, p_lr,
                       extra={"columns": top_cols, "k": k_best, "C": C_best, "cv_ap": float(bestrow["lot-CV AP"])})]
print("saved:", [p.name for p in paths])
reg = C.load_results()
display(reg[reg["module_id"] == "m46_capstone_problem_data"][["model_name", "ap", "cost", "dppm"]])
check("three baselines in the registry", int((reg["module_id"] == "m46_capstone_problem_data").sum()), 3)
print(f"DPPM target {C.DPPM_TARGET}: logistic reaches {s_lr['dppm']:.0f} DPPM -> "
      f"{'met' if s_lr['dppm'] <= C.DPPM_TARGET else 'NOT met: the capstones must do better'}")
"""), md(r"""
**Reading the result.** The best single test is a threshold voltage: fails sit far out in *either* direction of the $v_{th,n}$-$v_{th,p}$ plane (a ring), and a single high limit catches one side of it. Logistic regression on the top parameters adds the linear signals (Idd, bandgap, PSRR) and lowers the cost, yet its AP is not much better than (and may even fall below) the single limit: a linear score cannot draw a ring, cannot see the leakage-AND-contact interaction and cannot see the spatial blobs. Both stay far from the DPPM target. That gap is the capstone: m47 (linear and probabilistic, with feature engineering), m48 (trees and boosting), m49 (SVM and kNN with neighbour features), m50 (unsupervised/anomaly), m51 (deep learning), and m52 compares them on the test lots.
## Part 7. The capstone rules (checked by the graders of m47-m52)
| Rule | How it is checked |
|---|---|
| No test-lot use before m52 | `C.get_test` raises without `allow_test=True`; every access is logged in `results/test_access.log`; `C.assert_no_test_lots` on every frame you fit on |
| CV grouped by lot | `C.assert_lot_grouped(splits, lots)` on your splits; use `C.LotGroupKFold` |
| Threshold from the validation lots only | your saved `threshold` must equal `C.choose_threshold(y_val, p_val)` |
| Leak trap dropped | `ft_idd_ma` must not be in your feature list |
| Quality bar | validation AP above the best m46 baseline (`load_results()`), cost below no screen |
Now open `assignment.ipynb`.
""")]
SETUP_ASSIGN = SETUP + r"""
tr, va = C.get_train(), C.get_val()
print(tr.shape, va.shape)
"""
TASKS = [
    (r"""**Task 1 (the problem in numbers).** Store `n_train` = number of train dies, `rate_train` = FT fail rate of the train lots, and `cost_no_screen` = the validation cost of shipping everything (use `C.score` with all-zero scores and threshold 0.5).""",
     "n_train = None  # YOUR CODE HERE\nrate_train = None\ncost_no_screen = None",
     "n_train = len(tr)\nrate_train = tr[C.TARGET].mean()\ncost_no_screen = C.score(va[C.TARGET], np.zeros(len(va)), 0.5)['cost']",
     r"""check("T1 n_train", n_train, 19020)
check("T1 rate_train", rate_train, float(C.get_train()[C.TARGET].mean()), tol=1e-9)
check("T1 cost_no_screen = 20 x validation fails", cost_no_screen, 20 * int(va[C.TARGET].sum()))"""),
    (r"""**Task 2 (cost and DPPM from scratch).** Write `screen_cost(y, p, t)` returning `(cost, dppm)`: reject when `p >= t`; cost $= 20\,n_{esc} + n_{ovk}$; DPPM $= 10^6\,n_{esc}/n_{shipped}$ (0 if nothing is shipped).""",
     "def screen_cost(y, p, t):\n    # YOUR CODE HERE\n    raise NotImplementedError",
     "def screen_cost(y, p, t):\n    y, p = np.asarray(y), np.asarray(p)\n    rej = p >= t\n    esc = int(np.sum(~rej & (y == 1)))\n    ovk = int(np.sum(rej & (y == 0)))\n    ship = int(np.sum(~rej))\n    return 20 * esc + ovk, (1e6 * esc / ship if ship else 0.0)",
     r"""_y = np.array([1, 0, 0, 1, 0, 0]); _p = np.array([0.9, 0.7, 0.1, 0.2, 0.3, 0.05])
check("T2 toy cost", screen_cost(_y, _p, 0.5)[0], 21)
check("T2 toy dppm", screen_cost(_y, _p, 0.5)[1], 1e6 / 4, tol=1e-6)
_r = np.random.default_rng(0).random(len(va))
_s = C.score(va[C.TARGET], _r, 0.9)
check("T2 matches C.score on the validation lots", screen_cost(va[C.TARGET], _r, 0.9), (_s["cost"], _s["dppm"]), tol=1e-6)"""),
    (r"""**Task 3 (the excursion lot).** Store `exc_lot` = the train lot with the highest FT fail rate and `exc_ratio` = its fail rate divided by the median lot fail rate of the train lots.""",
     "exc_lot = None  # YOUR CODE HERE\nexc_ratio = None",
     "_lr = tr.groupby('lot')[C.TARGET].mean()\nexc_lot = _lr.idxmax()\nexc_ratio = _lr.max() / _lr.median()",
     r"""_lr2 = C.get_train().groupby("lot")[C.TARGET].mean()
check("T3 exc_lot", exc_lot, C.EXCURSION_LOT)
check("T3 exc_ratio", exc_ratio, float(_lr2.max() / _lr2.median()), tol=1e-9)"""),
    (r"""**Task 4 (correlated twins).** On the train lots, with `log10` applied to the columns in `C.LOG_FEATURES`, store `twins` = sorted list of sorted name tuples of every feature pair in `C.FEATURES` with $|r| > 0.9$ (Pearson).""",
     "twins = None  # YOUR CODE HERE",
     "_X = tr[C.FEATURES].copy()\nfor _c in C.LOG_FEATURES:\n    _X[_c] = np.log10(_X[_c])\n_R = _X.corr()\ntwins = sorted(tuple(sorted((a, b))) for i, a in enumerate(_R.columns) for b in _R.columns[i + 1:] if abs(_R.loc[a, b]) > 0.9)",
     r"""check("T4 twins", twins, sorted(tuple(sorted(t)) for t in C.TWINS))"""),
    (r"""**Task 5 (leak scan).** Write `leak_scan(frame, cols, limit)` returning the columns (in the order of `cols`) whose single-column AUC $\max(\text{AUC}, 1-\text{AUC})$ against `C.TARGET` is above `limit`, after filling NaN with the column median. Store `suspects = leak_scan(tr, C.FEATURES + C.LEAK_COLUMNS, 0.95)`.""",
     "def leak_scan(frame, cols, limit):\n    # YOUR CODE HERE\n    raise NotImplementedError\n\n\nsuspects = None",
     "def leak_scan(frame, cols, limit):\n    out = []\n    for c in cols:\n        a = roc_auc_score(frame[C.TARGET], frame[c].fillna(frame[c].median()))\n        if max(a, 1 - a) > limit:\n            out.append(c)\n    return out\n\n\nsuspects = leak_scan(tr, C.FEATURES + C.LEAK_COLUMNS, 0.95)",
     r"""check("T5 suspects", suspects, C.LEAK_COLUMNS)
_t = pd.DataFrame({"a": [0., 1, 2, 3], "b": [3., 2, 1, 0], C.TARGET: [0, 0, 1, 1]})
check("T5 a perfect negative column is flagged too", leak_scan(_t, ["a", "b"], 0.95), ["a", "b"])"""),
    (r"""**Task 6 (edge ring).** With radius $r = \sqrt{x^2+y^2}/10$, store `edge_ratio` = train fail rate of dies with $r > 0.92$ divided by the fail rate of dies with $r \le 0.92$.""",
     "edge_ratio = None  # YOUR CODE HERE",
     "_r = np.sqrt(tr['x'] ** 2 + tr['y'] ** 2) / 10\nedge_ratio = tr.loc[_r > 0.92, C.TARGET].mean() / tr.loc[_r <= 0.92, C.TARGET].mean()",
     r"""_t = C.get_train(); _rr = np.sqrt(_t["x"] ** 2 + _t["y"] ** 2) / 10
check("T6 edge_ratio", edge_ratio, float(_t.loc[_rr > 0.92, C.TARGET].mean() / _t.loc[_rr <= 0.92, C.TARGET].mean()), tol=1e-9)
check("T6 the edge fails more", bool(edge_ratio > 1), True)"""),
    (r"""**Task 7 (lot-grouped CV).** Store `splits = C.lot_cv_splits(tr, 5)` and `lots_per_fold` = list with the number of distinct lots in each test fold. Then call `C.assert_lot_grouped(splits, tr["lot"])` (it raises if a lot is in both parts).""",
     "splits = None  # YOUR CODE HERE\nlots_per_fold = None",
     "splits = C.lot_cv_splits(tr, 5)\nlots_per_fold = [len(set(tr['lot'].to_numpy()[te])) for _, te in splits]\nC.assert_lot_grouped(splits, tr['lot'])",
     r"""check("T7 lots_per_fold", lots_per_fold, [2, 2, 2, 2, 2])
check("T7 every train die is tested once", sorted(np.concatenate([te for _, te in splits]).tolist()) == list(range(len(tr))), True)"""),
    (r"""**Task 8 (the test lots are off limits).** Store `blocked = True` if `C.get_test()` (no arguments) raises a `PermissionError`, else `False`. Do not pass `allow_test`.""",
     "blocked = None  # YOUR CODE HERE",
     "try:\n    C.get_test()\n    blocked = False\nexcept PermissionError:\n    blocked = True",
     r"""check("T8 blocked", blocked, True)"""),
    (r"""**Task 9 (median imputation inside the fold).** For the first split of Task 7, store `med_fold` = median of `psrr_db` on the training part of that fold (NaN ignored), and `med_all` = the median on all train dies. The imputer must use `med_fold`, not `med_all`.""",
     "med_fold = None  # YOUR CODE HERE\nmed_all = None",
     "med_fold = tr['psrr_db'].iloc[splits[0][0]].median()\nmed_all = tr['psrr_db'].median()",
     r"""_tr0 = C.lot_cv_splits(C.get_train(), 5)[0][0]
check("T9 med_fold", med_fold, float(np.nanmedian(C.get_train()["psrr_db"].to_numpy()[_tr0])), tol=1e-9)
_imp = C.make_preprocessor(["psrr_db"]).fit(tr[["psrr_db"]].iloc[_tr0])
check("T9 the pipeline imputer learned med_fold", float(_imp["impute"].statistics_[0]), med_fold, tol=1e-9)"""),
    (r"""**Task 10 (the logistic baseline).** Fit `model = make_pipeline(C.make_preprocessor(C.FEATURES), LogisticRegression(C=0.1, max_iter=3000))` on the train lots, predict `p_val` on the validation lots, choose `t_val = C.choose_threshold(va[C.TARGET], p_val)` and store `metrics = C.score(va[C.TARGET], p_val, t_val)`.""",
     "model = None  # YOUR CODE HERE\np_val = None\nt_val = None\nmetrics = None",
     "model = make_pipeline(C.make_preprocessor(C.FEATURES), LogisticRegression(C=0.1, max_iter=3000)).fit(tr[C.FEATURES], tr[C.TARGET])\np_val = model.predict_proba(va[C.FEATURES])[:, 1]\nt_val = C.choose_threshold(va[C.TARGET], p_val)\nmetrics = C.score(va[C.TARGET], p_val, t_val)",
     r"""_m = make_pipeline(C.make_preprocessor(C.FEATURES), LogisticRegression(C=0.1, max_iter=3000)).fit(tr[C.FEATURES], tr[C.TARGET])
_p = _m.predict_proba(va[C.FEATURES])[:, 1]
check_array("T10 p_val", p_val, _p, tol=1e-6)
check("T10 threshold chosen on the validation lots", t_val, C.choose_threshold(va[C.TARGET], _p), tol=1e-9)
check("T10 AP above the fail rate (better than chance)", bool(metrics["ap"] > va[C.TARGET].mean()), True)
check("T10 cost below no screen", bool(metrics["cost"] < 20 * int(va[C.TARGET].sum())), True)"""),
    (r"""**Task 11 (interpretation).** Answer `True` / `False`:
- `use_ft_idd`: may `ft_idd_ma` be a feature of the WS screen?
- `random_folds_ok`: are random die folds an honest CV for this screen?
- `threshold_on_val`: is the threshold chosen on the validation lots?
- `ap_main_metric`: with 1.5 % fails, is AP more informative than accuracy?
- `neighbours_leak`: is the mean of a die's 8 neighbours' WS leakage target leakage?""",
     "use_ft_idd = None  # YOUR CODE HERE\nrandom_folds_ok = None\nthreshold_on_val = None\nap_main_metric = None\nneighbours_leak = None",
     "use_ft_idd = False\nrandom_folds_ok = False\nthreshold_on_val = True\nap_main_metric = True\nneighbours_leak = False",
     r"""check("T11 use_ft_idd", use_ft_idd, False)
check("T11 random_folds_ok", random_folds_ok, False)
check("T11 threshold_on_val", threshold_on_val, True)
check("T11 ap_main_metric", ap_main_metric, True)
check("T11 neighbours_leak", neighbours_leak, False)"""),
]
def build(kind: str):
    head = (f"# m46 Capstone: problem framing & test data ({kind})\n\n"
            "Data: the shared capstone problem of `dslearn/capstone.py`: `C.get_train()` (lots L01-L10, 19 020 dies) and "
            "`C.get_val()` (lots L11-L13). The test lots stay untouched. Write your code in the cells marked "
            "`# YOUR CODE HERE`, then run the check cell below it. Tasks build on each other: run them in order.")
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
