"""Generate the m52 capstone (compare the families and report): pre-registration, refit, notebooks.
Run (inside the ds_learning env, GPU visible for the m51 MLP refit):
    . scripts/env/activate_cuda.sh
    python scripts/make_m52.py            # notebooks only (runs the refit first if the assets are missing)
    python scripts/make_m52.py --refit    # redo the pre-registration + refit + the ONE scoring of the test lots
The refit step, in this order (the order is the point of the module):
    1. load_results() -> pick_finalists (validation only) -> write results/m52_preregistration.json (frozen thresholds)
    2. refit every finalist on the train lots exactly as its module did; check refit validation AP = registry AP
       (within 0.005); abort before any test access if a check fails
    3. C.get_test(allow_test=True, caller="m52_capstone_comparison_report") once; score the frozen models
    4. save assets/m52_assets.npz (validation + test scores, test ids) and assets/m52_refit.json
Idempotent: overwrites the notebooks and (with --refit) the assets. The pre-registration file is kept in the module
folder (results/), not in the shared registry directory, because load_results() reads every *.json there as a model.
"""
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import nbformat  # noqa: E402
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook  # noqa: E402
OUT = ROOT / "modules" / "b7_capstones" / "m52_capstone_comparison_report"
ASSETS, PREREG_DIR = OUT / "assets", OUT / "results"
KERNEL = {"kernelspec": {"name": "ds_learning", "display_name": "Python (ds_learning)", "language": "python"}}
AP_TOL = 0.005
def md(text: str):
    return new_markdown_cell(text.strip("\n"))
def code(text: str):
    return new_code_cell(text.strip("\n"))
def refit() -> None:
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import average_precision_score
    from dslearn import capstone as C
    from dslearn import report_m52 as R
    gpus = tf.config.list_physical_devices("GPU")
    print("GPUs:", gpus)
    if not gpus:
        raise SystemExit("no GPU visible: source scripts/env/activate_cuda.sh (the m51 refit is GPU-first, no CPU fallback)")
    tf.config.experimental.enable_tensor_float_32_execution(False)
    t_all = time.time()
    # 1. pre-registration from the validation lots only
    reg = C.load_results(with_predictions=True)
    fin = R.pick_finalists(reg)
    vp = {R.key_of(r.module_id, r.model_name): r.val_predictions for r in reg.itertuples()}
    pre = R.preregistration(fin, vp, dt.datetime.now().isoformat(timespec="seconds"))
    PREREG_DIR.mkdir(parents=True, exist_ok=True)
    (PREREG_DIR / "m52_preregistration.json").write_text(json.dumps(pre, indent=1), encoding="utf-8")
    print("pre-registered:", [f["key"] for f in pre["finalists"]], flush=True)
    # 2. refit on the train lots, check the validation scores against the registry
    tr, va = C.get_train(), C.get_val()
    C.assert_no_test_lots(tr)
    C.assert_no_test_lots(va)
    yv = va[C.TARGET].to_numpy()
    extra = {R.key_of(r.module_id, r.model_name): r.extra for r in reg.itertuples()}
    out, info = {}, {}
    models = {}
    for f in pre["finalists"]:
        t0 = time.time()
        k = f["key"]
        models[k] = R.REFIT[f["model_name"]](tr, extra[k])
        p_val = models[k](va)
        ap_ref = f["val"]["ap"]
        ap_new = float(average_precision_score(yv, p_val)) if p_val.std() > 0 else float(yv.mean())
        if f["model_name"] == "no screen":
            ap_new = ap_ref = float(C.score(yv, p_val, 0.5)["ap"] or 0)
        ok = abs(ap_new - ap_ref) <= AP_TOL
        info[k] = {"val_ap_registry": ap_ref, "val_ap_refit": ap_new, "ok": bool(ok),
                   "max_abs_diff_vs_registry": float(np.max(np.abs(p_val - vp[k]))), "seconds": round(time.time() - t0, 1)}
        print(k, info[k], flush=True)
        out[k] = {"val": p_val}
        if not ok:
            raise SystemExit(f"refit of {k} does not reproduce the registry (AP {ap_new:.4f} vs {ap_ref:.4f}): no test access")
    # 3. the one scoring of the test lots
    te = C.get_test(allow_test=True, caller=R.MID)
    t1 = time.time()
    for f in pre["finalists"]:
        k = f["key"]
        out[k]["test"] = models[k](te)
        print(f"{k}: test scored ({time.time() - t1:.0f} s)", flush=True)
    keys = [f["key"] for f in pre["finalists"]]
    ASSETS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ASSETS / "m52_assets.npz", keys=np.array(keys),
                        P_val=np.array([out[k]["val"] for k in keys]), P_test=np.array([out[k]["test"] for k in keys]),
                        test_die_id=te["die_id"].to_numpy().astype(str), val_die_id=va["die_id"].to_numpy().astype(str))
    summ = {"checks": info, "device": str(gpus[0].name), "tf": tf.__version__, "seconds": round(time.time() - t_all, 1),
            "test_scored_at": dt.datetime.now().isoformat(timespec="seconds"), "ap_tol": AP_TOL,
            "note": "the same fitted models scored the validation lots (checked) and then the test lots once"}
    (ASSETS / "m52_refit.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("refit done in", summ["seconds"], "s")
SETUP = r'''
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss
from dslearn import capstone as C
from dslearn import report_m52 as R
from dslearn.grader import check, check_array, check_function, set_module
from dslearn.plotting import use_style
MID = R.MID
set_module(MID)
use_style()
warnings.filterwarnings("ignore")
pd.set_option("display.precision", 4)
pd.set_option("display.width", 200)
HERE = C.REPO_ROOT / "modules" / "b7_capstones" / MID
PRE = json.loads((HERE / "results" / "m52_preregistration.json").read_text(encoding="utf-8"))
REFIT = json.loads((HERE / "assets" / "m52_refit.json").read_text(encoding="utf-8"))
_A = np.load(HERE / "assets" / "m52_assets.npz")
KEYS = [f["key"] for f in PRE["finalists"]]
assert list(_A["keys"]) == KEYS, "assets and pre-registration disagree"
T = {f["key"]: f["threshold"] for f in PRE["finalists"]}          # frozen thresholds (chosen on L11-L13)
PV, PT = dict(zip(KEYS, _A["P_val"])), dict(zip(KEYS, _A["P_test"]))
ML = [k for k in KEYS if not k.startswith("m46")]                   # the five family finalists
VAL_COST = {f["key"]: f["val"]["cost"] for f in PRE["finalists"]}
TOP = sorted(ML, key=lambda k: VAL_COST[k])[:2]                       # the two pre-registered leaders
K47 = next(k for k in KEYS if k.startswith("m47"))
va = C.get_val()
yv = va[C.TARGET].to_numpy()
COLORS = dict(zip(KEYS, ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#999999", "#000000", "#56B4E9"]))
'''
LESSON = [md(r"""
# m52 Capstone: compare the families and report (lesson)
**The capstone question (m46):** using only the wafer-sort readings of a die, which dies should be rejected at WS so that the cost $20\,n_{esc} + n_{ovk}$ on **new lots** is as low as possible, with DPPM below `C.DPPM_TARGET` = 4000?
m47-m51 each built one family on the train lots L01-L10 and chose a threshold on the validation lots L11-L13. This module does what none of them was allowed to do: it opens the three **held-out test lots L14-L16, once**, and reports honestly what it finds.
| Part | Content |
|---|---|
| 1 | Pre-registration: the finalists and their thresholds frozen from the validation lots only (why: m41) |
| 2 | Refit each finalist exactly as its module did, and prove the refit reproduces the registry |
| 3 | The one scoring of the test lots: AUC, AP, cost, DPPM vs target, capture / overkill / escapes |
| 4 | Uncertainty: lot-then-wafer bootstrap intervals |
| 5 | Paired comparisons of the leaders: bootstrap of the cost difference, McNemar on the reject decisions |
| 6 | Calibration on new lots (reliability, Brier, expected calibration error) |
| 7 | Validation -> test degradation per model |
| 8 | Per-lot results |
| 9 | Decision: which screen to deploy, its model card and the monitoring plan (drift, conformal coverage, retraining trigger) |
| 10 | Course wrap-up: which model when (m07-m45), and the same workflow on real ADI WS/FT data |
**The rule of this module.** Only m52 may call `C.get_test(allow_test=True, caller="m52_capstone_comparison_report")`; every access is logged in `results/test_access.log`, and the log must contain m52 entries only. The heavy refits (the m51 GPU ensemble) ran once in `scripts/make_m52.py`, which wrote the pre-registration **before** it read the test lots; this lesson re-checks every step and re-runs the cheap refits live.
**References used in this module**
- Practical Statistics for Data Scientists (Bruce, Bruce & Gedeck) › Chapter 2. Data and Sampling Distributions › The Bootstrap › p.81 (resample the units with replacement, recompute the statistic, read the percentile interval; with multivariate data whole rows, here whole lots and wafers, are the units).
- NIST/SEMATECH e-Handbook of Statistical Methods › 7. Product and Process Comparisons › 7.1.5. What is the relationship between a test and a confidence interval? › p.1999 (a difference is "significant" at level $\alpha$ exactly when the $1-\alpha$ interval of the difference excludes 0: we read the paired cost difference this way).
- Practical Statistics for Data Scientists › Chapter 4. Regression and Prediction › Confidence and Prediction Intervals › p.180-181 (a confidence interval is about a summary such as the mean cost, a prediction interval about one new unit: the conformal sets of Part 9 are per-die prediction sets).
- Not in the course library: McNemar, *Note on the sampling error of the difference between correlated proportions* (Psychometrika 1947); Dietterich, *Approximate statistical tests for comparing supervised classification learning algorithms* (Neural Computation 1998); Gelman & Loken, *The garden of forking paths* (2013); Mitchell et al., *Model cards for model reporting* (FAT* 2019); Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World* (2005) for Mondrian conformal prediction.
"""), md(r"""
## Part 1. Pre-registration: freeze the choice before looking
**Why (m41, the garden of forking paths).** With 8 candidate screens, each with a threshold, a choice of metric and of which lots to show, there are many reasonable-looking analyses. If the test lots are used to make *any* of those choices, the reported test number is the best of many tries: it is biased upwards and no longer predicts the next lots. The cure is the one used in clinical trials: **write down the choice first** (finalists, thresholds, primary metric, comparisons) and only then open the test data, once. Anything decided after the test lots were seen must be labelled as such.
**The selection rule (validation lots only):** for each capstone module m47-m51 the model with the lowest validation cost at its own validation threshold (ties: higher AP), plus the three m46 baselines. That gives one finalist per family:
| Family | Finalist | Earlier modules |
|---|---|---|
| linear / probabilistic (m47) | Bayesian logistic (Laplace) on physics features; the elastic-net and plain-L2 physics logistic are within 20 cost units of it on validation | m08, m09, m10, m26 |
| trees / boosting (m48) | LightGBM + wafer-neighbour means | m15, m16, m17 |
| SVM / kNN (m49) | RBF SVM + Platt calibration | m13, m14, m44 |
| anomaly / hybrid (m50) | XGBoost + label-free anomaly scores | m22, m25, m17 |
| deep learning (m51) | Keras MLP seed ensemble | m31, m32, m40, m44 |
| baselines (m46) | no screen, single limit, logistic top-k | m09 |
The cell re-applies the rule to today's registry, shows the frozen file and checks that it was written before the first test access.
"""), code(r"""
reg = C.load_results(with_predictions=True)
fin_now = R.pick_finalists(reg)
now_keys = [R.key_of(a, b) for a, b in zip(fin_now["module_id"], fin_now["model_name"])]
frozen = pd.DataFrame([{"finalist": f["key"], "family": f["family"], "threshold": f["threshold"],
                        **{f"val_{k}": f["val"][k] for k in ["auc", "ap", "cost", "escapes", "overkill", "dppm"]},
                        "val_sha256": f["val_pred_sha256"]} for f in PRE["finalists"]]).set_index("finalist")
display(frozen.round(4))
print("rule:", PRE["selection_rule"])
print("primary metric:", PRE["primary_metric"], "| comparisons:", PRE["comparisons"])
log = [l.split("\t") for l in (C.results_dir() / "test_access.log").read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"pre-registered at {PRE['created']}; test lots scored at {REFIT['test_scored_at']}; {len(log)} logged test accesses, callers:",
      sorted({l[1] for l in log}))
reg_ap = {R.key_of(a, b): ap for a, b, ap in zip(reg["module_id"], reg["model_name"], reg["ap"])}
check("the rule applied to today's registry gives the same finalists", now_keys, KEYS)
check("the registry validation AP still matches the frozen file (0.005)",
      bool(all(abs(reg_ap[f["key"]] - f["val"]["ap"]) < 0.005 for f in PRE["finalists"])), True)
check("the pre-registration was written before the test lots were scored", PRE["created"] <= REFIT["test_scored_at"], True)
check("every logged test access is by m52", all(l[1] == MID for l in log), True)
"""), md(r"""
**Reading the result.** The file fixes 8 screens and 8 thresholds. It also fixes *what we will compare*: test cost at the frozen threshold as the primary metric, the lot bootstrap for intervals, and the paired comparison of the two models with the lowest validation cost. It does not fix a deployment rule; Part 9 states one and says so.
## Part 2. Refit exactly as each module did, and prove it
A saved score vector is not a model: to score new lots we need the fitted model. `dslearn/report_m52.py` refits every finalist with the code of its module (the m47 `SETUP` definitions `physics_features` / `LaplaceLogit`, `data_m48.tree_preprocessor` + `add_neighbours`, the m49 SVM with its saved Platt $(A, B)$, `anomaly_m50.AnomalyFeatures`, and `dl_m51.fit_mlp` with the saved configuration on the GPU) on the train lots only. **Before** the test lots were opened, `make_m52.py` checked that the refit validation AP equals the registry AP within 0.005; it would have stopped otherwise.
"""), code(r"""
chk = pd.DataFrame(REFIT["checks"]).T
display(chk)
print("device of the m51 refit:", REFIT["device"], "| TF", REFIT["tf"], "| total refit + scoring time:", REFIT["seconds"], "s")
check("all 8 refits reproduce the registry validation AP within 0.005", bool(chk["ok"].all()), True)
tr = C.get_train()
C.assert_no_test_lots(tr)
ex47 = reg.loc[(reg["module_id"] == "m47_capstone_linear_probabilistic") & (reg["model_name"] == PRE["finalists"][KEYS.index(K47)]["model_name"]), "extra"].iloc[0]
bayes = R.refit_m47_bayes(tr, ex47)          # live refit, about 1 s
check_array("live m47 refit = the frozen validation scores", bayes(va), PV[K47], tol=1e-9)
"""), md(r"""
**Reading the result.** Six of the refits are bit-identical (deterministic CPU code). The m51 MLP is not: cuDNN kernels on the GPU add tiny run-to-run differences, so the 5-seed ensemble moves by about 0.01 in probability for some dies and its validation AP by a few 1e-4, well inside the 0.005 tolerance. That small instability is itself a deployment fact: a deep model needs a fixed, versioned artefact, not a "retrain and hope" recipe.
## Part 3. The one scoring of the test lots
"""), code(r"""
te = C.get_test(allow_test=True, caller=MID)
yt = te[C.TARGET].to_numpy()
check("test rows are in the order the assets were scored", bool((te["die_id"].to_numpy() == _A["test_die_id"]).all()), True)
check_array("live m47 refit scores the test lots exactly as the frozen run", bayes(te), PT[K47], tol=1e-9)
print(f"test lots {sorted(te['lot'].unique())}: {len(te)} dies, {yt.sum()} FT fails ({yt.mean():.2%}); validation had {yv.sum()} ({yv.mean():.2%})")
TEST = pd.DataFrame({k: C.score(yt, PT[k], T[k]) for k in KEYS}).T
TEST["dppm_ok"] = TEST["dppm"] <= C.DPPM_TARGET
TEST["val_cost"] = [VAL_COST[k] for k in KEYS]
cols = ["val_cost", "cost", "auc", "ap", "capture", "escapes", "overkill", "dppm", "dppm_ok", "reject_rate"]
display(TEST[cols].sort_values("cost").round(4))
NO_SCREEN = int(TEST.loc["m46: no screen", "cost"])
check("every family finalist costs less than no screen on the test lots", bool((TEST.loc[ML, "cost"] < NO_SCREEN).all()), True)
check("no m46 baseline meets the DPPM target on the test lots", bool(not TEST.loc[[k for k in KEYS if k.startswith("m46")], "dppm_ok"].any()), True)
"""), md(r"""
**Reading the result (honestly).**
- **The test lots are easier than the validation lots:** fewer FT fails (48 instead of 75), so every cost, including "no screen", is lower. Compare models *within* the test lots, or as a share of the no-screen cost (Part 7), never test cost against validation cost directly.
- **All five families beat every baseline by a wide margin** and all five meet the 4000 DPPM target at their frozen thresholds; none of the baselines does. That is the main, robust conclusion of the capstone.
- **The order inside the families changed.** On validation the m47 Bayesian logistic was clearly first (570) and the m50 hybrid fourth (644). On the test lots the hybrid has the lowest cost (394), the Bayesian logistic is second (449), SVM and MLP follow, LightGBM is last because its low threshold rejects many good dies (448 overkill). The AUCs are all 0.94-0.96: the families rank the dies almost equally well; they differ mainly in **where the frozen threshold falls** on new lots.
- Whether that reshuffle means anything is a statistical question, answered in Parts 4-5.
## Part 4. Lot-then-wafer bootstrap intervals
The unit that varies from one deployment to the next is the **lot** (and inside a lot the wafer), not the die. Each replicate draws 3 lots with replacement, then 6 wafers with replacement inside each drawn lot, and recomputes AP and the cost at the **frozen** threshold. The same 2000 replicates (the number fixed in the pre-registration) are used for every model, so Part 5 can compare models *pairwise*. With only 3 test lots the interval is wide: that is the honest size of what 3 lots can tell.
"""), code(r"""
IDX = R.boot_indices(te["lot"], te["wafer"], n_boot=2000, seed=0)   # as pre-registered
BT = R.boot_metrics(yt, PT, T, IDX)
CI = pd.DataFrame({k: {"cost": TEST.loc[k, "cost"], "cost_lo": np.percentile(BT[k]["cost"], 5), "cost_hi": np.percentile(BT[k]["cost"], 95),
                       "ap": TEST.loc[k, "ap"], "ap_lo": np.nanpercentile(BT[k]["ap"], 5), "ap_hi": np.nanpercentile(BT[k]["ap"], 95)}
                   for k in KEYS}).T.sort_values("cost")
display(CI.round(3))
fig, ax = plt.subplots(figsize=(8, 3.4))
for i, k in enumerate(CI.index):
    ax.errorbar(CI.loc[k, "cost"], i, xerr=[[CI.loc[k, "cost"] - CI.loc[k, "cost_lo"]], [CI.loc[k, "cost_hi"] - CI.loc[k, "cost"]]],
                fmt="o", color=COLORS[k], capsize=3)
ax.set_yticks(range(len(CI))); ax.set_yticklabels(CI.index, fontsize=8); ax.invert_yaxis()
ax.set(xlabel="test cost at the frozen threshold (90 % lot-then-wafer bootstrap)", title="Test lots L14-L16")
plt.tight_layout(); plt.show()
check("2000 paired bootstrap replicates of 18 wafers each", bool(len(IDX) == 2000 and all(len(i) == 18 * 317 for i in IDX[:20])), True)
"""), md(r"""
**Reading the result.** The 90 % intervals of the five family finalists overlap almost completely (each spans roughly $\pm 150$ cost units), while all of them sit far below the baselines. Unpaired intervals overstate the uncertainty of a *difference*, though: the models are scored on the same dies, so lot luck moves them together. Part 5 removes that shared part.
## Part 5. Paired comparisons of the leaders
Two paired tools, both pre-registered:
1. **Bootstrap of the cost difference** $\Delta = \text{cost}_A - \text{cost}_B$ on the *same* replicates. If the 90 % interval of $\Delta$ excludes 0 the difference is "significant" at 10 % (NIST 7.1.5: a test and an interval are the same statement).
2. **McNemar's test** on the reject decisions. Only the dies where the two screens **disagree** carry information: $n_{01}$ (B rejects, A ships) and $n_{10}$ (A rejects, B ships). Under "the two screens reject at the same rate", $n_{10} \sim \text{Binomial}(n_{01} + n_{10}, \tfrac12)$, giving an exact p-value; $\chi^2 = (|n_{01} - n_{10}| - 1)^2 / (n_{01} + n_{10})$ is the large-sample version. Applied to the *errors* (die wrongly shipped or wrongly rejected) it compares accuracy; but the errors here have unequal costs (20 vs 1), which is why the cost bootstrap is the primary test.
The pre-registered pair is the two lowest validation costs; every other family finalist is compared with the validation leader too (exploratory, so read it with care).
"""), code(r"""
A0, B0 = TOP
print("pre-registered pair:", A0, "vs", B0)
rows = []
for b in [k for k in ML if k != A0]:
    d = BT[A0]["cost"] - BT[b]["cost"]
    rA, rB = PT[A0] >= T[A0], PT[b] >= T[b]
    mc_rej = R.mcnemar(rA, rB)
    mc_err = R.mcnemar(rA != (yt == 1), rB != (yt == 1))
    rows.append({"A": A0, "B": b, "pre-registered": b == B0, "cost_A - cost_B": TEST.loc[A0, "cost"] - TEST.loc[b, "cost"],
                 "diff_lo90": np.percentile(d, 5), "diff_hi90": np.percentile(d, 95), "P(A cheaper)": float(np.mean(d < 0)),
                 "rej n01 (B only)": mc_rej["n01"], "rej n10 (A only)": mc_rej["n10"], "McNemar p (rejects)": mc_rej["p_exact"],
                 "McNemar p (errors)": mc_err["p_exact"]})
PAIR = pd.DataFrame(rows).set_index("B")
display(PAIR.drop(columns="A").round(4))
d0 = BT[A0]["cost"] - BT[B0]["cost"]
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.hist(d0, bins=40, color="#0072B2", alpha=0.8)
ax.axvline(0, color="k", ls=":"); ax.axvline(np.median(d0), color="#D55E00")
ax.set(xlabel=f"cost({A0.split(':')[0]}) - cost({B0.split(':')[0]}) per bootstrap replicate", ylabel="replicates")
plt.tight_layout(); plt.show()
pre_row = PAIR.loc[B0]
SIG = bool(pre_row["diff_lo90"] > 0 or pre_row["diff_hi90"] < 0)
print(f"pre-registered comparison: difference {pre_row['cost_A - cost_B']:+.0f}, 90 % paired interval "
      f"[{pre_row['diff_lo90']:+.0f}, {pre_row['diff_hi90']:+.0f}] -> {'significant' if SIG else 'not significant'} at 10 %")
check("McNemar helper matches a hand count", R.mcnemar([1, 1, 0, 0, 1], [1, 0, 1, 1, 0])["n01"], 2)
"""), md(r"""
**Reading the result.** The paired interval is much narrower than the two unpaired ones (the shared lot luck cancels), yet for the pre-registered pair it still contains 0: the 55-unit test advantage of the m50 hybrid over the m47 Bayesian logistic is within the noise of 3 lots. McNemar tells a different story, and it is worth understanding why: on the reject decisions the m50 hybrid rejects many dies the m47 model ships (72 against 22, p < 0.001), so the two are genuinely different screens, and on the raw *errors* McNemar is also highly significant, because those extra rejects are mostly good dies (overkill). But McNemar counts an escape and an overkill alike, while the cost weighs an escape 20 times more: the extra overkill of m50 buys 5 fewer escapes. That is why the pre-registered primary test is the cost difference, and an unweighted accuracy test must never pick a screen. Against the m47 leader, only LightGBM is worse beyond noise (its low threshold costs 448 overkill); the MLP difference sits at the edge of the interval.
## Part 6. Calibration on new lots
A screen is also used to *estimate* the outgoing quality: "with this threshold we expect $\sum_{\text{shipped}} p_i$ escapes". That needs calibrated probabilities on **new** lots. The reliability table bins the dies by predicted $p$ (quantile bins, because fails are rare) and compares the mean $p$ with the observed fail rate; ECE $= \sum_b \tfrac{n_b}{n}\,|\bar p_b - \bar y_b|$; Brier $= \tfrac1n\sum (p_i - y_i)^2$.
"""), code(r"""
CAL = pd.DataFrame({k: {"brier_val": brier_score_loss(yv, PV[k]), "brier_test": brier_score_loss(yt, PT[k]),
                        "ece_val": R.ece(yv, PV[k]), "ece_test": R.ece(yt, PT[k]),
                        "expected_fails_test": float(PT[k].sum()), "observed_fails_test": int(yt.sum())} for k in ML}).T
display(CAL.round(4))
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (y_, P_, name) in zip(axs, [(yv, PV, "validation L11-L13"), (yt, PT, "test L14-L16")]):
    for k in ML:
        rt = R.reliability(y_, P_[k], 8)
        ax.plot(rt["p_mean"], rt["y_rate"], "o-", color=COLORS[k], label=k.split(":")[0], ms=4)
    ax.plot([1e-4, 1], [1e-4, 1], "k:", lw=1)
    ax.set(xscale="log", yscale="symlog", xlim=(5e-4, 1), title=name, xlabel="mean predicted p (quantile bin)", ylabel="observed fail rate")
    ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
check("ECE helper is 0 for a perfectly calibrated bin", R.ece(np.r_[np.zeros(9), 1], np.full(10, 0.1), 1), 0.0)
"""), md(r"""
**Reading the result.** The models predict 61-87 fails on the test lots but only 48 occur: the test lots fail less than the train lots (lot effect $u_{lot}$ of m46), and no model can know that from WS readings alone. The *ranking* survives (AUC 0.94-0.96), the *probability level* does not. Consequences: (1) a DPPM estimate from $\sum p$ would be pessimistic here, and could equally be optimistic on a bad lot, so DPPM must be **measured** on FT data, not predicted; (2) recalibrate the intercept on recent lots (Platt or a single offset) as part of the monitoring loop, never on the lot being decided.
## Part 7. Validation -> test degradation
Test and validation have different fail counts, so compare **normalised** numbers: cost as a share of the no-screen cost of the same lots, AP relative to the fail rate (AP lift), and the rank order.
"""), code(r"""
NS_VAL = C.COST_ESCAPE * int(yv.sum())
DEG = pd.DataFrame({k: {"val_ap": PRE["finalists"][KEYS.index(k)]["val"]["ap"], "test_ap": TEST.loc[k, "ap"],
                        "val_ap_lift": PRE["finalists"][KEYS.index(k)]["val"]["ap"] / yv.mean(), "test_ap_lift": TEST.loc[k, "ap"] / yt.mean(),
                        "val_auc": PRE["finalists"][KEYS.index(k)]["val"]["auc"], "test_auc": TEST.loc[k, "auc"],
                        "val_cost_share": VAL_COST[k] / NS_VAL, "test_cost_share": TEST.loc[k, "cost"] / NO_SCREEN,
                        "val_capture": PRE["finalists"][KEYS.index(k)]["val"]["capture"], "test_capture": TEST.loc[k, "capture"]} for k in KEYS}).T
DEG["d_ap"] = DEG["test_ap"] - DEG["val_ap"]
DEG["d_cost_share"] = DEG["test_cost_share"] - DEG["val_cost_share"]
display(DEG.round(3))
rho = spearmanr([VAL_COST[k] for k in ML], [TEST.loc[k, "cost"] for k in ML]).statistic
print(f"Spearman rank correlation of validation vs test cost among the 5 family finalists: {rho:+.2f}")
fig, ax = plt.subplots(figsize=(6, 3.6))
for k in KEYS:
    ax.plot([0, 1], [DEG.loc[k, "val_cost_share"], DEG.loc[k, "test_cost_share"]], "o-", color=COLORS[k], label=k)
ax.set_xticks([0, 1]); ax.set_xticklabels(["validation", "test"]); ax.set_ylabel("cost / no-screen cost")
ax.legend(fontsize=6, loc="upper right"); plt.tight_layout(); plt.show()
check("the families keep their AUC on new lots (all >= 0.9)", bool((DEG.loc[ML, "test_auc"] >= 0.9).all()), True)
"""), md(r"""
**Reading the result.** Normalised by no screen, the family finalists cost 41-65 % of no screen on the test lots against 38-46 % on validation; the baselines stay at 80-90 %. The largest AP drops are the m51 MLP and the m49 SVM (both flexible models whose validation AP was high), and the m50 hybrid *gained* AP. With 5 models and 3 lots the rank correlation of validation and test cost is only moderate (+0.5, far from significant with n = 5): the validation lots can tell a good family from a baseline, but not reliably rank five good families. That is the usual result in practice and the reason to decide on more than one number (Part 9).
## Part 8. Per-lot results
The screen is applied lot by lot; a model that is good on average but bad on one lot is a risk.
"""), code(r"""
rows = []
for lot in C.SPLIT["test"]:
    m = (te["lot"] == lot).to_numpy()
    for k in KEYS:
        s = C.score(yt[m], PT[k][m], T[k])
        rows.append({"lot": lot, "model": k, "n_fail": s["n_fail"], "cost": s["cost"], "escapes": s["escapes"], "overkill": s["overkill"],
                     "capture": s["capture"], "dppm": s["dppm"], "ap": s["ap"]})
LOT = pd.DataFrame(rows)
display(LOT.pivot(index="model", columns="lot", values="cost").loc[KEYS])
display(LOT.pivot(index="model", columns="lot", values="dppm").loc[KEYS].round(0))
fig, ax = plt.subplots(figsize=(8, 3.2))
for i, k in enumerate(ML):
    sub = LOT[LOT["model"] == k]
    ax.bar(np.arange(3) + 0.16 * i, sub["dppm"], width=0.16, color=COLORS[k], label=k.split(":")[0])
ax.axhline(C.DPPM_TARGET, color="k", ls=":", label="DPPM target")
ax.set_xticks(np.arange(3) + 0.32); ax.set_xticklabels(C.SPLIT["test"]); ax.set_ylabel("DPPM at the frozen threshold")
ax.legend(fontsize=7, ncol=3); plt.tight_layout(); plt.show()
WORST = LOT[LOT["model"].isin(ML)].groupby("model")["dppm"].max()
print("worst-lot DPPM per family finalist:", WORST.round(0).to_dict())
check("per-lot costs add up to the total", bool(all(LOT[LOT["model"] == k]["cost"].sum() == TEST.loc[k, "cost"] for k in KEYS)), True)
"""), md(r"""
**Reading the result.** Every family finalist meets the DPPM target on L14 and L16, and four of five on L15 (19 fails, the hardest test lot), where the m51 MLP reaches 4310 DPPM. The margin is thin for the m47 model on L14 (3786) and the m49 SVM on L15 (3800). The tree models (m48, m50) have the lowest DPPM on every lot, the price being more overkill. The per-lot spread (a factor of 2-5 in DPPM between lots for the same screen) is larger than the spread between the good families: lot-to-lot variation, not the choice of algorithm, dominates the outgoing quality.
## Part 9. Decision: which screen to deploy
**Deployment rule (stated here, after the pre-registration, and labelled as such).** Keep the pre-registered validation leader unless the paired test comparison shows another finalist is cheaper beyond noise (90 % paired interval of the cost difference entirely above 0); then weigh explainability, cost to run, robustness and monitoring. This rule favours the decision made *without* the test lots, which is the conservative reading of a pre-registered study.
| Criterion | m47 Bayesian logistic | m50 XGBoost + anomaly | m48 LightGBM | m49 SVM | m51 MLP |
|---|---|---|---|---|---|
| Test cost (rank) | 2nd | 1st | 5th | 4th | 3rd |
| Explainability | coefficients on physics terms (ring, AND, Idd, bandgap, PSRR) + a per-die uncertainty | SHAP needed (m43); anomaly features are opaque | SHAP needed | none beyond the support vectors | none beyond SHAP/gradients |
| Cost to run | a dot product per die; fits in 1 s on CPU | 3 label-free models + 300 trees; GPU or seconds on CPU | 300 small trees + neighbour means (wafer map needed) | 5754 support vectors per die | GPU training, 5 seeds; not bit-reproducible |
| Robustness | fewest moving parts, monotone in each term | wins on test, but was 4th on validation | threshold sensitive (overkill) | AP dropped most on test | AP dropped, L15 DPPM above target |
| Monitoring | coefficients and calibration easy to track | scores of 3 sub-models to track | needs whole-wafer data at WS | kernel drift hard to read | needs a versioned artefact |
"""), code(r"""
better = PAIR[(PAIR["diff_lo90"] > 0)]
CHOSEN = A0 if better.empty else better["cost_A - cost_B"].idxmax()
print("pre-registered leader:", A0, "| finalists cheaper than it beyond noise:", list(better.index) or "none")
print("DEPLOY:", CHOSEN, "with the frozen threshold", round(T[CHOSEN], 5))
s = TEST.loc[CHOSEN]
print(f"on L14-L16: cost {s['cost']:.0f} (no screen {NO_SCREEN}), capture {s['capture']:.0%}, {s['escapes']:.0f} escapes, "
      f"{s['overkill']:.0f} overkill, DPPM {s['dppm']:.0f} (target {C.DPPM_TARGET}), reject rate {s['reject_rate']:.1%}")
check("the deployed screen meets the DPPM target on the test lots", bool(s["dppm"] <= C.DPPM_TARGET), True)
check("the deployed screen costs less than half of no screen on the test lots", bool(s["cost"] < 0.5 * NO_SCREEN), True)
"""), md(r"""
**Why the m47 Bayesian logistic regression, and what we give up.** It was the pre-registered leader, it stays second on the test lots with a difference to the best (m50) that 3 lots cannot resolve, and it is by far the simplest screen to explain to a product engineer, to implement in a test program (one linear formula of a few squared and product terms) and to monitor. We give up about 55 cost units on these 3 lots (around 6 % of the no-screen cost) and some DPPM margin on hard lots. The m50 hybrid is the **challenger**: run it in shadow mode (scored, not used for ink) on the next lots, and switch if its paired advantage persists over 10+ lots.
### Monitoring plan: drift, conformal coverage, retraining trigger
1. **Score drift:** population-stability index (PSI) of the deployed score, every new lot against the validation lots (< 0.1 stable, 0.1-0.25 watch, > 0.25 investigate); plus PSI of each WS test, to name the test that moved.
2. **Conformal coverage (m44):** Mondrian split-conformal sets calibrated on the validation lots, per class; on each new lot, the share of FT fails whose set contains "fail" should stay near $1-\alpha$. Coverage falling well below is the label-based alarm once FT results come back.
3. **Outcome:** measured DPPM and overkill per lot from FT, against the target.
"""), code(r"""
pc = PT[CHOSEN]
drift = []
for lot in C.SPLIT["test"]:
    m = (te["lot"] == lot).to_numpy()
    has_p, has_f, q = R.conformal_sets(yv, PV[CHOSEN], pc[m], alpha=0.1)
    cv_ = R.coverage(yt[m], has_p, has_f)
    feat_psi = {c: R.psi(va[c].dropna(), te.loc[m, c].dropna()) for c in C.WS_TESTS}
    top = max(feat_psi, key=feat_psi.get)
    drift.append({"lot": lot, "score_PSI": R.psi(PV[CHOSEN], pc[m]), "max_test_PSI": feat_psi[top], "most_shifted_test": top,
                  "coverage_all": cv_["all"], "coverage_fails": cv_["fail"], "coverage_passes": cv_["pass"], "both_labels": cv_["both"]})
DRIFT = pd.DataFrame(drift).set_index("lot")
display(DRIFT.round(3))
print("conformal quantiles (non-conformity 1 - p(class)) from the validation lots:", {k: round(v, 4) for k, v in q.items()})
check("the conformal sets cover about 90 % of the test dies (>= 0.85)", bool(DRIFT["coverage_all"].min() >= 0.85), True)
"""), md(r"""
**Reading the result.** The PSI of the deployed *score* is small on every test lot (0.01-0.04: stable). The most shifted single WS test per lot, however, is above 0.25 on every lot (bandgap, Idd, and on L16 the trimmed reference at 0.6): those are the lot-to-lot offsets of m46, real shifts of the lot mean that the screen does not care about. Lesson for the monitoring design: alarm on the score PSI, and use the per-test PSI to *diagnose* an alarm, not as an alarm of its own (with a 0.25 limit it would fire on every lot). Conformal coverage is close to the 90 % design value on every lot for the passes, and for the fails it is limited by the 14-19 fails per lot (one fail changes it by 5-7 points): coverage is a statistic to pool over several lots, not to judge one lot. Note how many dies get *both* labels: those are the dies the model cannot decide, the natural retest queue.
**Retraining trigger** (any one): score PSI > 0.25 on 2 consecutive lots; pooled fail coverage over the last 5 lots below 80 %; measured DPPM above the target on 2 of the last 5 lots; a process change (new probe card generation, new test program revision). Retrain on a rolling window of recent lots, re-run the lot-CV and validation threshold choice (m41, m42), and re-run this comparison with a **new** set of held-out lots: the test lots L14-L16 are now spent.
### Model card
"""), code(r"""
f = PRE["finalists"][KEYS.index(CHOSEN)]
card = f'''# Model card: WS -> FT reject screen ({CHOSEN})
**Model.** {f["model_name"]}, family {f["family"]}. Pipeline: `make_preprocessor` (log leakages, median impute + missing flags,
robust clip at 5 MAD, scale) -> physics features (vth_n^2, vth_p^2, leak x rcont, AND hinge) -> scale -> Laplace logistic,
prior sd {ex47.get("prior_sd")} on the slopes, probit predictive. Reject a die when p >= {f["threshold"]:.5f}.
**Data.** Synthetic capstone data (dslearn/capstone.py, seed {C.SEED}): 19 WS tests (no nuisance columns, no FT measurement).
Trained on lots {", ".join(C.SPLIT["train"])} ({len(tr)} dies), threshold chosen by cost on {", ".join(C.SPLIT["val"])}, evaluated once on {", ".join(C.SPLIT["test"])}.
**Intended use.** Ink-out decision at wafer sort for this product and test program, to cut FT escapes at cost 20 x escapes + overkill.
Not for: other products, other test-program revisions, a DPPM forecast from the probabilities alone.
**Performance (test lots, frozen threshold).** cost {TEST.loc[CHOSEN, "cost"]:.0f} (90 % lot bootstrap {CI.loc[CHOSEN, "cost_lo"]:.0f}-{CI.loc[CHOSEN, "cost_hi"]:.0f}; no screen {NO_SCREEN}),
AUC {TEST.loc[CHOSEN, "auc"]:.3f}, AP {TEST.loc[CHOSEN, "ap"]:.3f}, capture {TEST.loc[CHOSEN, "capture"]:.0%}, DPPM {TEST.loc[CHOSEN, "dppm"]:.0f} (target {C.DPPM_TARGET}),
worst lot DPPM {WORST[CHOSEN]:.0f}, reject rate {TEST.loc[CHOSEN, "reject_rate"]:.1%}. Validation cost {VAL_COST[CHOSEN]:.0f}.
**Limits.** 3 test lots only (wide intervals); probabilities over-predict on low-fail lots (expected {CAL.loc[CHOSEN, "expected_fails_test"]:.0f} vs observed {yt.sum()} fails);
cannot see wafer-pattern (blob) defects, which the tree/neighbour models partly capture; trained on one excursion lot (L06) only.
**Monitoring.** Per lot: score PSI and per-test PSI vs the validation lots; Mondrian conformal coverage (alpha 0.1) pooled over 5 lots;
measured DPPM and overkill from FT. Challenger in shadow mode: {B0}.
**Retraining trigger.** PSI > 0.25 on 2 consecutive lots, pooled fail coverage < 80 %, DPPM above target on 2 of 5 lots, or a process/test change.
'''
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "m52_model_card.md").write_text(card, encoding="utf-8")
display(Markdown(card))
check("the model card was written", (HERE / "results" / "m52_model_card.md").exists(), True)
"""), md(r"""
## Part 10. Course wrap-up
### Which model when (m07-m45), tied to the evidence of this capstone
| Situation | First choice | Evidence here | Modules |
|---|---|---|---|
| You know (or can engineer) the physics of the fail | logistic / GLM with engineered terms, Bayesian for a per-die uncertainty | m47: best validation cost, 2nd on test, fully explainable | m07-m10, m26 |
| Mixed, unknown interactions, tabular WS data | gradient boosting (XGBoost / LightGBM), random forest as a stable reference | m48/m50: best test DPPM, needs SHAP and careful thresholds | m15-m17, m43 |
| Local / spatial defects on the wafer | neighbour features (any model), wafer-map CNN or GNN when there are many wafers | m48 + neighbours, m49 kNN wafer neighbours, m51 CNN residual: small, real gains | m13, m33, m39 |
| Smooth non-linear boundary, small data | RBF SVM (+ Platt), Gaussian process | m49: good ranking, $O(n^2)$ cost, AP dropped on test | m14, m27 |
| No labels yet (new product, first lots) | PAT, robust Mahalanobis, isolation forest, PCA SPE | m50: far below the supervised models (AP about 0.05), but label-free | m18-m25 |
| Labels exist and anomaly scores are cheap | add the anomaly scores as features of a supervised model | m50 hybrid: lowest test cost | m25 + m17 |
| Very large data, images/sequences, many testers | deep learning (MLP with embeddings, CNN, RNN, transformer) | m51: on 19 000 tabular dies, no better than boosting; costlier and not bit-reproducible | m31-m40 |
| Time-ordered drift of a parameter | ARIMA / Kalman / HMM for the monitoring, not for the screen | the PSI and coverage monitors of Part 9 | m28-m30 |
| Always | lot-grouped CV, leakage checks, cost threshold, calibration, uncertainty, one-shot test | the whole of Block 6 and this module | m41-m45 |
### The same workflow on real ADI WS/FT data
1. **STDF -> die-level table:** parse the WS and FT STDF (skills `stdf-parser`, `stdf-to-raw-parquet`), one row per die with lot, wafer, x, y, every WS parametric result and the FT pass/fail; join FT back to the wafer position by the die-ID / locator tests (skill `wafer-map-plot`). Drop every column measured after WS (the `ft_idd_ma` trap) and keep a data dictionary like `C.DATA_DICTIONARY`.
2. **Split by lot and time:** oldest lots for training, the next ones for validation, the most recent for a held-out test that only the final report may open (with an access log).
3. **Lot-grouped CV** on the training lots with the preprocessing inside the folds (m41); compare a baseline (single limit, PAT) with 2-3 families.
4. **Cost threshold** on the validation lots with the real escape/overkill cost ratio of the product (m42); report DPPM against the customer target.
5. **Pre-register, test once, report with lot-bootstrap intervals and paired tests** (this module).
6. **Model card + monitoring** (drift, conformal coverage, retraining trigger); run the challenger in shadow mode before any switch.
"""), code(r"""
summary = TEST.loc[ML, ["cost", "dppm", "capture", "overkill", "auc", "ap"]].copy()
summary["cost_ci90"] = [f"{CI.loc[k, 'cost_lo']:.0f}-{CI.loc[k, 'cost_hi']:.0f}" for k in ML]
summary["val_cost"] = [VAL_COST[k] for k in ML]
display(summary.sort_values("cost").round(3))
print("deployed:", CHOSEN, "| challenger in shadow mode:", B0)
check("five families compared on the same test lots", len(ML), 5)
""")]
SETUP_ASSIGN = SETUP + r'''
reg = C.load_results(with_predictions=True)
te = C.get_test(allow_test=True, caller=MID)                    # m52 only: logged in results/test_access.log
yt = te[C.TARGET].to_numpy()
assert (te["die_id"].to_numpy() == _A["test_die_id"]).all()
'''
TASKS = [
    (r"""**Task 1 (the selection rule).** Write `my_finalists(reg)` that returns the list of keys `R.key_of(module_id, model_name)` of the lowest-validation-cost model of each module m47-m51 (ties: higher AP), in module order, followed by the three m46 models in the order of `R.pick_finalists`. Hint: `sort_values(["module_id", "cost", "ap"], ascending=[True, True, False])`.""",
     "def my_finalists(reg):\n    pass  # YOUR CODE HERE",
     "def my_finalists(reg):\n    r = reg[reg['module_id'].str[:3].isin(['m47', 'm48', 'm49', 'm50', 'm51'])]\n    r = r.sort_values(['module_id', 'cost', 'ap'], ascending=[True, True, False]).groupby('module_id').head(1)\n    keys = [R.key_of(a, b) for a, b in zip(r['module_id'], r['model_name'])]\n    base = R.pick_finalists(reg)\n    base = base[base['module_id'].str.startswith('m46')]\n    return keys + [R.key_of(a, b) for a, b in zip(base['module_id'], base['model_name'])]",
     r"""check("T1 finalists", my_finalists(reg), KEYS)"""),
    (r"""**Task 2 (was the choice frozen first?).** Read `C.results_dir() / "test_access.log"` (tab-separated: time, caller, file). Store in `callers` the set of callers, and in `frozen_first` whether `PRE["created"]` (ISO text) is at or before `REFIT["test_scored_at"]`.""",
     "callers = None  # YOUR CODE HERE\nfrozen_first = None",
     "lines = [l.split('\\t') for l in (C.results_dir() / 'test_access.log').read_text(encoding='utf-8').splitlines() if l.strip()]\ncallers = {l[1] for l in lines}\nfrozen_first = PRE['created'] <= REFIT['test_scored_at']",
     r"""check("T2 only m52 opened the test lots", callers, {MID})
check("T2 pre-registration before the test scoring", frozen_first, True)"""),
    (r"""**Task 3 (score at the frozen threshold).** Build `test_table`, a DataFrame with one row per key of `KEYS` (index) and the columns of `C.score(yt, PT[k], T[k])`. Never re-choose a threshold on the test lots.""",
     "test_table = None  # YOUR CODE HERE",
     "test_table = pd.DataFrame({k: C.score(yt, PT[k], T[k]) for k in KEYS}).T",
     r"""check("T3 m47 test cost", float(test_table.loc[K47, "cost"]), float(C.score(yt, PT[K47], T[K47])["cost"]))
check("T3 thresholds are the frozen ones", bool(np.allclose(test_table["threshold"].astype(float), [T[k] for k in KEYS])), True)"""),
    (r"""**Task 4 (two-stage bootstrap).** Write `boot_idx(lots, wafers, n_boot, seed)`: with `rng = np.random.default_rng(seed)`, for each replicate draw `len(unique lots)` lots with `rng.choice(unique_lots, n, replace=True)`, then for each drawn lot draw its wafers with `rng.integers(0, n_w, n_w)` (wafers in `np.unique` order) and concatenate their row indices. It must give exactly `R.boot_indices`.""",
     "def boot_idx(lots, wafers, n_boot=200, seed=0):\n    pass  # YOUR CODE HERE",
     "def boot_idx(lots, wafers, n_boot=200, seed=0):\n    rng = np.random.default_rng(seed)\n    lots, wafers = np.asarray(lots), np.asarray(wafers)\n    ul = np.unique(lots)\n    g = {l: [np.flatnonzero(wafers == w) for w in np.unique(wafers[lots == l])] for l in ul}\n    out = []\n    for _ in range(n_boot):\n        idx = []\n        for l in rng.choice(ul, len(ul), replace=True):\n            idx += [g[l][k] for k in rng.integers(0, len(g[l]), len(g[l]))]\n        out.append(np.concatenate(idx))\n    return out",
     r"""_mine, _ref = boot_idx(te["lot"], te["wafer"], 50, 3), R.boot_indices(te["lot"], te["wafer"], 50, 3)
check("T4 same replicates as R.boot_indices", bool(all(np.array_equal(a, b) for a, b in zip(_mine, _ref))), True)
check("T4 each replicate holds 18 wafers", len(_mine[0]), 18 * 317)"""),
    (r"""**Task 5 (paired cost difference).** With `idx = R.boot_indices(te["lot"], te["wafer"], 500, 0)` compute for the two pre-registered leaders `TOP[0]`, `TOP[1]` the per-replicate cost difference `diff` (cost of TOP[0] minus cost of TOP[1], frozen thresholds) and its 90 % interval `diff_ci = (5th, 95th percentile)`.""",
     "idx = R.boot_indices(te['lot'], te['wafer'], 500, 0)\ndiff = None  # YOUR CODE HERE\ndiff_ci = None",
     "idx = R.boot_indices(te['lot'], te['wafer'], 500, 0)\ndef _cost(k, ii):\n    rej, yy = PT[k][ii] >= T[k], yt[ii]\n    return C.COST_ESCAPE * np.sum(~rej & (yy == 1)) + np.sum(rej & (yy == 0))\ndiff = np.array([_cost(TOP[0], ii) - _cost(TOP[1], ii) for ii in idx])\ndiff_ci = (np.percentile(diff, 5), np.percentile(diff, 95))",
     r"""_b = R.boot_metrics(yt, {k: PT[k] for k in TOP}, T, idx)
check_array("T5 paired differences", diff, _b[TOP[0]]["cost"] - _b[TOP[1]]["cost"], tol=1e-9)
check("T5 the interval contains the observed difference", bool(diff_ci[0] <= C.score(yt, PT[TOP[0]], T[TOP[0]])["cost"] - C.score(yt, PT[TOP[1]], T[TOP[1]])["cost"] <= diff_ci[1]), True)"""),
    (r"""**Task 6 (McNemar).** Write `mcnemar_p(a, b)`: the exact two-sided McNemar p-value of two paired 0/1 vectors, i.e. `scipy.stats.binomtest(n10, n01 + n10, 0.5).pvalue` with `n10` = a=1 and b=0, `n01` = a=0 and b=1 (return 1.0 if there is no disagreement). Apply it to the reject decisions of `TOP[0]` and `TOP[1]` as `p_rej`.""",
     "from scipy.stats import binomtest\ndef mcnemar_p(a, b):\n    pass  # YOUR CODE HERE\np_rej = None",
     "from scipy.stats import binomtest\ndef mcnemar_p(a, b):\n    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)\n    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))\n    return float(binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0\np_rej = mcnemar_p(PT[TOP[0]] >= T[TOP[0]], PT[TOP[1]] >= T[TOP[1]])",
     r"""check_function("T6 mcnemar_p", mcnemar_p, [(([1, 1, 1, 0], [0, 0, 0, 0]), 0.25), (([1, 0], [1, 0]), 1.0)])
check("T6 p on the leaders", p_rej, R.mcnemar(PT[TOP[0]] >= T[TOP[0]], PT[TOP[1]] >= T[TOP[1]])["p_exact"])"""),
    (r"""**Task 7 (expected calibration error).** Write `my_ece(y, p, n_bins=8)`: quantile bin edges `np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))`, bin index `clip(searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)`, ECE = sum over bins of (bin share) x |mean p - fail rate|.""",
     "def my_ece(y, p, n_bins=8):\n    pass  # YOUR CODE HERE",
     "def my_ece(y, p, n_bins=8):\n    y, p = np.asarray(y, float), np.asarray(p, float)\n    e = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))\n    b = np.clip(np.searchsorted(e, p, side='right') - 1, 0, len(e) - 2)\n    return float(sum(np.mean(b == j) * abs(p[b == j].mean() - y[b == j].mean()) for j in np.unique(b)))",
     r"""check("T7 ECE of the m47 test scores", my_ece(yt, PT[K47]), R.ece(yt, PT[K47]), tol=1e-9)"""),
    (r"""**Task 8 (drift: PSI).** Write `my_psi(ref, new, n_bins=10)`: edges = unique deciles of `ref` with the outer edges set to -inf/+inf, shares `r`, `q` from `np.histogram`, both clipped at 1e-4, PSI = sum (q - r) ln(q / r). Compute `psi_l15`, the PSI of the m47 score on lot L15 against the validation lots.""",
     "def my_psi(ref, new, n_bins=10):\n    pass  # YOUR CODE HERE\npsi_l15 = None",
     "def my_psi(ref, new, n_bins=10):\n    ref, new = np.asarray(ref, float), np.asarray(new, float)\n    e = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))\n    e[0], e[-1] = -np.inf, np.inf\n    r = np.clip(np.histogram(ref, e)[0] / len(ref), 1e-4, None)\n    q = np.clip(np.histogram(new, e)[0] / len(new), 1e-4, None)\n    return float(np.sum((q - r) * np.log(q / r)))\npsi_l15 = my_psi(PV[K47], PT[K47][(te['lot'] == 'L15').to_numpy()])",
     r"""check("T8 PSI", psi_l15, R.psi(PV[K47], PT[K47][(te["lot"] == "L15").to_numpy()]), tol=1e-9)
check("T8 identical distributions give PSI 0", my_psi(np.arange(100.0), np.arange(100.0)), 0.0)"""),
    (r"""**Task 9 (conformal coverage of the fails, m44).** Calibrate Mondrian conformal sets on the validation lots with `R.conformal_sets(yv, PV[K47], PT[K47], alpha=0.1)` and compute `cov_fail`, the share of test FT fails whose set contains "fail", and `cov_pass` for the good dies.""",
     "cov_fail = None  # YOUR CODE HERE\ncov_pass = None",
     "has_p, has_f, _q = R.conformal_sets(yv, PV[K47], PT[K47], alpha=0.1)\ncov_fail = float(has_f[yt == 1].mean())\ncov_pass = float(has_p[yt == 0].mean())",
     r"""_c = R.coverage(yt, *R.conformal_sets(yv, PV[K47], PT[K47], alpha=0.1)[:2])
check("T9 fail coverage", cov_fail, _c["fail"])
check("T9 pass coverage near 90 %", bool(abs(cov_pass - 0.9) < 0.05), True)"""),
    (r"""**Task 10 (degradation).** Build `deg`, a Series indexed by the five family keys `ML`: test cost divided by the test no-screen cost (`20 * yt.sum()`) minus validation cost divided by the validation no-screen cost (`20 * yv.sum()`). Positive = the screen lost ground on the test lots.""",
     "deg = None  # YOUR CODE HERE",
     "deg = pd.Series({k: C.score(yt, PT[k], T[k])['cost'] / (20 * yt.sum()) - VAL_COST[k] / (20 * yv.sum()) for k in ML})",
     r"""check("T10 m47 degradation", float(deg[K47]), C.score(yt, PT[K47], T[K47])["cost"] / (20 * yt.sum()) - VAL_COST[K47] / (20 * yv.sum()), tol=1e-9)
check("T10 five families", len(deg), 5)"""),
    (r"""**Task 11 (your deployment decision).** Set `my_choice` to the key of the screen you would deploy, and `my_reason` to one sentence. The grader checks only that it is a family finalist that meets the DPPM target and costs less than no screen on the test lots; the reason is for you (accuracy, explainability, cost to run, robustness, monitoring).""",
     "my_choice = None  # YOUR CODE HERE\nmy_reason = ''",
     "my_choice = K47\nmy_reason = 'pre-registered leader, tied with the best on the test lots, simplest to explain, run and monitor'",
     r"""_s = C.score(yt, PT[my_choice], T[my_choice])
check("T11 a family finalist", my_choice in ML, True)
check("T11 meets the DPPM target and beats no screen", bool(_s["dppm"] <= C.DPPM_TARGET and _s["cost"] < 20 * yt.sum()), True)"""),
]
def build(kind: str):
    head = (f"# m52 Capstone: compare the families and report ({kind})\n"
            "Work on the frozen finalists of the lesson (`PRE`, `PV`, `PT`, `T`, `KEYS`, `ML`, `TOP`, `K47`) and the test lots `te`, "
            "which only m52 may open. Helpers: `dslearn/report_m52.py` (`R`). Write your code in the cells marked `# YOUR CODE HERE`, "
            "then run the check cell below it. Tasks build on each other: run them in order. Do not re-choose any threshold on the test lots.")
    cells = [md(head), code(SETUP_ASSIGN)]
    for text, blank, answer, chk in TASKS:
        cells += [md(text), code(answer if kind == "solution" else blank), code(chk)]
    cells.append(code("from dslearn.grader import summary\nsummary()"))
    return new_notebook(cells=cells, metadata=KERNEL)
def write_notebooks() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lesson = [LESSON[0], code(SETUP)] + LESSON[1:]
    nbformat.write(new_notebook(cells=lesson, metadata=KERNEL), OUT / "lesson.ipynb")
    nbformat.write(build("assignment"), OUT / "assignment.ipynb")
    nbformat.write(build("solution"), OUT / "solution.ipynb")
    print("wrote", sorted(p.name for p in OUT.glob("*.ipynb")))
def main() -> None:
    if "--refit" in sys.argv or not (ASSETS / "m52_assets.npz").exists():
        refit()
    if "--refit-only" not in sys.argv:
        write_notebooks()
if __name__ == "__main__":
    main()
