"""Helpers of the m52 capstone (compare the families and report) on the shared problem of dslearn/capstone.py.
Imports dslearn/capstone.py and the helper files of m48, m50, m51 (never edits them). Used by scripts/make_m52.py,
the m52 notebooks and app/pages/52_capstone_comparison_report.py.
Contents
    MID, FAMILY, pick_finalists(reg)  the pre-registered selection rule: the lowest-cost validation model of each
                                      capstone module m47-m51, plus the three m46 baselines
    preregistration(...)              the frozen choice (names, thresholds, validation scores, hash) as a dict
    pred_hash(p)                      sha256 of a prediction vector rounded to 1e-9 (proves the frozen scores)
    refit_* / REFIT                   refit one finalist on the train lots exactly as its module did;
                                      returns predict(frame) -> FT-fail score per die
    boot_indices(lots, wafers, ...)   two-stage lot-then-wafer bootstrap replicates (shared by all models: paired)
    boot_metrics(y, P, T, idx)        AP and cost of every model in every replicate
    mcnemar(a, b)                     exact McNemar test of two paired 0/1 vectors (discordant pairs, binomial)
    reliability(y, p, n_bins) / ece   quantile-bin reliability table and expected calibration error
    psi(ref, new, n_bins)             population-stability index of a score (drift check)
    conformal_sets(...)               split-conformal (Mondrian, per class) prediction sets from m44: calibrated on
                                      the validation lots, coverage measured on new lots
"""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from dslearn import capstone as C
MID = "m52_capstone_comparison_report"
FAMILY = {"m46_capstone_problem_data": "baseline (m46)", "m47_capstone_linear_probabilistic": "linear / probabilistic (m47)",
          "m48_capstone_trees_boosting": "trees / boosting (m48)", "m49_capstone_kernels_neighbours": "SVM / kNN (m49)",
          "m50_capstone_unsupervised_anomaly": "anomaly / hybrid (m50)", "m51_capstone_deep_learning": "deep learning (m51)"}
SELECTION_RULE = ("For each capstone module m47-m51: the model with the lowest validation cost at its own validation "
                  "threshold (ties: higher validation AP). Plus all three m46 baselines. Thresholds are the ones saved "
                  "in the registry (chosen on the validation lots L11-L13). Nothing is re-tuned after this file is written.")
def pick_finalists(reg: pd.DataFrame) -> pd.DataFrame:
    """Apply SELECTION_RULE to load_results(): one row per finalist (module_id, model_name, family, val metrics)."""
    reg = reg[reg["module_id"].isin(FAMILY)].copy()
    reg["family"] = reg["module_id"].map(FAMILY)
    base = reg[reg["module_id"] == "m46_capstone_problem_data"]
    best = (reg[reg["module_id"] != "m46_capstone_problem_data"].sort_values(["module_id", "cost", "ap"], ascending=[True, True, False])
            .groupby("module_id", as_index=False).head(1))
    out = pd.concat([best, base]).reset_index(drop=True)
    return out[["module_id", "model_name", "family", "auc", "ap", "cost", "threshold", "escapes", "overkill", "dppm",
                "capture", "reject_rate"]]
def pred_hash(p) -> str:
    """sha256 of the predictions rounded to 9 decimals (stable across JSON round trips)."""
    a = np.round(np.asarray(p, float), 9)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]
def preregistration(fin: pd.DataFrame, val_preds: dict[str, np.ndarray], created: str) -> dict:
    """The frozen choice written BEFORE any test lot is read."""
    rows = []
    for _, r in fin.iterrows():
        rows.append({"key": key_of(r["module_id"], r["model_name"]), "module_id": r["module_id"], "model_name": r["model_name"],
                     "family": r["family"], "threshold": float(r["threshold"]),
                     "val": {k: float(r[k]) for k in ["auc", "ap", "cost", "escapes", "overkill", "dppm", "capture", "reject_rate"]},
                     "val_pred_sha256": pred_hash(val_preds[key_of(r["module_id"], r["model_name"])])})
    return {"module": MID, "created": created, "selection_rule": SELECTION_RULE, "test_lots": list(C.SPLIT["test"]),
            "cost": f"{C.COST_ESCAPE} x escapes + {C.COST_OVERKILL} x overkill", "dppm_target": C.DPPM_TARGET,
            "primary_metric": "test cost at the frozen threshold", "finalists": rows,
            "comparisons": "lot-then-wafer bootstrap CIs (2000 replicates, seed 0); paired cost difference and exact "
                           "McNemar on reject decisions for the two lowest-validation-cost models"}
def key_of(module_id: str, model_name: str) -> str:
    return f"{module_id.split('_')[0]}: {model_name}"
# ---------------------------------------------------------------- refits (exactly as the modules did)
def _m47_namespace() -> dict:
    """Run the definitions part of the m47 SETUP (physics_features, LaplaceLogit) from scripts/make_m47.py."""
    import importlib.util
    path = C.REPO_ROOT / "scripts" / "make_m47.py"
    spec = importlib.util.spec_from_file_location("make_m47", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ns: dict = {}
    exec(mod.SETUP.split("tr, va = C.get_train()")[0], ns)  # noqa: S102 - course code, definitions only
    return ns
def refit_m47_bayes(tr, extra):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    ns = _m47_namespace()
    F = list(C.WS_TESTS)
    m = make_pipeline(C.make_preprocessor(F), FunctionTransformer(ns["physics_features"]), StandardScaler(),
                      ns["LaplaceLogit"](prior_sd=float(extra["prior_sd"]))).fit(tr[F], tr[C.TARGET])
    return lambda d: m.predict_proba(d[F])[:, 1]
def refit_m48_lgb(tr, extra):
    import lightgbm as lgb
    from sklearn.pipeline import make_pipeline
    from dslearn import data_m48 as M
    F1 = M.feature_sets()["WS + neighbours"]
    hp = extra["hyperparameters"]
    m = make_pipeline(M.tree_preprocessor(F1), lgb.LGBMClassifier(
        n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], num_leaves=hp["num_leaves"],
        min_child_samples=hp["min_child_samples"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=4,
        verbose=-1, random_state=0))
    t = M.add_neighbours(tr)
    m.fit(t[F1], t[C.TARGET])
    return lambda d: m.predict_proba(M.add_neighbours(d)[F1])[:, 1]
def refit_m49_svm(tr, extra):
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import SVC
    feat = list(extra["features"])
    m = make_pipeline(C.make_preprocessor(feat), SVC(C=float(extra["C"]), gamma=float(extra["gamma"]),
                                                     class_weight="balanced")).fit(tr[feat], tr[C.TARGET])
    a, b = float(extra["platt_A"]), float(extra["platt_B"])        # Platt (A, B) fitted on lot-CV OOF margins in m49
    return lambda d: 1.0 / (1.0 + np.exp(a * m.decision_function(d[feat]) + b))
def refit_m50_hybrid(tr, extra):
    import xgboost as xgb
    from sklearn.pipeline import make_pipeline
    from dslearn import anomaly_m50 as A
    hp = extra["xgb"]
    dev = "cuda" if xgb.build_info().get("USE_CUDA") else "cpu"
    m = make_pipeline(A.AnomalyFeatures(C.FEATURES, q=10, add_scores=True), xgb.XGBClassifier(
        n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"],
        subsample=hp["subsample"], colsample_bytree=hp["colsample_bytree"], min_child_weight=hp["min_child_weight"],
        reg_lambda=1.0, tree_method="hist", device=dev, random_state=0, verbosity=0))
    m.fit(tr[C.FEATURES], tr[C.TARGET])
    return lambda d: m.predict_proba(d[C.FEATURES])[:, 1]
def refit_m51_mlp(tr, extra):
    """The seed ensemble of scripts/train_m51.py: 5 MLPs (seeds 100-104), fixed epochs, prior-corrected, averaged."""
    import json
    from dslearn import dl_m51 as D
    summ = json.loads((C.REPO_ROOT / "modules" / "b7_capstones" / "m51_capstone_deep_learning" / "assets" /
                       "m51_summary.json").read_text(encoding="utf-8"))
    best, ep, r = summ["best"], int(summ["epochs"]), float(summ["r"])
    kw = dict(dropout=best["dropout"], use_card=best["use_card"], widths=tuple(best["widths"]))
    F = D.NUM_FEATURES
    pre = C.make_preprocessor(F).fit(tr[F])
    Xt = pre.transform(tr[F]).astype("float32")
    ms = [D.fit_mlp(Xt, D.card_index(tr), tr[C.TARGET].to_numpy(), r, seed=100 + s, epochs=ep, **kw)[0]
          for s in range(int(summ["n_seeds"]))]
    def predict(d):
        X = pre.transform(d[F]).astype("float32")
        return np.mean([D.prior_correct(D.predict(m, X, D.card_index(d)), r) for m in ms], axis=0)
    return predict
def refit_m46_single(tr, extra):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    c = [extra["feature"]]
    m = make_pipeline(C.make_preprocessor(c), LogisticRegression(max_iter=3000)).fit(tr[c], tr[C.TARGET])
    return lambda d: m.predict_proba(d[c])[:, 1]
def refit_m46_topk(tr, extra):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    c = list(extra["columns"])
    m = make_pipeline(C.make_preprocessor(c), LogisticRegression(C=float(extra["C"]), max_iter=3000)).fit(tr[c], tr[C.TARGET])
    return lambda d: m.predict_proba(d[c])[:, 1]
def refit_no_screen(tr, extra):
    return lambda d: np.zeros(len(d))
REFIT = {"Bayesian logistic (Laplace)": refit_m47_bayes, "lightgbm + neighbours": refit_m48_lgb, "svm rbf platt": refit_m49_svm,
         "xgboost + anomaly scores": refit_m50_hybrid, "keras MLP seed ensemble": refit_m51_mlp,
         "single limit": refit_m46_single, "logistic top-k": refit_m46_topk, "no screen": refit_no_screen}
# ---------------------------------------------------------------- comparisons
def boot_indices(lots, wafers, n_boot: int = 2000, seed: int = 0) -> list[np.ndarray]:
    """Two-stage bootstrap (m47/m48): draw the lots with replacement, then the wafers of each drawn lot.
    The same replicates are used for every model, so model differences are PAIRED."""
    rng = np.random.default_rng(seed)
    lots, wafers = np.asarray(lots), np.asarray(wafers)
    ul = np.unique(lots)
    groups = {l: [np.flatnonzero(wafers == w) for w in np.unique(wafers[lots == l])] for l in ul}
    out = []
    for _ in range(n_boot):
        idx = []
        for l in rng.choice(ul, len(ul), replace=True):
            ws = groups[l]
            idx += [ws[k] for k in rng.integers(0, len(ws), len(ws))]
        out.append(np.concatenate(idx))
    return out
def boot_metrics(y, P: dict, T: dict, idx: list[np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    """{model: {'ap': array, 'cost': array}} over the bootstrap replicates (cost at the frozen threshold)."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y).astype(int)
    out = {}
    for k, p in P.items():
        p = np.asarray(p, float)
        rej = p >= T[k]
        ap, cost = np.empty(len(idx)), np.empty(len(idx))
        for b, ii in enumerate(idx):
            yy = y[ii]
            ap[b] = average_precision_score(yy, p[ii]) if 0 < yy.sum() < len(yy) else np.nan
            cost[b] = C.COST_ESCAPE * np.sum(~rej[ii] & (yy == 1)) + C.COST_OVERKILL * np.sum(rej[ii] & (yy == 0))
        out[k] = {"ap": ap, "cost": cost}
    return out
def mcnemar(a, b) -> dict:
    """Exact McNemar test of paired 0/1 vectors a, b: n01 = a=0,b=1 and n10 = a=1,b=0;
    under H0 n10 ~ Binomial(n01 + n10, 1/2). Returns n01, n10, chi2 (continuity-corrected) and the exact p."""
    from scipy.stats import binomtest
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    n = n01 + n10
    p = float(binomtest(n10, n, 0.5).pvalue) if n else 1.0
    chi2 = float((abs(n01 - n10) - 1) ** 2 / n) if n else 0.0
    return {"n01": n01, "n10": n10, "chi2_cc": chi2, "p_exact": p}
def reliability(y, p, n_bins: int = 8) -> pd.DataFrame:
    """Quantile bins of p: mean predicted vs observed fail rate and the count per bin."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return pd.DataFrame({"p_mean": [p.mean()], "y_rate": [y.mean()], "n": [len(y)]})
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size"))
def ece(y, p, n_bins: int = 8) -> float:
    """Expected calibration error = sum_b n_b/n |mean p_b - fail rate_b| over quantile bins."""
    t = reliability(y, p, n_bins)
    return float(np.sum(t["n"] / t["n"].sum() * np.abs(t["p_mean"] - t["y_rate"])))
def psi(ref, new, n_bins: int = 10) -> float:
    """Population-stability index of a score: bins = deciles of the reference; PSI = sum (q - r) ln(q / r).
    Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 shifted."""
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(new, edges)[0] / len(new)
    r, q = np.clip(r, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - r) * np.log(q / r)))
def conformal_sets(y_cal, p_cal, p_new, alpha: float = 0.1) -> tuple[np.ndarray, np.ndarray, dict]:
    """Mondrian (class-conditional) split conformal for a binary score (m44). Non-conformity of class c: 1 - p(c).
    For each class the (1 - alpha) conformal quantile of the calibration dies of that class; a new die gets c in its
    set when 1 - p(c) <= q_c. Returns (has_pass, has_fail) boolean arrays for p_new and the quantiles."""
    y, p, pn = np.asarray(y_cal).astype(int), np.asarray(p_cal, float), np.asarray(p_new, float)
    q = {}
    for c in (0, 1):
        s = np.sort(1 - (p[y == c] if c == 1 else 1 - p[y == c]))
        k = int(np.ceil((len(s) + 1) * (1 - alpha))) - 1
        q[c] = float(s[min(k, len(s) - 1)])
    has_fail = (1 - pn) <= q[1]
    has_pass = pn <= q[0]
    return has_pass, has_fail, q
def coverage(y, has_pass, has_fail) -> dict:
    """Share of dies whose true class is inside the set: overall, for the fails and for the passes."""
    y = np.asarray(y).astype(int)
    hit = np.where(y == 1, has_fail, has_pass)
    return {"all": float(hit.mean()), "fail": float(hit[y == 1].mean()) if (y == 1).any() else float("nan"),
            "pass": float(hit[y == 0].mean()), "both": float((has_pass & has_fail).mean())}
