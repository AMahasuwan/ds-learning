"""Helpers of the m48 capstone (trees & boosting) on the shared problem of dslearn/capstone.py.
Imports only dslearn/capstone.py from the course (never edits it). Used by scripts/make_m48.py and
app/pages/48_capstone_trees_boosting.py.
Contents
    NB_COLS, add_neighbours        label-free 8-neighbour means of the leakage, contact and Idd tests
    feature_sets()                 the two feature lists: WS only, WS + neighbour means (leak trap never in)
    tree_preprocessor(features)    make_preprocessor without scaling (trees are invariant to monotone scaling)
    output_names(pre, features)    column names after the preprocessor (log10_ prefix, _missing indicators)
    pick_device()                  'cuda' if xgboost can train on the GPU, else 'cpu' (printed, never silent)
    tree_rules(tree, names)        every root-to-leaf rule of a fitted DecisionTreeClassifier, with counts
    simplify_rule(path)            merge repeated tests on one feature into the tightest bound
    rule_mask / survivor_steps     apply a rule step by step (survivor view: dies kept after each step)
    lot_bootstrap / wafer_bootstrap
                                   percentile CIs of AP and cost by resampling whole lots / wafers within lots
    reason_codes(phi, names, k)    the k most negative and most positive SHAP contributions of each die
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dslearn import capstone as C
NB_COLS = ["ileak_io_na", "ileak_vdd_na", "rcont_ohm", "idd_q_ma"]
def add_neighbours(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """df plus the columns c_nb = mean of c over the up-to-8 wafer neighbours (C.neighbour_features)."""
    nb = C.neighbour_features(df, cols or NB_COLS)
    out = pd.concat([df, nb], axis=1)
    out.attrs = dict(df.attrs)
    return out
def feature_sets() -> dict[str, list[str]]:
    """{'WS only': C.FEATURES, 'WS + neighbours': C.FEATURES + NB means}. ft_idd_ma is never included."""
    sets = {"WS only": list(C.FEATURES), "WS + neighbours": list(C.FEATURES) + [c + "_nb" for c in NB_COLS]}
    for v in sets.values():
        assert not set(v) & set(C.LEAK_COLUMNS)
    return sets
def tree_preprocessor(features: list[str]):
    """C.make_preprocessor with scale=False. The neighbour leakage means are already log10 averages
    (C.neighbour_features), so only the raw leakages are logged here."""
    return C.make_preprocessor(features, log_features=[c for c in C.LOG_FEATURES if c in features], scale=False)
def output_names(pre, features: list[str]) -> list[str]:
    """Names of the preprocessor output columns: log10_<c> for log-scale columns (the logged leakages and the
    neighbour leakage means), then <c>_missing indicators."""
    logs = set(c for c in features if c in C.LOG_FEATURES or c[:-3] in C.LOG_FEATURES and c.endswith("_nb"))
    names = [("log10_" + c) if c in logs else c for c in features]
    ind = pre.named_steps["impute"].indicator_
    if ind is not None:
        names += [features[i] + "_missing" for i in ind.features_]
    return names
def pick_device() -> str:
    """'cuda' when xgboost can fit a tiny model on the GPU, else 'cpu'. The caller prints the result."""
    import xgboost as xgb
    try:
        xgb.XGBClassifier(n_estimators=2, device="cuda").fit(np.random.rand(64, 2), np.arange(64) % 2)
        return "cuda"
    except Exception:  # noqa: BLE001
        return "cpu"
def simplify_rule(path) -> list:
    """Merge repeated tests on the same feature and side into the tightest one (x > 449 AND x > 457 -> x > 457),
    keeping the order of first appearance. The set of dies inside the rule is unchanged."""
    out: dict = {}
    for f, op, thr in path:
        k = (f, op)
        out[k] = thr if k not in out else (min(out[k], thr) if op == "<=" else max(out[k], thr))
    return [(f, op, t) for (f, op), t in out.items()]
def tree_rules(tree, names: list[str]) -> pd.DataFrame:
    """One row per leaf of a fitted sklearn decision tree: rule (list of (feature, op, threshold)), text,
    n (training dies), fails, fail_rate. Sorted by fail rate, highest first."""
    t = tree.tree_
    rows = []
    def walk(node, path):
        if t.children_left[node] == -1:
            n = int(t.n_node_samples[node])
            val = t.value[node][0]
            rate = float(val[1] / val.sum()) if val.sum() > 0 else 0.0
            rule = simplify_rule(path)
            rows.append({"leaf": node, "rule": rule, "n": n, "fails": int(round(rate * n)), "fail_rate": rate,
                         "text": " AND ".join(f"{f} {op} {thr:.4g}" for f, op, thr in rule) or "(all dies)"})
            return
        f, thr = names[t.feature[node]], float(t.threshold[node])
        walk(t.children_left[node], path + [(f, "<=", thr)])
        walk(t.children_right[node], path + [(f, ">", thr)])
    walk(0, [])
    return pd.DataFrame(rows).sort_values(["fail_rate", "n"], ascending=[False, False]).reset_index(drop=True)
def rule_mask(Z: np.ndarray, names: list[str], rule) -> np.ndarray:
    """Boolean mask of the rows of the preprocessed matrix Z that satisfy every step of the rule."""
    m = np.ones(len(Z), bool)
    for f, op, thr in rule:
        v = Z[:, names.index(f)]
        m &= (v <= thr) if op == "<=" else (v > thr)
    return m
def survivor_steps(Z: np.ndarray, y, names: list[str], rule) -> pd.DataFrame:
    """Survivor table of a screening rule: after each step, the dies still inside the rule (the rejected group
    grows narrower). Columns: step, condition, total, fail, pass, fail_rate, capture (share of all fails)."""
    y = np.asarray(y).astype(int)
    m = np.ones(len(Z), bool)
    rows = []
    for k, (f, op, thr) in enumerate(rule, 1):
        v = Z[:, names.index(f)]
        m &= (v <= thr) if op == "<=" else (v > thr)
        nf = int(y[m].sum())
        rows.append({"step": k, "condition": f"{f} {op} {thr:.4g}", "total": int(m.sum()), "fail": nf,
                     "pass": int(m.sum()) - nf, "fail_rate": nf / max(int(m.sum()), 1),
                     "capture": nf / max(int(y.sum()), 1)})
    return pd.DataFrame(rows)
def _ci(vals, level):
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
def _boot(y, p, threshold, groups_rows, rng, n_boot, level):
    from sklearn.metrics import average_precision_score
    aps, costs = [], []
    for _ in range(n_boot):
        idx = np.concatenate([groups_rows[i] for i in rng.integers(len(groups_rows), size=len(groups_rows))])
        yy, pp = y[idx], p[idx]
        if 0 < yy.sum() < len(yy):
            aps.append(average_precision_score(yy, pp))
        rej = pp >= threshold
        costs.append(C.COST_ESCAPE * int(np.sum(~rej & (yy == 1))) + C.COST_OVERKILL * int(np.sum(rej & (yy == 0))))
    return {"ap_ci": _ci(aps, level), "cost_ci": _ci(costs, level), "n_boot": n_boot}
def lot_bootstrap(y, p, lots, threshold: float, n_boot: int = 1000, seed: int = 0, level: float = 0.9) -> dict:
    """Resample whole lots with replacement (the unit a screen is deployed on), recompute AP and the cost at
    the fixed threshold. Returns {'ap_ci': (lo, hi), 'cost_ci': (lo, hi), 'n_boot'} (percentile intervals).
    With only 3 validation lots the interval is coarse (10 distinct resamples) but honest about lot shift."""
    y, p, lots = np.asarray(y).astype(int), np.asarray(p, float), np.asarray(lots)
    rows = [np.flatnonzero(lots == g) for g in sorted(set(lots.tolist()))]
    return _boot(y, p, threshold, rows, np.random.default_rng(seed), n_boot, level)
def wafer_bootstrap(y, p, lots, wafers, threshold: float, n_boot: int = 1000, seed: int = 0,
                    level: float = 0.9) -> dict:
    """Two-stage cluster bootstrap: resample lots, then wafers within each drawn lot (finer than lots alone)."""
    from sklearn.metrics import average_precision_score
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    lots, wafers = np.asarray(lots), np.asarray(wafers)
    rng = np.random.default_rng(seed)
    by_lot = {g: [np.flatnonzero(wafers == w) for w in sorted(set(wafers[lots == g].tolist()))]
              for g in sorted(set(lots.tolist()))}
    names = list(by_lot)
    aps, costs = [], []
    for _ in range(n_boot):
        parts = []
        for g in rng.choice(names, size=len(names)):
            ws = by_lot[g]
            parts += [ws[i] for i in rng.integers(len(ws), size=len(ws))]
        idx = np.concatenate(parts)
        yy, pp = y[idx], p[idx]
        if 0 < yy.sum() < len(yy):
            aps.append(average_precision_score(yy, pp))
        rej = pp >= threshold
        costs.append(C.COST_ESCAPE * int(np.sum(~rej & (yy == 1))) + C.COST_OVERKILL * int(np.sum(rej & (yy == 0))))
    return {"ap_ci": _ci(aps, level), "cost_ci": _ci(costs, level), "n_boot": n_boot}
def reason_codes(phi: np.ndarray, names: list[str], k: int = 3) -> pd.DataFrame:
    """For each row of SHAP values phi (log-odds): 'down' = the k features that pulled the FT-fail score down
    most (why an escape looked good), 'up' = the k that pushed it up most."""
    rows = []
    for r in np.asarray(phi):
        o = np.argsort(r)
        rows.append({"down": ", ".join(f"{names[j]} ({r[j]:+.2f})" for j in o[:k]),
                     "up": ", ".join(f"{names[j]} ({r[j]:+.2f})" for j in o[::-1][:k])})
    return pd.DataFrame(rows)
def plot_survivor(Z: np.ndarray, y, names: list[str], rule, lots=None, colors=("#0072B2", "#D55E00", "#009E73")):
    """Survivor / step view of a screening rule on a set of dies (one panel per step).
    x = die index (row order, lot boundaries dotted), y = the step's parameter for the dies still inside the
    rule before this step, dashed line = the split threshold, shaded = the side kept by the rule. Each panel
    title gives total / pass / fail / fail rate / capture of the dies kept after the step. Returns the figure."""
    import matplotlib.pyplot as plt
    y = np.asarray(y).astype(int)
    n_fail = max(int(y.sum()), 1)
    k = max(len(rule), 1)
    fig, axes = plt.subplots(1, k, figsize=(3.4 * k, 3.1), squeeze=False)
    idx = np.arange(len(Z))
    alive = np.ones(len(Z), bool)
    for ax, (f, op, thr) in zip(axes[0], rule):
        v = Z[:, names.index(f)]
        good, bad = alive & (y == 0), alive & (y == 1)
        ax.scatter(idx[good], v[good], s=2, color=colors[0], alpha=0.35, label="FT pass")
        ax.scatter(idx[bad], v[bad], s=10, color=colors[1], label="FT fail")
        lo, hi = np.nanmin(v[alive]), np.nanmax(v[alive])
        pad = 0.05 * (hi - lo + 1e-9)
        ax.set_ylim(lo - pad, hi + pad)
        ax.axhline(thr, color="k", ls="--", lw=1)
        if op == ">":
            ax.axhspan(thr, hi + pad, color=colors[2], alpha=0.12)
        else:
            ax.axhspan(lo - pad, thr, color=colors[2], alpha=0.12)
        if lots is not None:
            la = np.asarray(lots)
            for b in np.flatnonzero(la[1:] != la[:-1]) + 0.5:
                ax.axvline(b, color="0.5", ls=":", lw=0.8)
        alive = alive & ((v <= thr) if op == "<=" else (v > thr))
        nt, nf = int(alive.sum()), int(y[alive].sum())
        ax.set_title(f"{f} {op} {thr:.3g}\nn={nt} pass={nt - nf} fail={nf}\nrate={nf / max(nt, 1):.1%} "
                     f"capture={nf / n_fail:.1%}", fontsize=8)
        ax.set_xlabel("die index (lot order)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig
