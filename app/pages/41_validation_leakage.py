"""m41 Validation & leakage: bias-variance trade-off, the variance of a k-fold estimate (correlated folds),
random vs GroupKFold by lot, time-ordered splits under drift, a live leakage lab (target leakage, preprocessing,
retests, feature selection, same lot) and the selection bias that nested CV removes. Data: dslearn/data_m41_m42.py."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m41_m42 import bias_variance_sim, noise_table, true_curve, ws_ft_lots  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m41_validation_leakage", "m41 Validation & leakage explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A screening model is trained on lots that are already tested and then used on **lots that do not exist "
        "yet**. Validation must imitate that: the held-out data has to be *as new to the model* as a future lot. "
        "On test data a random split of dies is almost never that: dies share **wafers and lots**, lots arrive "
        "**in time order** and drift, a die can appear **twice** (retests), and some columns are only known "
        "**after** final test. Each of these makes a random cross-validation score look better than reality.\n\n"
        r"The error we want splits into $\sigma^2 + \text{bias}^2 + \text{variance}$ (step 1); a k-fold CV estimate "
        "of it is itself noisy, and its folds are correlated (step 2); the split must group by lot (step 3) and "
        "respect time (step 4); and any step that looks at the labels outside the training fold leaks (steps 5-6).\n\n"
        "**Analogy:** an exam made of questions the student already saw in homework measures memory, not "
        "understanding. A random split of dies is that exam: the lot mates of every test die were in the homework.\n\n"
        "**The data here.** `ws_ft_lots`: 12 lots in time order x 4 wafers x 120 dies, about 3 % FT fails, a "
        "hidden fail effect per lot, a lot fingerprint (chuck temperature, small vref / Idd offsets), optional "
        "process drift, retest copies and an FT-measured column `ft_idd_ma`.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: raise the **polynomial degree** -> bias falls, variance rises, the test error has a minimum "
        "-> validation exists to find it.\n"
        r"2. Step 2: raise the **fold correlation** $\rho$ -> the true sd of the CV estimate grows while the naive "
        "SE does not -> the naive error bar is too narrow.\n"
        "3. Step 3: raise the **lot effect** -> the random-split AUC stays high, the GroupKFold AUC and the true "
        "new-lot AUC fall -> random folds are optimistic.\n"
        "4. Step 4: raise the **drift** -> only forward chaining tracks the future lots.\n"
        "5. Step 5: pick each **leak** -> compare the leaky and the honest score.\n"
        "6. Step 6: raise the **number of candidates** -> the best CV score on pure noise climbs above 0.5, the "
        "nested score stays near 0.5.")
use_style()
# ---------------------------------------------------------------- step 1
@st.cache_data
def bias_variance(n: int, noise: float):
    xs, ys = bias_variance_sim(n=n, noise_sd=noise, n_sets=150, seed=0)
    x0 = np.linspace(-1.9, 1.9, 100)
    f0 = true_curve(x0)
    rows = []
    for d in range(1, 11):
        P = np.array([np.polyval(np.polyfit(xs[s], ys[s], d), x0) for s in range(len(xs))])
        rows.append((d, np.mean((P.mean(0) - f0) ** 2), np.mean(P.var(0)), P[:20]))
    return x0, f0, rows
with step_card("Bias-variance trade-off: why a model needs validation", 1):
    _chart1, _ctl1, _notes1 = demo_block("41_validation_leakage_1")
    c1 = c2 = c3 = _ctl1
    deg = c1.slider("polynomial degree", 1, 10, 3, help="Flexibility of the fit. Low = rigid (bias), high = wiggly (variance).")
    noise = c2.slider("noise sd sigma", 0.05, 0.8, 0.3, step=0.05, help="Measurement noise of each point (irreducible).")
    n_pts = c3.slider("points per training set", 15, 200, 40, step=5, help="More data lowers the variance, not the bias.")
    x0, f0, rows = bias_variance(n_pts, noise)
    b2, var, P = rows[deg - 1][1], rows[deg - 1][2], rows[deg - 1][3]
    live_equation(
        symbolic=rf"\operatorname{{Err}} = {sym('s', r'\sigma^2', 7)} + {sym('b', r'\text{{bias}}^2', 1)} + {sym('v', r'\text{{variance}}', 0)}",
        substituted=rf"\operatorname{{Err}} = {val(noise ** 2, '.3f', 7)} + {val(b2, '.4f', 1)} + {val(var, '.4f', 0)}",
        result=rf"\operatorname{{Err}} = {noise ** 2 + b2 + var:.4f}\quad(\text{{degree }}{deg})",
        title="Expected squared error on a new die (averaged over training sets and x)")
    param_legend([(r"\sigma^2", "noise variance: no model removes it", f"{noise ** 2:.3f}", 7),
                  (r"\text{bias}^2", "squared distance of the average fit to the truth", f"{b2:.4f}", 1),
                  (r"\text{variance}", "spread of the fit over training sets", f"{var:.4f}", 0)])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for p in P:
        axes[0].plot(x0, p, color=PARAM_COLORS[0], alpha=0.25, lw=1)
    axes[0].plot(x0, f0, "k--", lw=1.5, label="true curve f(x)")
    axes[0].set(ylim=(-2.5, 2.5), xlabel="x", ylabel="fit", title=f"20 fits of degree {deg}")
    axes[0].legend(fontsize=8)
    ds = np.arange(1, 11)
    B = np.array([r[1] for r in rows])
    V = np.array([r[2] for r in rows])
    axes[1].plot(ds, B, "o-", color=PARAM_COLORS[1], label="bias^2")
    axes[1].plot(ds, V, "o-", color=PARAM_COLORS[0], label="variance")
    axes[1].plot(ds, noise ** 2 + B + V, "o-", color=PARAM_COLORS[2], label="total error")
    axes[1].axhline(noise ** 2, color=PARAM_COLORS[7], ls=":", label="sigma^2")
    axes[1].axvline(deg, color="k", lw=0.8)
    axes[1].set(xlabel="degree", ylabel="error", yscale="log", title="decomposition vs degree")
    axes[1].legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption(f"How to read this chart: left, 20 fits from 20 training sets (blue) around the true curve (dashed). "
               f"Right, the three error parts against the degree (log scale). The lowest total error is at degree "
               f"{int(ds[np.argmin(B + V)])} for these settings.")
# ---------------------------------------------------------------- step 2
with step_card("The k-fold estimate is noisy, and its folds are correlated", 2):
    _chart2, _ctl2, _notes2 = demo_block("41_validation_leakage_2")
    c1 = c2 = c3 = _ctl2
    K = c1.slider("number of folds K", 2, 20, 5, help="5 or 10 is the usual choice; more folds = more fits.")
    rho = c2.slider("fold correlation rho", 0.0, 0.9, 0.2, step=0.05,
                    help="How strongly the fold errors move together (shared training rows, same sample).")
    s_e = c3.slider("sd of one fold error sigma_e", 0.01, 0.2, 0.05, step=0.01, help="Spread of a single fold's score.")
    v_true = s_e ** 2 / K + (K - 1) / K * rho * s_e ** 2
    live_equation(
        symbolic=rf"\operatorname{{Var}}\big(\widehat{{\operatorname{{Err}}}}_{{CV}}\big) = \frac{{{sym('s', r'\sigma_e^2', 0)}}}{{{sym('K', 'K', 1)}}}"
                 rf" + \frac{{{sym('K', 'K', 1)}-1}}{{{sym('K', 'K', 1)}}}\,{sym('r', r'\rho', 2)}\,{sym('s', r'\sigma_e^2', 0)}",
        substituted=rf"= \frac{{{val(s_e ** 2, '.4f', 0)}}}{{{val(K, '.0f', 1)}}} + \frac{{{val(K - 1, '.0f', 1)}}}{{{val(K, '.0f', 1)}}}"
                    rf"\cdot{val(rho, '.2f', 2)}\cdot{val(s_e ** 2, '.4f', 0)}",
        result=rf"\text{{sd}} = {np.sqrt(v_true):.4f}\quad\text{{vs naive }}\sigma_e/\sqrt K = {s_e / np.sqrt(K):.4f}",
        title="Variance of the K-fold CV estimate (equal folds)")
    Ks = np.arange(2, 21)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(Ks, np.sqrt(s_e ** 2 / Ks + (Ks - 1) / Ks * rho * s_e ** 2), color=PARAM_COLORS[2], label="true sd (with rho)")
    ax.plot(Ks, s_e / np.sqrt(Ks), color=PARAM_COLORS[7], ls="--", label="naive SE sigma_e / sqrt(K)")
    ax.axhline(np.sqrt(rho) * s_e, color=PARAM_COLORS[2], ls=":", label="floor sqrt(rho) sigma_e")
    ax.axvline(K, color="k", lw=0.8)
    ax.set(xlabel="K", ylabel="sd of the CV estimate")
    ax.legend(fontsize=8)
    _chart2.pyplot(fig)
    plt.close(fig)
    _notes2.caption("How to read this chart: with correlated folds more folds do not shrink the error bar below the "
               "dotted floor, while the naive SE keeps falling. In the lesson rho is measured on 200 samples and "
               "the formula matches the observed spread exactly.")
# ---------------------------------------------------------------- shared models
def xgb_model():
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, tree_method="hist", n_jobs=4, random_state=0)
def mean_auc(make, X, y, splits):
    return float(np.mean([roc_auc_score(y[te], make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) for tr, te in splits]))
LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))  # noqa: E731
# ---------------------------------------------------------------- step 3
@st.cache_data
def lot_gap(lot_sd: float, model: str):
    df = ws_ft_lots(lot_sd=lot_sd, seed=0)
    F = df.attrs["features"]
    X, y, g = df[F].to_numpy(), df["ft_fail"].to_numpy(), df["lot"].to_numpy()
    make = xgb_model if model.startswith("gradient") else LR
    r = mean_auc(make, X, y, StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    gr = mean_auc(make, X, y, GroupKFold(6).split(X, y, g))
    dn = ws_ft_lots(lot_sd=lot_sd, seed=1)
    new = float(roc_auc_score(dn["ft_fail"], make().fit(X, y).predict_proba(dn[F].to_numpy())[:, 1]))
    return r, gr, new
with step_card("Random KFold vs GroupKFold by lot, against new lots", 3):
    _chart3, _ctl3, _notes3 = demo_block("41_validation_leakage_3")
    c1 = c2 = _ctl3
    lot_sd = c1.select_slider("lot effect sd tau (log-odds)", options=[0.0, 0.5, 1.0, 1.5, 2.0], value=1.5,
                              help="How much the FT fail rate varies from lot to lot for reasons the WS tests do not see.")
    model = c2.radio("model", ["gradient boosting (depth 3)", "logistic regression"], horizontal=True,
                     help="Boosting can learn a lot fingerprint (chuck temperature); a linear model much less.")
    r, gr, new = lot_gap(lot_sd, model)
    fig, ax = plt.subplots(figsize=(7, 3))
    names = ["random StratifiedKFold(5)", "GroupKFold(6) by lot", "truth: 12 new lots"]
    ax.barh(names, [r, gr, new], color=[PARAM_COLORS[1], PARAM_COLORS[0], PARAM_COLORS[7]])
    for i, v in enumerate([r, gr, new]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set(xlim=(0.5, 1.0), xlabel="AUC")
    ax.invert_yaxis()
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption("How to read this chart: the bars are the mean fold AUC of each validation scheme and the AUC of "
               "the model fitted on all 12 lots and scored on 12 freshly generated lots. Closer to the grey bar "
               "is more honest.")
    msg = f"Optimistic gap random - grouped = {r - gr:+.3f} AUC."
    callout("warning" if r - gr > 0.01 else "info",
            msg + (" Random folds reward learning the lots." if r - gr > 0.01 else " With no lot effect both schemes agree."))
# ---------------------------------------------------------------- step 4
@st.cache_data
def time_split(drift: float):
    d = ws_ft_lots(lot_sd=0.5, drift=drift, seed=0)
    F = d.attrs["features"]
    X, y, s = d[F].to_numpy(), d["ft_fail"].to_numpy(), d["lot_seq"].to_numpy()
    p, fu = s < 8, s >= 8
    Xp, yp, sp = X[p], y[p], s[p]
    fc = [(np.where(sp < m)[0], np.where(sp == m)[0]) for m in range(4, 8)]
    est = {"random StratifiedKFold(5)": mean_auc(xgb_model, Xp, yp, StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, yp)),
           "GroupKFold(4) by lot": mean_auc(xgb_model, Xp, yp, GroupKFold(4).split(Xp, yp, sp)),
           "forward chaining": mean_auc(xgb_model, Xp, yp, fc)}
    truth = float(roc_auc_score(y[fu], xgb_model().fit(Xp, yp).predict_proba(X[fu])[:, 1]))
    rate = d.groupby("lot_seq")["log_ileak_ws"].mean().to_numpy()
    return est, truth, rate
with step_card("Time-ordered splits under process drift", 4):
    _chart4, _ctl4, _notes4 = demo_block("41_validation_leakage_4")
    drift = _ctl4.select_slider("process drift", options=[0.0, 0.5, 1.0, 1.5], value=1.0,
                             help="0 = stable process. Above 0 the leakage test drifts up and loses predictive weight "
                                  "over the 12 lots (concept drift).")
    est, truth, rate = time_split(drift)
    c1, c2 = st.columns([3, 2])
    with c1:
        tab = pd.DataFrame({"AUC": list(est.values()) + [truth]}, index=list(est) + ["truth: lots 9-12"])
        st.dataframe(tab.round(3), width="stretch")
        st.caption("Estimates use lots 1-8 only; the truth is the model fitted on lots 1-8 scored on lots 9-12.")
    with c2:
        fig, ax = plt.subplots(figsize=(4, 2.8))
        ax.plot(np.arange(1, 13), rate, "o-", color=PARAM_COLORS[0])
        ax.axvspan(8.5, 12.5, color=PARAM_COLORS[5], alpha=0.25)
        ax.set(xlabel="lot (time order)", ylabel="mean log leakage")
        _chart4.pyplot(fig)
        plt.close(fig)
        _notes4.caption("How to read this chart: lot means of the leakage test; the shaded lots are the future.")
    best = min(est, key=lambda k: abs(est[k] - truth))
    callout("info", f"Closest estimate to the future: {best} (error {est[best] - truth:+.3f}).")
# ---------------------------------------------------------------- step 5
LEAKS = ["target leakage: an FT-measured column", "scaler fitted on all data", "target encoding fitted on all data",
         "retests across folds", "feature selection outside CV", "same lot in train and test"]
@st.cache_data
def leak_demo(kind: str):
    df = ws_ft_lots(lot_sd=1.5, seed=0)
    F = df.attrs["features"]
    X, y, g = df[F].to_numpy(), df["ft_fail"].to_numpy(), df["lot"].to_numpy()
    gk = GroupKFold(6)
    if kind.startswith("target leakage"):
        ok = cross_val_score(LR(), X, y, groups=g, cv=gk, scoring="roc_auc").mean()
        bad = cross_val_score(LR(), np.c_[X, df["ft_idd_ma"]], y, groups=g, cv=gk, scoring="roc_auc").mean()
        note = "ft_idd_ma is measured at final test: it is partly the outcome. Single-column AUC scan flags it (about 0.97)."
    elif kind.startswith("scaler"):
        ok = cross_val_score(LR(), X, y, groups=g, cv=gk, scoring="roc_auc").mean()
        Z = (X - X.mean(0)) / X.std(0)
        bad = cross_val_score(LogisticRegression(max_iter=2000), Z, y, groups=g, cv=gk, scoring="roc_auc").mean()
        note = "Means and sds barely move with the test rows, so this leak is tiny here; it still belongs in a Pipeline."
    elif kind.startswith("target encoding"):
        key = (df["wafer"] + "_" + (df["x"] // 2).astype(str) + "_" + (df["y"] // 2).astype(str)).to_numpy()
        def enc(ktr, ytr, kte, prior):
            return pd.Series(kte).map(pd.Series(ytr).groupby(ktr).mean()).fillna(prior).to_numpy()
        allenc = enc(key, y, key, y.mean())
        bads, oks = [], []
        for tr, te in gk.split(X, y, g):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            A = lambda i, e: np.c_[(X[i] - mu) / sd, e]  # noqa: E731
            m = LogisticRegression(max_iter=2000).fit(A(tr, allenc[tr]), y[tr])
            bads.append(roc_auc_score(y[te], m.predict_proba(A(te, allenc[te]))[:, 1]))
            m = LogisticRegression(max_iter=2000).fit(A(tr, enc(key[tr], y[tr], key[tr], y[tr].mean())), y[tr])
            oks.append(roc_auc_score(y[te], m.predict_proba(A(te, enc(key[tr], y[tr], key[te], y[tr].mean())))[:, 1]))
        ok, bad = np.mean(oks), np.mean(bads)
        note = "Reticle-field fail rate (about 4 dies per key) computed with every label: the test die's own label is in its feature."
    elif kind.startswith("retests"):
        d = ws_ft_lots(lot_sd=1.5, retest_frac=0.3, seed=0)
        Xr, yr = d[F].to_numpy(), d["ft_fail"].to_numpy()
        rf = lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=1, n_jobs=4, random_state=0)  # noqa: E731
        bad = mean_auc(rf, Xr, yr, StratifiedKFold(5, shuffle=True, random_state=0).split(Xr, yr))
        ok = mean_auc(rf, Xr, yr, GroupKFold(5).split(Xr, yr, d["die_id"].to_numpy()))
        note = "30 % of dies appear twice; a random forest with 1-die leaves recognises the retest copy of a test die."
    elif kind.startswith("feature selection"):
        Xs, ys = noise_table(n=200, p=2000, seed=1)
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        cols = SelectKBest(f_classif, k=20).fit(Xs, ys).get_support(indices=True)
        bad = cross_val_score(LogisticRegression(max_iter=1000), Xs[:, cols], ys, cv=cv, scoring="roc_auc").mean()
        ok = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), Xs, ys,
                             cv=cv, scoring="roc_auc").mean()
        note = "Pure noise (truth AUC 0.5): the 20 columns were chosen with the labels of the test folds."
    else:
        bad = mean_auc(xgb_model, X, y, StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
        ok = mean_auc(xgb_model, X, y, gk.split(X, y, g))
        note = "Every lot in both train and test lets boosting learn the lot effect through the lot fingerprint."
    return float(bad), float(ok), note
_chart5, _ctl5, _notes5 = demo_block("41_validation_leakage_5")
with step_card("Leakage lab: the leaky and the honest score of the same model", 5):
    kind = _ctl5.radio("leak", LEAKS, help="Each option runs the leaky and the honest version of the same pipeline.")
    bad, ok, note = leak_demo(kind)
    c1, c2, c3 = st.columns(3)
    c1.metric("leaky AUC", f"{bad:.3f}")
    c2.metric("honest AUC", f"{ok:.3f}")
    c3.metric("inflation", f"{bad - ok:+.3f}")
    st.markdown(note)
    callout("warning" if bad - ok > 0.01 else "info",
            "Leakage only ever makes the validation look better. " +
            ("This leak is large: the leaky number would mislead a screen decision." if bad - ok > 0.01
             else "This one is small here, but the fix (fit inside the fold) costs nothing."))
# ---------------------------------------------------------------- step 6
@st.cache_data
def selection_bias(M: int):
    Xn, yn = noise_table(n=120, p=300, seed=0)
    cand = [np.random.default_rng(j).choice(300, 10, replace=False) for j in range(M)]
    def cvc(cols, Xa, ya):
        s = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xa, ya):
            m = LogisticRegression(max_iter=1000).fit(Xa[tr][:, cols], ya[tr])
            s.append(roc_auc_score(ya[te], m.predict_proba(Xa[te][:, cols])[:, 1]))
        return np.mean(s)
    sc = np.array([cvc(c, Xn, yn) for c in cand])
    outer = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(Xn, yn):
        cb = cand[int(np.argmax([cvc(c, Xn[tr], yn[tr]) for c in cand]))]
        m = LogisticRegression(max_iter=1000).fit(Xn[tr][:, cb], yn[tr])
        outer.append(roc_auc_score(yn[te], m.predict_proba(Xn[te][:, cb])[:, 1]))
    return sc, float(np.mean(outer))
with step_card("Tuning bias and nested cross-validation (pure noise, truth AUC 0.5)", 6):
    M = _ctl5.select_slider("number of candidate models tried", options=[1, 5, 10, 20, 40], value=20,
                         help="Each candidate is a logistic model on a different random set of 10 noise columns.")
    sc, nested = selection_bias(M)
    s = float(sc.std(ddof=1)) if M > 1 else 0.0
    live_equation(
        symbolic=rf"E\big[\max_j \widehat{{\text{{AUC}}}}_j\big] - 0.5 \approx {sym('s', 's', 0)}\sqrt{{2\ln {sym('M', 'M', 1)}}}",
        substituted=rf"{val(s, '.3f', 0)}\sqrt{{2\ln {val(M, '.0f', 1)}}}",
        result=rf"\approx {s * np.sqrt(2 * np.log(M)):.3f}\quad(\text{{observed best }}{sc.max():.3f},\ \text{{nested }}{nested:.3f})",
        title="Selection bias of the best of M equally useless candidates")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.scatter(sc, np.zeros_like(sc), color=PARAM_COLORS[0], alpha=0.6, label="CV AUC of each candidate")
    ax.axvline(sc.max(), color=PARAM_COLORS[1], label=f"best (reported if not nested) {sc.max():.3f}")
    ax.axvline(nested, color=PARAM_COLORS[2], ls="--", label=f"nested CV {nested:.3f}")
    ax.axvline(0.5, color="k", ls=":", label="truth 0.5")
    ax.set(xlim=(0.3, 0.8), yticks=[], xlabel="AUC")
    ax.legend(fontsize=8, loc="upper left")
    _chart5.pyplot(fig)
    plt.close(fig)
    _notes5.caption("How to read this chart: each dot is one candidate's 5-fold CV AUC. Picking the maximum and reporting "
               "it is optimistic; nested CV scores the whole 'pick the best' procedure on outer folds it never saw.")
key_formula(r"\text{validate on what will be new: } \text{GroupKFold(lot)},\ \text{forward chaining (time)},\ "
            r"\text{everything fitted inside the fold}",
            "The one rule of this module: the test fold must be as new to the model as the lots it will screen.")
with st.expander("Leakage checklist for test-data projects", expanded=False):
    st.markdown(
        "| # | Question | If yes |\n|---|---|---|\n"
        "| 1 | Any feature measured after the decision point (FT readings, bins, retest / rework flags)? | drop it; run a single-column AUC scan |\n"
        "| 2 | Can the same die appear twice (retest, re-probe, merged datalogs)? | de-duplicate or group by die |\n"
        "| 3 | Will the model screen new lots? | GroupKFold / leave-one-lot-out by lot |\n"
        "| 4 | Does the process drift? | forward chaining on lots; keep the latest lots untouched |\n"
        "| 5 | Scaling, imputation, encoding, PCA or resampling fitted outside the fold? | put it in a Pipeline |\n"
        "| 6 | Features selected on all data? | repeat the selection inside each fold |\n"
        "| 7 | Hyperparameters or threshold tuned on the reported folds? | nested CV, or tune early and report late lots |\n"
        "| 8 | Columns that identify the lot (chuck temperature, tester, date)? | expect lot memorisation; validate by lot |\n"
        "| 9 | Test folds without fails? | StratifiedGroupKFold or pooled out-of-fold scoring |\n"
        "| 10 | One number from one split? | report the spread over lots, compare models on the same folds |")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m41 Validation & leakage", [
        {"concept": r"Bias-variance decomposition",
         "formula": r"\operatorname{Err} = \sigma^2 + \text{bias}^2 + \text{var}",
         "ds_role": "Model complexity selection",
         "ds_detail": "Validation picks the flexibility (degree, depth, k) with the lowest estimated error.",
         "elec": "Choose a screen model's depth / regularisation",
         "elec_detail": "Data: WS tests with FT outcome. Decision: the simplest model whose grouped CV score is "
                        "within noise of the best. Pitfall: choosing on the training error."},
        {"concept": r"GroupKFold by lot",
         "formula": r"\operatorname{Err}_{\text{new lot}} \ge \operatorname{Err}_{\text{seen lot}}",
         "ds_role": "Honest generalisation estimate",
         "ds_detail": "Groups never split, so the test folds are unseen groups: the deployment situation.",
         "elec": "WS->FT screen validated on new lots",
         "elec_detail": "Data: dies with lot and wafer ids. Decision: report leave-one-lot-out capture, overkill "
                        "and escapes with their spread. Pitfall: random die folds are optimistic."},
        {"concept": r"Forward chaining in time",
         "formula": r"\text{train lots } 1..m \to \text{test lot } m+1",
         "ds_role": "Validation under drift",
         "ds_detail": "Never trains on the future; estimates the one-step-ahead error.",
         "elec": "Process drift and re-qualification of a screen",
         "elec_detail": "Data: lots in start-date order. Decision: retrain cadence and monitoring limits. "
                        "Pitfall: interpolating between past and future lots."},
        {"concept": r"Leakage (target, preprocessing, duplicates, selection)",
         "formula": r"\text{fit every step inside the training fold}",
         "ds_role": "Pipeline hygiene",
         "ds_detail": "Anything computed from labels or test rows must be refitted per fold (Pipeline).",
         "elec": "FT columns, retests and 'top tests' lists",
         "elec_detail": "Data: merged WS/FT datalogs. Decision: drop FT-measured columns, group retests, select "
                        "tests per fold. Pitfall: AUC 0.99 from a column the screen will never see."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Build the die table (stdf-to-raw-parquet) with lot, wafer, die id, WS tests and the FT target.\n"
        "2. Run the single-column AUC scan and remove every column measured after WS.\n"
        "3. De-duplicate retests, then validate with GroupKFold or leave-one-lot-out by lot, inside a Pipeline.\n"
        "4. If lots span months, add forward chaining and keep the latest lots for one final report.\n"
        "5. Tune with nested CV; choose the threshold on training lots only; report capture, overkill, escapes per lot.")
module_nav("m41_validation_leakage")
