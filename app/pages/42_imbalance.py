"""m42 Class imbalance: base rates, ROC vs precision-recall (AP and its prevalence baseline), the Bayes cost threshold,
the probability shift of resampling and its prior correction, SMOTE, and a DPPM-driven screen with overkill vs escapes.
Data: dslearn/data_m41_m42.ws_ft_lots with about 1 % FT fails."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m41_m42 import ws_ft_lots  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m42_imbalance", "m42 Class imbalance explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "FT fails are rare: 0.5-3 % of dies. That breaks three things. **Metrics:** a screen that rejects nothing "
        "is 99 % accurate. **Decisions:** the default threshold 0.5 is only right when an escape and an overkill "
        r"cost the same; with costs $C_{fn}$ (escape) and $C_{fp}$ (overkill) and calibrated probabilities the best "
        r"threshold is $t^* = C_{fp}/(C_{fp}+C_{fn})$. **Probabilities:** re-balancing (class weights, "
        "under/oversampling, SMOTE) barely changes the ranking of the dies but inflates every probability, so it "
        "must be corrected before probabilities are used for cost or DPPM.\n\n"
        "**Analogy:** a smoke detector in a kitchen. Accuracy counts the quiet days; what matters is how many fires "
        "it catches (capture) and how often it rings for toast (overkill), weighted by what each costs.\n\n"
        "**The data here.** `ws_ft_lots(n_lots=10, wafers_per_lot=5, dies_per_wafer=400, fail_rate=0.01)`: 20000 "
        "dies, lots 1-6 train, 7-8 validation (threshold, calibration), 9-10 test. Step 1 uses ideal binormal scores "
        "so the prevalence can be set freely.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: lower the **prevalence** -> the ROC curve and AUC stay, the PR curve and AP drop toward the "
        "baseline = prevalence -> ROC hides the overkill per fail found.\n"
        r"2. Step 2: raise the **cost ratio** $C_{fn}/C_{fp}$ -> $t^*$ falls and the cost curve's minimum moves with it.\n"
        r"3. Step 3: lower $\beta$ (keep fewer good dies) -> the undersampled model's probabilities inflate; the prior "
        "correction puts the reliability curve back on the diagonal.\n"
        "4. Step 4: change **k** in SMOTE -> synthetic fails fill the space between real fails.\n"
        "5. Step 5: set a **DPPM target** -> the threshold that meets it on the validation lots, and what it does on "
        "the test lots.")
use_style()
# ---------------------------------------------------------------- step 1
@st.cache_data
def binormal(prev: float, dprime: float, n: int = 40000):
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=n) < prev).astype(int)
    y[:3] = 1
    s = rng.normal(0, 1, n) + dprime * y
    fpr, tpr, _ = roc_curve(y, s)
    pr, rc, _ = precision_recall_curve(y, s)
    return y, fpr, tpr, pr, rc, roc_auc_score(y, s), average_precision_score(y, s)
with step_card("ROC vs precision-recall: what the prevalence does", 1):
    _chart1, _ctl1, _notes1 = demo_block("42_imbalance_1")
    c1 = c2 = _ctl1
    prev = c1.select_slider("prevalence pi (FT fail rate)", options=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 0.5],
                            value=0.01, help="Share of fails. Typical FT fail rates are 0.5-3 %.")
    dprime = c2.slider("separation d' (score shift of fails, in sd)", 0.0, 4.0, 2.0, step=0.25,
                       help="How far the fails' scores sit above the good dies'. 0 = useless score.")
    yb, fpr, tpr, pr, rc, auc, ap = binormal(prev, dprime)
    live_equation(
        symbolic=rf"\text{{AP}} = \sum_k (R_k - R_{{k-1}})\,P_k,\qquad P = \frac{{{sym('pi', r'\pi', 1)}\,\text{{TPR}}}}"
                 rf"{{{sym('pi', r'\pi', 1)}\,\text{{TPR}} + (1-{sym('pi', r'\pi', 1)})\,\text{{FPR}}}}",
        substituted=rf"\pi = {val(yb.mean(), '.3f', 1)},\quad d' = {val(dprime, '.2f', 0)}",
        result=rf"\text{{AUC}} = {auc:.3f}\ (\text{{baseline }}0.5),\qquad \text{{AP}} = {ap:.3f}\ (\text{{baseline }}\pi = {yb.mean():.3f})",
        title="Average precision depends on the prevalence; AUC does not")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(fpr, tpr, color=PARAM_COLORS[0])
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set(xlabel="FPR (overkill share)", ylabel="TPR (capture)", title=f"ROC, AUC {auc:.3f}")
    axes[1].plot(rc, pr, color=PARAM_COLORS[1])
    axes[1].axhline(yb.mean(), color=PARAM_COLORS[7], ls=":", label="baseline = prevalence")
    axes[1].set(xlabel="recall (capture)", ylabel="precision", ylim=(0, 1.02), title=f"PR, AP {ap:.3f}")
    axes[1].legend(fontsize=8)
    _chart1.pyplot(fig)
    plt.close(fig)
    acc_none = 1 - yb.mean()
    st.caption(f"How to read this chart: same scores in both panels. Rejecting nothing would be {acc_none:.1%} "
               "accurate. Precision at a given capture falls as fails get rarer, because the same FPR then means "
               "many more overkill dies per fail found.")
# ---------------------------------------------------------------- data + models
@st.cache_data
def fitted():
    df = ws_ft_lots(n_lots=10, wafers_per_lot=5, dies_per_wafer=400, fail_rate=0.01, lot_sd=0.5, seed=3)
    F = ["vref_ws_mv", "log_ileak_ws", "idd_ws_ma", "vos_ws_uv"]
    seq, y = df["lot_seq"].to_numpy(), df["ft_fail"].to_numpy()
    tr, va, te = seq < 6, (seq >= 6) & (seq < 8), seq >= 8
    X = df[F].to_numpy()
    X = np.c_[X, (X[:, 0] - np.median(X[tr, 0])) ** 2]
    Z = (X - X[tr].mean(0)) / X[tr].std(0)
    lr = LogisticRegression(max_iter=5000).fit(Z[tr], y[tr])
    return Z, y, tr, va, te, lr.predict_proba(Z[va])[:, 1], lr.predict_proba(Z[te])[:, 1]
Z, y, tr, va, te, p_va, p_te = fitted()
yv, yt = y[va], y[te]
def cost(p, y_, t, ratio):
    return ratio * int(np.sum((p < t) & (y_ == 1))) + int(np.sum((p >= t) & (y_ == 0)))
# ---------------------------------------------------------------- step 2
with step_card("The Bayes decision rule: the threshold comes from the costs", 2):
    _chart2, _ctl2, _notes2 = demo_block("42_imbalance_2")
    ratio = _ctl2.slider("cost ratio C_fn / C_fp (one escape = how many overkill dies)", 1, 100, 20,
                      help="The course uses 20. 1 = equal costs, where the threshold is 0.5.")
    t_star = 1 / (1 + ratio)
    live_equation(
        symbolic=rf"t^* = \frac{{{sym('fp', 'C_{fp}', 2)}}}{{{sym('fp', 'C_{fp}', 2)} + {sym('fn', 'C_{fn}', 1)}}}",
        substituted=rf"t^* = \frac{{{val(1, '.0f', 2)}}}{{{val(1, '.0f', 2)} + {val(ratio, '.0f', 1)}}}",
        result=rf"t^* = {t_star:.4f}",
        title="Reject a die when its calibrated FT-fail probability is at least t*")
    param_legend([("C_{fp}", "cost of one overkill (good die rejected)", "1", 2),
                  ("C_{fn}", "cost of one escape (fail shipped)", f"{ratio}", 1)])
    grid = np.linspace(0.002, 0.6, 300)
    obs = np.array([cost(p_te, yt, t, ratio) for t in grid])
    expc = np.array([np.sum(np.where(p_te >= t, 1 - p_te, ratio * p_te)) for t in grid])
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(grid, obs, color=PARAM_COLORS[0], label="observed cost on the test lots")
    ax.plot(grid, expc, color=PARAM_COLORS[2], label="expected cost from the probabilities")
    ax.axvline(t_star, color=PARAM_COLORS[1], ls="--", label=f"t* = {t_star:.3f}")
    ax.axvline(0.5, color=PARAM_COLORS[7], ls=":", label="default 0.5")
    ax.set(xlabel="threshold", ylabel=f"{ratio} x escapes + overkill", xscale="log")
    ax.legend(fontsize=8)
    _chart2.pyplot(fig)
    plt.close(fig)
    c1, c2, c3 = st.columns(3)
    c1.metric("cost at t*", cost(p_te, yt, t_star, ratio))
    c2.metric("cost at 0.5", cost(p_te, yt, 0.5, ratio))
    c3.metric("cost, reject nothing", ratio * int(yt.sum()))
    st.caption(f"How to read this chart: the plain logistic model on the test lots ({len(yt)} dies, {int(yt.sum())} "
               "fails). The green expected-cost curve is minimal exactly at t*; the observed curve is noisy because "
               "there are only about 50 fails.")
# ---------------------------------------------------------------- step 3
@st.cache_data
def undersampled(beta: float):
    rng = np.random.default_rng(0)
    ytr = y[tr]
    pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
    idx = np.r_[pos, rng.choice(neg, int(round(beta * len(neg))), replace=False)]
    m = LogisticRegression(max_iter=5000).fit(Z[tr][idx], ytr[idx])
    return m.predict_proba(Z[te])[:, 1]
def reliability(y_, p, n_bins=8):
    e = np.percentile(p, np.linspace(0, 100, n_bins + 1))
    b = np.searchsorted(e[1:-1], p)
    tot = np.bincount(b, minlength=n_bins)
    nz = tot > 0
    return np.bincount(b, weights=y_, minlength=n_bins)[nz] / tot[nz], np.bincount(b, weights=p, minlength=n_bins)[nz] / tot[nz]
with step_card("Resampling shifts the probabilities; the prior correction shifts them back", 3):
    _chart3, _ctl3, _notes3 = demo_block("42_imbalance_3")
    beta = _ctl3.select_slider("beta = share of good dies kept (undersampling)", options=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
                            value=0.1, help="1 = no resampling. Keeping fewer good dies raises the fail share in training.")
    ps = undersampled(beta)
    pc = beta * ps / (beta * ps + 1 - ps)
    q = 0.02
    q_s = q / (q + beta * (1 - q))
    live_equation(
        symbolic=rf"p = \frac{{{sym('b', r'\beta', 0)}\,{sym('ps', 'p_s', 1)}}}{{{sym('b', r'\beta', 0)}\,{sym('ps', 'p_s', 1)} + 1 - {sym('ps', 'p_s', 1)}}}"
                 rf"\qquad \operatorname{{logit}} p_s = \operatorname{{logit}} p - \log {sym('b', r'\beta', 0)}",
        substituted=rf"p = \frac{{{val(beta, '.2f', 0)}\cdot{val(q_s, '.4f', 1)}}}{{{val(beta, '.2f', 0)}\cdot{val(q_s, '.4f', 1)} + 1 - {val(q_s, '.4f', 1)}}}",
        result=rf"p = {q:.4f}\quad(\text{{a true 2 \% die looks like }}{q_s:.1%}\text{{ after undersampling}})".replace("%", r"\%"),
        title="Prior correction after keeping a fraction beta of the good dies")
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(4.6, 4))
        for pp, nm, ci in [(p_te, "plain", 7), (ps, "undersampled (raw)", 1), (pc, "undersampled + prior correction", 2)]:
            o, m_ = reliability(yt, pp)
            ax.plot(m_, o, "o-", color=PARAM_COLORS[ci], label=nm)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(xscale="symlog", yscale="symlog", xlim=(0, 1), ylim=(0, 1), xlabel="mean predicted", ylabel="observed fail rate")
        ax.legend(fontsize=7)
        _chart3.pyplot(fig)
        plt.close(fig)
        _notes3.caption("How to read this chart: reliability on the test lots (quantile bins). On the dotted diagonal the "
                   "probabilities can be trusted.")
    with c2:
        tab = pd.DataFrame({"AUC": [roc_auc_score(yt, x) for x in (p_te, ps, pc)],
                            "mean p": [x.mean() for x in (p_te, ps, pc)],
                            "cost at t* = 1/21": [cost(x, yt, 1 / 21, 20) for x in (p_te, ps, pc)]},
                           index=["plain", "undersampled raw", "prior-corrected"])
        st.dataframe(tab.round(4), width="stretch")
        st.caption(f"Observed test fail rate {yt.mean():.4f}. The ranking (AUC) is the same for raw and corrected "
                   "(a monotone map); only the probabilities and therefore the cost at t* differ.")
# ---------------------------------------------------------------- step 4
with step_card("SMOTE: synthetic fails between neighbouring fails", 4):
    _chart4, _ctl4, _notes4 = demo_block("42_imbalance_4")
    c1 = c2 = _ctl4
    k = c1.slider("k nearest fail neighbours", 1, 15, 5, help="imblearn default 5. Small k stays local; large k bridges far fails.")
    n_new = c2.slider("synthetic fails", 50, 1500, 500, step=50, help="How many new fail points to create.")
    Zmin = Z[tr][y[tr] == 1][:, [1, 2]]
    rng = np.random.default_rng(1)
    neigh = NearestNeighbors(n_neighbors=k + 1).fit(Zmin).kneighbors(Zmin, return_distance=False)[:, 1:]
    i = rng.integers(0, len(Zmin), n_new)
    j = neigh[i, rng.integers(0, k, n_new)]
    S = Zmin[i] + rng.uniform(size=(n_new, 1)) * (Zmin[j] - Zmin[i])
    key_formula(r"x_{\text{new}} = x_i + u\,(x_{nn} - x_i),\qquad u \sim U(0,1),\ x_{nn} \in \text{kNN}_{\text{fails}}(x_i)",
                "A random point on the segment between a fail and one of its k nearest fails (here in the leakage-Idd plane).")
    fig, ax = plt.subplots(figsize=(7, 4))
    good = Z[tr][y[tr] == 0][:3000][:, [1, 2]]
    ax.scatter(good[:, 0], good[:, 1], s=3, color=PARAM_COLORS[7], alpha=0.15, label="good dies (3000 shown)")
    ax.scatter(S[:, 0], S[:, 1], s=8, color=PARAM_COLORS[4], alpha=0.6, label="SMOTE synthetic fails")
    ax.scatter(Zmin[:, 0], Zmin[:, 1], s=18, color=PARAM_COLORS[1], edgecolors="k", label="real training fails")
    ax.set(xlabel="log leakage (standardised)", ylabel="Idd (standardised)")
    ax.legend(fontsize=8)
    _chart4.pyplot(fig)
    plt.close(fig)
    _notes4.caption("How to read this chart: synthetic fails (orange) fill the gaps between real fails. If two fail "
               "mechanisms sat in different corners, SMOTE would also put fails in the empty space between them.")
    callout("info", "SMOTE, oversampling and class weights change the ranking little (lesson Part 6.1: AUC within 0.01) "
                    "but shift the probabilities. Apply them inside the training fold only.")
# ---------------------------------------------------------------- step 5
def stats_at(p, y_, t):
    rej = p >= t
    esc, ovk, ship = int(np.sum(~rej & (y_ == 1))), int(np.sum(rej & (y_ == 0))), int(np.sum(~rej))
    return {"capture": float(rej[y_ == 1].mean()), "overkill": ovk, "escapes": esc,
            "DPPM": 1e6 * esc / max(ship, 1), "yield loss": float(rej.mean())}
with step_card("A DPPM target: the least overkill that meets it", 5):
    _chart5, _ctl5, _notes5 = demo_block("42_imbalance_5")
    target = _ctl5.slider("DPPM target among shipped dies", 500, 8000, 2000, step=250,
                       help="Escapes per million dies that pass the screen. Unscreened it is about 10 000 here.")
    tg = np.linspace(0.001, 0.5, 500)
    d_va = np.array([stats_at(p_va, yv, t)["DPPM"] for t in tg])
    ok = np.where(d_va <= target)[0]
    if len(ok) == 0:
        callout("warning", "No threshold meets this target on the validation lots.")
    else:
        t_d = float(tg[ok.max()])
        sv, stt = stats_at(p_va, yv, t_d), stats_at(p_te, yt, t_d)
        live_equation(
            symbolic=rf"\text{{DPPM}}(t) = 10^6\,\frac{{FN(t)}}{{FN(t)+TN(t)}} \le {sym('T', 'T', 1)}",
            substituted=rf"t = {val(t_d, '.4f', 0)}\ \text{{(largest t meeting }}{val(target, '.0f', 1)}\text{{ on lots 7-8)}}",
            result=rf"\text{{validation }}{sv['DPPM']:.0f},\quad \text{{test }}{stt['DPPM']:.0f}\ \text{{DPPM}}",
            title="Threshold chosen on the validation lots, reported on the test lots")
        st.dataframe(pd.DataFrame([sv, stt], index=["validation lots 7-8", "test lots 9-10"]).round(4), width="stretch")
        curve = np.array([[stats_at(p_te, yt, t)["escapes"], stats_at(p_te, yt, t)["overkill"]] for t in tg])
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.plot(curve[:, 0], curve[:, 1], color=PARAM_COLORS[0], label="test lots, all thresholds")
        ax.scatter([stt["escapes"]], [stt["overkill"]], s=70, color=PARAM_COLORS[1], zorder=3, label=f"DPPM threshold {t_d:.3f}")
        s20 = stats_at(p_te, yt, 1 / 21)
        ax.scatter([s20["escapes"]], [s20["overkill"]], s=70, marker="s", color=PARAM_COLORS[2], zorder=3, label="cost threshold 1/21")
        ax.set(xlabel="escapes", ylabel="overkill", yscale="symlog")
        ax.legend(fontsize=8)
        _chart5.pyplot(fig)
        plt.close(fig)
        _notes5.caption(f"How to read this chart: every threshold is one point; fewer escapes cost more overkill. The test "
                   f"lots' unscreened DPPM is {1e6 * yt.mean():.0f} vs {1e6 * yv.mean():.0f} on the validation lots, so the "
                   "same threshold gives a different DPPM there: a DPPM target is tied to the lots' base rate.")
        if stt["DPPM"] > target:
            callout("warning", f"The test lots miss the target ({stt['DPPM']:.0f} > {target} DPPM): their fail rate is "
                               "higher than the validation lots'. Confirm on more lots and monitor per lot.")
        else:
            callout("success", f"The test lots meet the target ({stt['DPPM']:.0f} <= {target} DPPM).")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m42 Class imbalance", [
        {"concept": r"Precision-recall and average precision",
         "formula": r"\text{AP} = \sum_k (R_k - R_{k-1})P_k,\ \ E[\text{AP}_{\text{random}}] = \pi",
         "ds_role": "Evaluation on rare events",
         "ds_detail": "AP sees the overkill per fail found; quote it with its baseline, the prevalence.",
         "elec": "Rare FT fail screens",
         "elec_detail": "Data: WS scores of dies with about 1 % FT fails. Decision: compare screens by AP and AUC on "
                        "the same lots. Pitfall: 99 % accuracy from rejecting nothing."},
        {"concept": r"Bayes decision rule",
         "formula": r"t^* = C_{fp}/(C_{fp}+C_{fn})",
         "ds_role": "Cost-sensitive decision making",
         "ds_detail": "With calibrated probabilities the cost-optimal threshold needs no search.",
         "elec": "Overkill vs escape trade-off",
         "elec_detail": "Data: calibrated FT-fail probabilities. Decision: reject when p >= 1/21 for a 20:1 cost. "
                        "Pitfall: using 0.5, or t* on re-balanced probabilities."},
        {"concept": r"Resampling and prior correction",
         "formula": r"p = \beta p_s/(\beta p_s + 1 - p_s)",
         "ds_role": "Probability calibration",
         "ds_detail": "Re-balancing shifts the logit by log(1/beta); correct it or recalibrate on a validation lot.",
         "elec": "DPPM prediction from a WS model",
         "elec_detail": "Data: weighted or undersampled models. Decision: correct before computing DPPM or cost. "
                        "Pitfall: predicted DPPM 20 times too high."},
        {"concept": r"DPPM-constrained threshold",
         "formula": r"\max t\ \text{s.t.}\ 10^6\,FN/(FN+TN) \le T",
         "ds_role": "Constrained operating point",
         "ds_detail": "Meets a quality target with the least overkill; chosen on validation lots.",
         "elec": "Customer DPPM target",
         "elec_detail": "Data: validation and test lots. Decision: screen threshold and expected yield loss. "
                        "Pitfall: the target is tied to the base rate of the lots it was set on."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Count fails per lot; report the prevalence next to every AP.\n"
        "2. Fit the plain model first (no re-balancing), validated by lot (m41), and check its reliability curve.\n"
        "3. Set the threshold from the cost ratio (t* = 1 / (1 + ratio)) or from a DPPM target on validation lots.\n"
        "4. If you re-balance, do it inside the training fold and correct the probabilities (prior correction or Platt).\n"
        "5. Report capture, overkill, escapes and DPPM per lot, with bootstrap error bars.")
module_nav("m42_imbalance")
