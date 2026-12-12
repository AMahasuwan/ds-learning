"""m52 Capstone: compare the five model families on the held-out test lots and report.
Pre-registration (frozen from the validation lots), the one scoring of the test lots L14-L16, lot-then-wafer bootstrap
intervals, paired comparisons (cost difference, McNemar), calibration, validation -> test degradation, per-lot results,
the monitoring plan (PSI, conformal coverage) and the course wrap-up. The page never trains a model: the refits ran once
in scripts/make_m52.py (assets/). It reads the test lots through the guarded C.get_test(caller='m52_...') once per session."""
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn import capstone as C  # noqa: E402
from dslearn import report_m52 as R  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
MOD = R.MID
page_header(MOD, "m52 Capstone: compare 5+ families & report")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "The final step of the capstone (m46-m51): five model families were each tuned on the train lots and given a "
        "threshold on the validation lots. Here their choice is **frozen first** (pre-registration, m41), then the three "
        "**held-out test lots** are scored once, and the families are compared with honest uncertainty: lot bootstrap "
        "intervals, **paired** tests, calibration on new lots and per-lot results. The page ends with the deployment "
        "decision, the model card and the monitoring plan.\n\n"
        "**Analogy:** a qualification run. You write the pass criteria and the sample plan *before* the parts come back "
        "from the oven; changing the criteria after seeing the results would make the qualification worthless.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Step 1: read the frozen pre-registration and the test-access log.\n"
        "2. Step 2: pick a metric -> test-lot table and validation vs test.\n"
        "3. Step 3: pick a model and move the threshold -> what re-tuning on the test lots would do (the forking path).\n"
        "4. Step 4: pick two models and the number of bootstrap replicates -> paired cost difference and McNemar.\n"
        "5. Step 5: pick a model and the number of bins -> reliability on validation and test.\n"
        "6. Step 6: pick a per-lot metric.\n"
        "7. Step 7: move the conformal alpha -> coverage per lot and score drift.\n"
        "8. Step 8: the decision, model card and the which-model-when map.")
use_style()
HERE = Path(C.REPO_ROOT) / "modules" / "b7_capstones" / MOD
@st.cache_data
def load():
    pre = json.loads((HERE / "results" / "m52_preregistration.json").read_text(encoding="utf-8"))
    refit = json.loads((HERE / "assets" / "m52_refit.json").read_text(encoding="utf-8"))
    a = np.load(HERE / "assets" / "m52_assets.npz")
    keys = [f["key"] for f in pre["finalists"]]
    va = C.get_val()
    te = C.get_test(allow_test=True, caller=MOD)      # m52 only; logged in results/test_access.log
    assert (te["die_id"].to_numpy() == a["test_die_id"]).all()
    return pre, refit, keys, dict(zip(keys, a["P_val"])), dict(zip(keys, a["P_test"])), va, te
PRE, REFIT, KEYS, PV, PT, va, te = load()
T = {f["key"]: f["threshold"] for f in PRE["finalists"]}
VALM = {f["key"]: f["val"] for f in PRE["finalists"]}
ML = [k for k in KEYS if not k.startswith("m46")]
TOP = sorted(ML, key=lambda k: VALM[k]["cost"])[:2]
yv, yt = va[C.TARGET].to_numpy(), te[C.TARGET].to_numpy()
NO_SCREEN = C.COST_ESCAPE * int(yt.sum())
COL = dict(zip(KEYS, ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#999999", "#000000", "#56B4E9"]))
short = lambda k: k.split(":")[0] + ":" + k.split(":")[1][:22]  # noqa: E731
@st.cache_data
def test_table():
    t = pd.DataFrame({k: C.score(yt, PT[k], T[k]) for k in KEYS}).T
    t["val_cost"] = [VALM[k]["cost"] for k in KEYS]
    t["dppm_ok"] = t["dppm"] <= C.DPPM_TARGET
    return t
TEST = test_table()
st.caption(f"Test lots {C.SPLIT['test']}: {len(te)} dies, {int(yt.sum())} FT fails; validation lots {C.SPLIT['val']}: "
           f"{int(yv.sum())} fails. Refits ran once ({REFIT['seconds']} s, m51 on {REFIT['device']}).")
# ---------------------------------------------------------------- step 1
with step_card("Pre-registration: frozen before the test lots were read", 1):
    fr = pd.DataFrame([{"finalist": f["key"], "family": f["family"], "threshold": f["threshold"], "val cost": f["val"]["cost"],
                        "val AP": f["val"]["ap"], "sha256(val scores)": f["val_pred_sha256"]} for f in PRE["finalists"]])
    st.dataframe(fr.set_index("finalist").round(4), width="stretch")
    st.markdown(f"**Rule:** {PRE['selection_rule']}")
    logp = C.results_dir() / "test_access.log"
    lines = [l.split("\t") for l in logp.read_text(encoding="utf-8").splitlines() if l.strip()] if logp.exists() else []
    callers = sorted({l[1] for l in lines})
    callout("success" if callers == [MOD] and PRE["created"] <= REFIT["test_scored_at"] else "error",
            f"Pre-registered {PRE['created']}, test lots first scored {REFIT['test_scored_at']}. "
            f"{len(lines)} logged test accesses, callers: {', '.join(callers) or 'none'}.")
    chk = pd.DataFrame(REFIT["checks"]).T[["val_ap_registry", "val_ap_refit", "ok", "max_abs_diff_vs_registry"]]
    st.dataframe(chk, width="stretch")
    st.caption("Refit check (done before the test lots were opened): validation AP of the refit vs the registry, tolerance "
               f"{REFIT['ap_tol']}. Only the GPU MLP is not bit-identical.")
# ---------------------------------------------------------------- step 2
with step_card("The test-lot table at the frozen thresholds", 2):
    st.dataframe(TEST[["val_cost", "cost", "auc", "ap", "capture", "escapes", "overkill", "dppm", "dppm_ok", "reject_rate"]]
                 .sort_values("cost").round(4), width="stretch")
    _chart1, _ctl1, _notes1 = demo_block("52_capstone_comparison_report_1")
    metric = _ctl1.radio("compare validation vs test on", ["cost / no-screen cost", "AP", "AUC", "capture", "DPPM"], key="met", horizontal=True)
    NS_VAL = C.COST_ESCAPE * int(yv.sum())
    get = {"cost / no-screen cost": (lambda k: VALM[k]["cost"] / NS_VAL, lambda k: TEST.loc[k, "cost"] / NO_SCREEN),
           "AP": (lambda k: VALM[k]["ap"], lambda k: TEST.loc[k, "ap"]), "AUC": (lambda k: VALM[k]["auc"], lambda k: TEST.loc[k, "auc"]),
           "capture": (lambda k: VALM[k]["capture"], lambda k: TEST.loc[k, "capture"]),
           "DPPM": (lambda k: VALM[k]["dppm"], lambda k: TEST.loc[k, "dppm"])}[metric]
    fig, ax = plt.subplots(figsize=(8, 3))
    x = np.arange(len(KEYS))
    ax.bar(x - 0.2, [get[0](k) for k in KEYS], 0.4, color=PARAM_COLORS[0], label="validation L11-L13")
    ax.bar(x + 0.2, [get[1](k) for k in KEYS], 0.4, color=PARAM_COLORS[1], label="test L14-L16")
    if metric == "DPPM":
        ax.axhline(C.DPPM_TARGET, color="k", ls=":", label="DPPM target")
    ax.set_xticks(x); ax.set_xticklabels([short(k) for k in KEYS], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel(metric); ax.legend(fontsize=7)
    _chart1.pyplot(fig); plt.close(fig)
    _notes1.caption("How to read this chart: two bars per model, validation (frozen choice) and test (one scoring). The test lots "
               "have fewer fails, so compare costs as a share of no screen.")
# ---------------------------------------------------------------- step 3
with step_card("What re-tuning the threshold on the test lots would do", 3):
    _chart2, _ctl2, _notes2 = demo_block("52_capstone_comparison_report_2")
    mk = _ctl2.selectbox("model", ML, index=ML.index(TOP[0]), key="thr_m")
    p = PT[mk]
    lo, hi_ = float(np.quantile(p, 0.80)), float(np.quantile(p, 0.999))
    t = _ctl2.slider("threshold t (reject if p >= t)", lo, hi_, float(np.clip(T[mk], lo, hi_)), (hi_ - lo) / 200, format="%.4f", key="thr")
    s, sv = C.score(yt, p, t), C.score(yv, PV[mk], t)
    live_equation(r"\text{cost} = 20\,n_{esc} + n_{ovk}",
                  rf"{val(s['cost'], '.0f', 0)} = 20 \cdot {val(s['escapes'], '.0f', 1)} + {val(s['overkill'], '.0f', 2)}",
                  f"test lots at t = {t:.4f}; frozen t = {T[mk]:.4f} gives {TEST.loc[mk, 'cost']:.0f}; validation at this t: {sv['cost']}",
                  title="Test cost at this threshold")
    param_legend([("t", "threshold", f"{t:.4f}", 0), ("n_esc", "escapes on the test lots", f"{s['escapes']}", 1),
                  ("n_ovk", "overkill on the test lots", f"{s['overkill']}", 2)])
    @st.cache_data
    def curve(k):
        g = np.quantile(PT[k], np.linspace(0.8, 0.999, 120))
        return g, [C.score(yt, PT[k], v)["cost"] for v in g], [C.score(yv, PV[k], v)["cost"] for v in g]
    g, ct, cv = curve(mk)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(g, cv, color=PARAM_COLORS[0], label="validation (where t was chosen)")
    ax.plot(g, ct, color=PARAM_COLORS[1], label="test")
    ax.axvline(T[mk], color="k", ls=":", label="frozen t"); ax.axvline(t, color=PARAM_COLORS[2], label="slider t")
    ax.set(xscale="log", xlabel="threshold t", ylabel="cost"); ax.legend(fontsize=7)
    _chart2.pyplot(fig); plt.close(fig)
    callout("warning", "Picking t at the test minimum would report a cost no future lot can be expected to reach: the test "
                       "lots would become a second validation set (the garden of forking paths, m41). The report uses the frozen t.")
# ---------------------------------------------------------------- step 4
@st.cache_data
def paired(a: str, b: str, n_boot: int):
    idx = R.boot_indices(te["lot"], te["wafer"], n_boot=n_boot, seed=0)
    bt = R.boot_metrics(yt, {a: PT[a], b: PT[b]}, T, idx)
    return bt[a]["cost"], bt[b]["cost"]
with step_card("Paired comparison: bootstrap of the cost difference and McNemar", 4):
    _chart3, _ctl3, _notes3 = demo_block("52_capstone_comparison_report_3")
    c1 = c2 = c3 = _ctl3
    a = c1.selectbox("model A", ML, index=ML.index(TOP[0]), key="pa")
    b = c2.selectbox("model B", KEYS, index=KEYS.index(TOP[1]), key="pb")
    nb = c3.select_slider("bootstrap replicates", [200, 500, 1000, 2000], value=500, key="nb")
    if a == b:
        st.info("Pick two different models.")
    else:
        ca, cb = paired(a, b, nb)
        d = ca - cb
        lo_, hi_ = np.percentile(d, 5), np.percentile(d, 95)
        key_formula(r"\Delta^{*} = \text{cost}^{*}_A - \text{cost}^{*}_B \text{ on the same resampled lots and wafers}",
                    f"observed {TEST.loc[a, 'cost'] - TEST.loc[b, 'cost']:+.0f}; 90 % paired interval [{lo_:+.0f}, {hi_:+.0f}]; "
                    f"P(A cheaper) = {np.mean(d < 0):.2f}" + (" (the pre-registered pair)" if {a, b} == set(TOP) else " (exploratory)"))
        mc = R.mcnemar(PT[a] >= T[a], PT[b] >= T[b])
        live_equation(r"\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}",
                      rf"{val(mc['chi2_cc'], '.1f', 0)} = \frac{{(|{val(mc['n01'], '.0f', 1)} - {val(mc['n10'], '.0f', 2)}| - 1)^2}}{{{mc['n01'] + mc['n10']}}}",
                      f"McNemar on the reject decisions: n01 = only B rejects, n10 = only A rejects; exact p = {mc['p_exact']:.2g}",
                      title="McNemar")
        fig, ax = plt.subplots(figsize=(7, 2.6))
        ax.hist(d, bins=40, color=PARAM_COLORS[0], alpha=0.8); ax.axvline(0, color="k", ls=":")
        ax.set(xlabel="cost A - cost B per replicate", ylabel="replicates")
        _chart3.pyplot(fig); plt.close(fig)
        callout("success" if (lo_ > 0 or hi_ < 0) else "info",
                "The interval excludes 0: the difference is larger than lot-to-lot noise." if (lo_ > 0 or hi_ < 0) else
                "The interval contains 0: 3 test lots cannot tell these two screens apart on cost.")
# ---------------------------------------------------------------- step 5
with step_card("Calibration on new lots", 5):
    _chart4, _ctl4, _notes4 = demo_block("52_capstone_comparison_report_4")
    c1 = c2 = _ctl4
    mk5 = c1.selectbox("model", ML, index=0, key="cal_m")
    nbin = c2.slider("quantile bins", 4, 12, 8, key="bins")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for y_, P_, lab, col in [(yv, PV, "validation", PARAM_COLORS[0]), (yt, PT, "test", PARAM_COLORS[1])]:
        rt = R.reliability(y_, P_[mk5], nbin)
        ax.plot(rt["p_mean"], rt["y_rate"], "o-", color=col, label=f"{lab}: ECE {R.ece(y_, P_[mk5], nbin):.4f}")
    ax.plot([5e-4, 1], [5e-4, 1], "k:", lw=1)
    ax.set(xscale="log", yscale="symlog", xlim=(5e-4, 1), xlabel="mean predicted p", ylabel="observed fail rate"); ax.legend(fontsize=7)
    _chart4.pyplot(fig); plt.close(fig)
    _notes4.caption(f"Expected fails on the test lots = sum of p = {PT[mk5].sum():.0f}; observed {int(yt.sum())}. The ranking "
               "transfers to new lots, the probability level does not: measure DPPM on FT, do not predict it.")
# ---------------------------------------------------------------- step 6
with step_card("Per-lot results", 6):
    _chart5, _ctl5, _notes5 = demo_block("52_capstone_comparison_report_5")
    lm = _ctl5.radio("metric", ["cost", "dppm", "escapes", "overkill", "capture"], key="lm", horizontal=True)
    rows = []
    for lot in C.SPLIT["test"]:
        m = (te["lot"] == lot).to_numpy()
        for k in KEYS:
            rows.append({"lot": lot, "model": k, **C.score(yt[m], PT[k][m], T[k])})
    LOT = pd.DataFrame(rows)
    piv = LOT.pivot(index="model", columns="lot", values=lm).loc[KEYS]
    st.dataframe(piv.round(3), width="stretch")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for i, k in enumerate(ML):
        ax.bar(np.arange(3) + 0.16 * i, piv.loc[k], 0.16, color=COL[k], label=short(k))
    if lm == "dppm":
        ax.axhline(C.DPPM_TARGET, color="k", ls=":", label="target")
    ax.set_xticks(np.arange(3) + 0.32); ax.set_xticklabels(C.SPLIT["test"]); ax.set_ylabel(lm); ax.legend(fontsize=6, ncol=3)
    _chart5.pyplot(fig); plt.close(fig)
    _notes5.caption("How to read this chart: one group per test lot, one bar per family finalist. Lot-to-lot spread is larger than "
               "the spread between the good families.")
# ---------------------------------------------------------------- step 7
with step_card("Monitoring: conformal coverage (m44) and score drift", 7):
    alpha = st.slider("conformal alpha (target coverage 1 - alpha)", 0.02, 0.3, 0.10, 0.01, key="alpha")
    dep = TOP[0]
    rows = []
    for lot in C.SPLIT["test"]:
        m = (te["lot"] == lot).to_numpy()
        hp, hf, q = R.conformal_sets(yv, PV[dep], PT[dep][m], alpha=alpha)
        cov = R.coverage(yt[m], hp, hf)
        rows.append({"lot": lot, "score PSI": R.psi(PV[dep], PT[dep][m]), "coverage all": cov["all"], "coverage fails": cov["fail"],
                     "coverage passes": cov["pass"], "both labels (retest queue)": cov["both"]})
    st.dataframe(pd.DataFrame(rows).set_index("lot").round(3), width="stretch")
    live_equation(rf"C(x) = \{{c : 1 - p_c(x) \le {sym('q', 'q_c', 0)}\}},\ {sym('a', r'\alpha', 1)} = {val(alpha, '.2f', 1)}",
                  rf"q_{{fail}} = {val(q[1], '.4f', 0)},\ q_{{pass}} = {val(q[0], '.4f', 0)}",
                  f"Mondrian split conformal calibrated per class on the validation lots, model {dep}", title="Conformal sets")
    st.caption("Alarm on the score PSI (> 0.25) and on the pooled fail coverage over several lots; one lot holds only 14-19 fails, "
               "so its fail coverage moves 5-7 points per fail.")
# ---------------------------------------------------------------- step 8
with step_card("Decision, model card and which model when", 8):
    st.markdown(f"**Deploy:** {TOP[0]} at t = {T[TOP[0]]:.5f} (pre-registered leader; the paired test difference to the "
                f"best test model is inside the noise of 3 lots). **Challenger in shadow mode:** {TOP[1]}.")
    s0 = TEST.loc[TOP[0]]
    st.markdown(f"Test lots: cost {s0['cost']:.0f} (no screen {NO_SCREEN}), capture {s0['capture']:.0%}, DPPM {s0['dppm']:.0f} "
                f"(target {C.DPPM_TARGET}), reject rate {s0['reject_rate']:.1%}.")
    card = HERE / "results" / "m52_model_card.md"
    if card.exists():
        with st.expander("Model card (written by the lesson)"):
            st.markdown(card.read_text(encoding="utf-8"))
    st.markdown(
        "| Situation | First choice | Evidence here |\n|---|---|---|\n"
        "| Known / engineerable physics | logistic / GLM + engineered terms, Bayesian (m08-m10, m26) | m47: best validation, 2nd on test, explainable |\n"
        "| Unknown interactions, tabular WS | boosting / random forest (m15-m17) | m48/m50: lowest DPPM, threshold-sensitive |\n"
        "| Wafer-pattern defects | neighbour features, CNN/GNN (m13, m33, m39) | small real gains in m48/m49/m51 |\n"
        "| Smooth boundary, small data | RBF SVM + Platt, GP (m14, m27) | m49: good ranking, O(n^2), AP dropped |\n"
        "| No labels yet | PAT, Mahalanobis, isolation forest (m18-m25) | m50: AP about 0.05, label-free |\n"
        "| Big data, images/sequences | deep learning (m31-m40) | m51: no gain on 19 000 tabular dies |\n"
        "| Always | lot CV, cost threshold, calibration, one-shot test (m41-m45) | this module |")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m52 Capstone: compare & report", [
        {"concept": "Pre-registration", "formula": r"\text{choice} = f(\text{train}, \text{val})\ \text{before}\ \text{test}",
         "ds_role": "Honest evaluation", "ds_detail": "Finalists and thresholds frozen; test opened once.",
         "elec": "Qualification plan", "elec_detail": "Data: held-out lots. Decision: release the screen. Pitfall: "
         "re-tuning the limit on the qualification lots."},
        {"concept": "Lot bootstrap, paired", "formula": r"\Delta^* = \text{cost}_A^* - \text{cost}_B^*",
         "ds_role": "Model comparison", "ds_detail": "Same resampled lots for both models.",
         "elec": "Screen A vs screen B", "elec_detail": "Data: 3 test lots. Decision: switch only if the interval excludes 0. "
         "Pitfall: comparing two unpaired intervals."},
        {"concept": "McNemar", "formula": r"n_{10} \sim \text{Bin}(n_{01} + n_{10}, 1/2)",
         "ds_role": "Paired decision test", "ds_detail": "Only disagreeing dies count.",
         "elec": "Ink-map agreement", "elec_detail": "Data: two reject maps. Decision: are they the same screen? "
         "Pitfall: ignoring that escapes cost 20x overkill."},
        {"concept": "Model card + monitoring", "formula": r"\text{PSI} = \sum (q - r)\ln(q / r)",
         "ds_role": "Deployment", "ds_detail": "Drift, conformal coverage, retraining trigger.",
         "elec": "Screen in production", "elec_detail": "Data: each new lot's WS and FT. Decision: keep, recalibrate, retrain. "
         "Pitfall: predicting DPPM from probabilities instead of measuring it."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. STDF -> die-level parquet (WS tests + FT result per die, joined by die position); drop every post-WS column.\n"
        "2. Split by lot and time: train / validation / a held-out test set with an access log.\n"
        "3. Lot-grouped CV for each family; threshold by the product's escape/overkill cost on validation.\n"
        "4. Write the pre-registration, score the test lots once, report lot-bootstrap and paired results.\n"
        "5. Deploy with a model card; monitor score PSI, conformal coverage and measured DPPM; run a challenger in shadow mode.")
module_nav(MOD)
