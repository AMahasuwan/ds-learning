"""m09 Logistic regression explorer: decision boundary, threshold slider with live confusion matrix / ROC / PR, imbalance."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import ws_ft_fail  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

page_header("m09_logistic_regression", "m09 Logistic regression explorer")
st.write("Dies with two wafer-sort readings (vref, log leakage) and an FT pass/fail outcome from a logistic truth. "
         "Lots A-C train the model, lot D (shifted vref) tests it. Move the threshold to trade overkill against "
         "escapes; move the fail rate to see imbalance; switch on class_weight to see what it does to the probabilities.")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**Logistic regression** predicts the *probability* that a die will fail final test (FT) from its wafer-sort (WS) "
        "readings. It adds up the inputs with weights to get a score (the **logit**, or log-odds), then squashes the score "
        "through an S-shaped curve (the **sigmoid**) into a number between 0 and 1. It is trained by minimising cross-entropy "
        "(see m06). To make a reject decision you pick a **threshold $t$**: reject at WS if $P(\\text{fail}) \\ge t$. Rejecting a good die is "
        "**overkill**; shipping a bad one is an **escape**. Moving $t$ trades one for the other; the right $t$ depends on what each "
        "mistake costs.\n\n"
        "*Analogy:* a test limit on a parametric, but drawn on a combined score of two readings (vref and leakage) instead of one. "
        "Tighten the limit and you catch more bad dies but scrap more good ones.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m09 Logistic regression", [
        {"concept": "Sigmoid score $P(\\text{fail}) = \\sigma(\\beta_0 + \\beta^\\top x)$",
         "formula": r"P(\text{fail}\mid x) = \frac{1}{1 + e^{-(\beta_0 + \beta^\top x)}}",
         "ds_role": "Binary classification (probability score)",
         "ds_detail": "The baseline classifier every later model is compared with: naive Bayes (m11), LDA/QDA (m12), kNN (m13), trees and boosting (m15-m17); the sigmoid output is also the last layer of an MLP (m31).",
         "elec": "WS reject screen for FT fails (kill rule)",
         "elec_detail": "Data: one row per die, WS parametric columns, FT pass/fail from the die-level join. Decision: reject at WS when $P \\ge t$; report capture, overkill and escapes per lot. Pitfall: dies from the same lots in train and test look great but fail on a new lot; hold out whole lots (lot D here)."},
        {"concept": "Cost-based threshold $t^* = 1/(1+r)$, $r = c_{\\text{esc}}/c_{\\text{ovk}}$",
         "formula": r"t^* = \frac{1}{1 + r}, \qquad r = \frac{c_{\text{esc}}}{c_{\text{ovk}}}",
         "ds_role": "Decision threshold / cost-sensitive decisions",
         "ds_detail": "Turns any calibrated probability into an action; reused with every classifier and with class imbalance (m42) and model selection (m45).",
         "elec": "Adaptive test / test-time reduction",
         "elec_detail": "Data: per-die predicted $P(\\text{fail})$ for an expensive FT test (e.g. hot linearity). Decision: skip it when $P < t$; report test time saved vs extra escapes. Pitfall: a process shift moves the fail population, so the old $t$ no longer protects you; monitor lot by lot."},
        {"concept": "Precision-recall and ROC curves (AUC, AP)",
         "formula": r"\text{precision} = \frac{TP}{TP+FP}, \qquad \text{recall} = \frac{TP}{TP+FN}",
         "ds_role": "Evaluating rare-event classifiers",
         "ds_detail": "Judging a score on imbalanced data; continued in class imbalance (m42), validation (m41) and uncertainty / calibration (m44).",
         "elec": "Burn-in reduction / early-life fail prediction",
         "elec_detail": "Data: WS/FT readings per die, label = burn-in or HTOL fail. Decision: burn in only high-risk dies or lots; estimate the escape rate if low-risk dies skip it. Pitfall: fails are very rare (e.g. tens per million), so precision is low; read the PR curve, not ROC, and calibrate."},
        {"concept": "Linear decision boundary $\\beta_0 + \\beta^\\top x = \\operatorname{logit}(t)$",
         "formula": r"\beta_0 + \beta_1 z_1 + \beta_2 z_2 = \log\frac{t}{1-t}",
         "ds_role": "Multivariate screening score",
         "ds_detail": "Combines several inputs into one score with a straight boundary; non-linear boundaries come with SVM kernels (m14) and trees (m15); unsupervised outlier scores in m25.",
         "elec": "Multivariate outlier screen (quality / automotive)",
         "elec_detail": "Data: several WS readings per die. Decision: flag dies that pass every single limit but sit in an unusual corner (e.g. slightly high vref and leakage). Pitfall: PAT/DPAT requirements are set by ADI0941 and the customer; the model proposes, it does not replace required screens."},
        {"concept": "Coefficient $\\beta_j$ = log-odds change per 1 sd",
         "formula": r"\frac{\text{odds}(x_j + 1)}{\text{odds}(x_j)} = e^{\beta_j}",
         "ds_role": "Interpretable risk model (odds ratios)",
         "ds_detail": "Explains which inputs drive the risk; generalised by GLMs (m10) and compared with SHAP explanations (m43).",
         "elec": "Spec-compliance probability at a corner",
         "elec_detail": "Data: room-temperature readings per part, label = fail at a corner (e.g. ADC INL at cold, regulator dropout at hot). Decision: set the room-temperature guardband that keeps escapes acceptable. Pitfall: few corner fails give wide coefficient uncertainty; report it. For per-wafer counts use a binomial GLM (m10)."},
    ])
    st.markdown(r"""
#### Try it on your own data
1. From your STDF → parquet table (one row per die), take the WS parametric columns and the FT pass/fail label (1 = fail); drop or impute (training-lot median) missing WS values.
2. Split by **lot**: train on some lots, hold out one or more whole lots; standardise with the training lots' mean and sd.
3. Fit `LogisticRegression` (start with a few physically sensible tests); predict $P(\text{fail})$ on the held-out lots.
4. Pick $t$ from your real cost ratio ($t^* = 1/(1+r)$) and read capture, overkill and escapes per held-out lot, plus the precision-recall curve.
#### When NOT to use it
- The fail region is not a single straight boundary (islands, interactions, thresholds on several tests): use trees or boosting (m15 Decision trees, m17 Gradient boosting) or kNN (m13 kNN).
- Fails are extremely rare: deal with the imbalance and calibrate first (m42 Class imbalance), and judge with precision-recall, not accuracy.
- The target is a continuous value (e.g. FT gain error): use linear, ridge or lasso regression (m07, m08) and apply the spec limit afterwards.
""")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown("- **Medicine**: disease probability from test results (risk scores).\n"
                "- **Finance**: probability a loan defaults (credit scoring).\n"
                "- **Web**: probability a user clicks an ad or a mail is spam.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. **Fail rate = 0.05, threshold = 0.5, cost ratio = 20.** Read 'Capture (recall)': most fails escape. Now set the "
        "threshold to $t^* = 1/(1+20) \\approx 0.05$ (printed under the metrics): capture rises sharply and total cost drops, "
        "because with escapes $20\\times$ as costly it pays to reject at much lower probabilities.\n"
        "2. **Watch the 'Overkill and escapes for every threshold' chart** while moving $t$: overkill falls and escapes rise as $t$ "
        "goes up. The cost curve on the right has its bottom near the $t^*$ line.\n"
        "3. **Tick class_weight = 'balanced'.** AUC hardly moves (the ranking of dies is almost the same) but the mean predicted "
        "$P(\\text{fail})$ jumps far above the observed fail rate: the probabilities are no longer honest, so $t^*$ no longer applies.\n"
        "4. **Fail rate = 0.005.** The ROC curve still looks good, but the precision-recall curve collapses: with very few "
        "fails, even a small false-positive rate means most rejects are good dies.\n"
        "5. **$\\log_{10} C = -3$.** Strong shrinkage: the coefficients in the bottom table go towards 0 and every die gets nearly "
        "the same $P(\\text{fail})$, close to the base fail rate.\n"
        "6. **Live equation panel: move the probe sliders** ($x_1$, $x_2$) and watch the logit, the probability and the "
        "reject/keep decision update, while the probe die moves on the decision-boundary chart and on the sigmoid curve.")

_chart1, _ctl1, _notes1 = demo_block("09_logistic_regression_1")
c1 = c2 = c3 = _ctl1
fail_rate = c1.slider("FT fail rate (imbalance)", 0.005, 0.5, 0.05, step=0.005,
                      help="Share of dies that fail FT in the simulated data. Low = strong imbalance (few fails): "
                           "precision drops and the default 0.5 threshold misses most fails.")
n = c1.slider("Number of dies", 500, 8000, 4000, step=500,
              help="Total dies across lots A-D. More dies = more fails to learn from and steadier metrics.")
threshold = c2.slider(r"Decision threshold $t$ (reject if $P(\text{fail}) \ge t$)", 0.0, 1.0, 0.5, step=0.01,
                      help="Reject a die at WS when its predicted fail probability is at least $t$. Lower $t$ = more "
                           "rejects: higher capture but more overkill. Higher $t$ = fewer rejects: less overkill, more escapes.")
log_c = c2.slider(r"$\log_{10} C$  (small $C$ = strong L2 penalty)", -3.0, 3.0, 3.0, step=0.25,
                  help="$C$ is the inverse of the penalty strength. 3 ($C = 1000$) = almost no penalty. -3 ($C = 0.001$) = "
                       "very strong penalty: coefficients shrink towards 0 and predictions flatten to the base rate.")
balanced = c3.checkbox('class_weight="balanced"', value=False,
                       help="Give each fail extra weight in training so fails and passes count equally in total. It "
                            "changes the probabilities (inflates P(fail)), not much the ranking of dies.")
cost_ratio = c3.slider(r"Cost ratio $r = c_{\text{esc}} / c_{\text{ovk}}$", 1, 100, 20,
                       help="How many good dies you would scrap to avoid shipping one bad die. Higher = escapes are "
                            "more expensive, so the cost-optimal threshold $t^* = 1/(1+r)$ gets lower.")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Random-number seed. Change it to simulate a new set of dies with the same settings.")

df = ws_ft_fail(n=int(n), fail_rate=float(fail_rate), seed=int(seed))
Xall = np.column_stack([df["vref_ws_mv"] - 1250, np.log(df["ileak_ws_na"])])
yall = df["ft_fail"].to_numpy()
tr = (df["lot"] != "D").to_numpy()
scaler = StandardScaler().fit(Xall[tr])
if yall[tr].min() == yall[tr].max():
    st.warning("The training lots contain only one class at this setting: increase n or the fail rate.")
    st.stop()
model = LogisticRegression(C=10 ** log_c, class_weight="balanced" if balanced else None, max_iter=2000)
model.fit(scaler.transform(Xall[tr]), yall[tr])
p_te = model.predict_proba(scaler.transform(Xall[~tr]))[:, 1]
y_te = yall[~tr]

rej = p_te >= threshold
tp, fp = int(np.sum(rej & (y_te == 1))), int(np.sum(rej & (y_te == 0)))
fn, tn = int(np.sum(~rej & (y_te == 1))), int(np.sum(~rej & (y_te == 0)))
recall = tp / max(tp + fn, 1)
precision = tp / max(tp + fp, 1)
t_star = 1 / (1 + cost_ratio)
two_classes = 0 < y_te.sum() < len(y_te)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Capture (recall)", f"{recall:.3f}",
          help="Share of real FT fails in lot D that the screen rejects. 1 = catches every fail.")
m2.metric("Precision", f"{precision:.3f}",
          help="Share of rejected dies that really fail. 1 = no good die scrapped. Low precision = lots of overkill per catch.")
m3.metric("Overkill (good rejected)", f"{fp}", help="Good dies rejected at WS (false positives). Lower is better.")
m4.metric("Escapes (bad kept)", f"{fn}", help="Failing dies that pass the WS screen (false negatives). Lower is better.")
m5.metric(r"Cost $= r\,n_{\text{esc}} + n_{\text{ovk}}$", f"{cost_ratio * fn + fp}",
          help="Total cost in units of 'one overkilled die'. Lower is better; compare thresholds with this.")
st.write(f"Lot D: {len(y_te)} dies, {int(y_te.sum())} fails. Mean predicted $P(\\text{{fail}})$ = {p_te.mean():.4f} vs observed "
         f"{y_te.mean():.4f}. Cost-optimal threshold for calibrated probabilities: $t^* = 1/(1+{cost_ratio}) = {t_star:.4f}$.")
st.caption("Metrics: all numbers are on lot D only, which the model never saw. Capture and precision pull against each "
           "other; the cost combines escapes and overkill into one number to minimise.")
rej_star = p_te >= t_star
cost_star = int(cost_ratio * np.sum(~rej_star & (y_te == 1)) + np.sum(rej_star & (y_te == 0)))
cost_now = cost_ratio * fn + fp
if cost_now > 1.2 * cost_star and cost_star > 0:
    st.warning(f"Your threshold costs {cost_now} vs {cost_star} at $t^* = {t_star:.3f}$ ({cost_now / cost_star:.1f}x). "
               f"{'Lower' if threshold > t_star else 'Raise'} the threshold towards $t^*$.")
else:
    st.success(f"Your threshold's cost ({cost_now}) is within 20 % of the cost at $t^* = {t_star:.3f}$ ({cost_star}).")
if y_te.mean() > 0:
    calib = p_te.mean() / y_te.mean()
    if calib > 1.5 or calib < 1 / 1.5:
        st.warning(f"Mean predicted $P(\\text{{fail}})$ is {calib:.1f}x the observed fail rate on lot D: the probabilities are not "
                   "calibrated (class_weight, strong penalty, or the shifted lot D), so $t^* = 1/(1+r)$ is not reliable here.")
    else:
        st.info(f"Mean predicted $P(\\text{{fail}})$ is {calib:.2f}x the observed fail rate: probabilities are roughly honest, so $t^*$ is a fair guide.")
if recall < 0.5 and int(y_te.sum()) > 0:
    st.info(f"Only {100 * recall:.0f} % of lot D fails are caught: {fn} escapes. Lower the threshold to catch more.")

cm = pd.DataFrame([[tp, fp], [fn, tn]], index=["rejected at WS", "kept"], columns=["FT fail (1)", "FT pass (0)"])
st.subheader("Confusion matrix on lot D at your threshold")
st.dataframe(cm)
st.caption("How to read this table: rows = the WS screen's decision, columns = what really happened at FT. Top-left = "
           "fails caught; top-right = overkill; bottom-left = escapes; bottom-right = good dies correctly kept. "
           "Good screen: big numbers on the top-left and bottom-right diagonal, small off-diagonal.")

st.subheader("Live equation: how one die is scored and judged")
b0 = float(model.intercept_[0])
b1, b2 = (float(v) for v in model.coef_.ravel())
mu1, mu2 = (float(v) for v in scaler.mean_)
s1, s2 = (float(v) for v in scaler.scale_)
pc1 = pc2 = _ctl1
x1_probe = pc1.slider(r"Probe die: $x_1 = v_{\mathrm{ref,WS}} - 1250$ (mV)", -6.0, 6.0, 0.0, step=0.1,
                      help="Pick a vref offset for one imaginary die. Its score is worked out step by step below "
                           "and it is drawn as a star on the decision-boundary chart.")
x2_probe = pc2.slider(r"Probe die: $x_2 = \ln I_{\mathrm{leak,WS}}$", -3.0, 3.0, 0.0, step=0.05,
                      help="Pick the natural log of the leakage (nA) for the same imaginary die.")
z1_probe = (x1_probe - mu1) / s1
z2_probe = (x2_probe - mu2) / s2
logit_probe = b0 + b1 * z1_probe + b2 * z2_probe
p_probe = float(1 / (1 + np.exp(-logit_probe)))
reject_probe = p_probe >= threshold
with np.errstate(divide="ignore"):
    logit_t = float(np.log(threshold) - np.log1p(-threshold))
le1, le2 = st.columns([1.15, 1])
with le1:
    live_equation(
        rf"z_j = \frac{{x_j - \mu_j}}{{s_j}}",
        rf"z_1 = \frac{{{val(x1_probe, '.2f', 5)} - {val(mu1, '.3f')}}}{{{val(s1, '.3f')}}} = {val(z1_probe, '.3f', 5)}"
        rf"\qquad z_2 = \frac{{{val(x2_probe, '.2f', 5)} - {val(mu2, '.3f')}}}{{{val(s2, '.3f')}}} = {val(z2_probe, '.3f', 5)}",
        title="Step 1: standardise the probe die with the mean and sd of lots A-C",
    )
    live_equation(
        rf"P(\text{{fail}}\mid x) = \sigma\!\left({sym('b0', r'\beta_0', 0)} + {sym('b1', r'\beta_1', 1)} z_1 + "
        rf"{sym('b2', r'\beta_2', 2)} z_2\right) = \frac{{1}}{{1 + e^{{-({sym('b0', r'\beta_0', 0)} + "
        rf"{sym('b1', r'\beta_1', 1)} z_1 + {sym('b2', r'\beta_2', 2)} z_2)}}}}",
        rf"P = \frac{{1}}{{1 + e^{{-\left({val(b0, '.3f', 0)} + {val(b1, '.3f', 1)}\cdot{val(z1_probe, '.3f', 5)} + "
        rf"{val(b2, '.3f', 2)}\cdot{val(z2_probe, '.3f', 5)}\right)}}}} = \frac{{1}}{{1 + e^{{-{val(logit_probe, '.3f', 5)}}}}}",
        result=rf"P = {val(p_probe, '.4f', 5)}\ {r'\ge' if reject_probe else '<'}\ {sym('t', 't', 3)} = {val(threshold, '.2f', 3)}"
               rf"\ \Rightarrow\ \text{{{'reject at WS' if reject_probe else 'keep (ship to FT)'}}}",
        title="Step 2: logit (log-odds) through the sigmoid, then the decision rule",
    )
    live_equation(
        rf"{sym('b0', r'\beta_0', 0)} + {sym('b1', r'\beta_1', 1)} z_1 + {sym('b2', r'\beta_2', 2)} z_2 = "
        rf"\ln\frac{{{sym('t', 't', 3)}}}{{1 - {sym('t', 't', 3)}}}",
        rf"{val(b0, '.3f', 0)} + {val(b1, '.3f', 1)}\,z_1 + {val(b2, '.3f', 2)}\,z_2 = "
        rf"\ln\frac{{{val(threshold, '.2f', 3)}}}{{1 - {val(threshold, '.2f', 3)}}} = {val(logit_t, '.3f', 3)}",
        title="Decision boundary: the line where P(fail) equals the threshold (the coloured line on the left chart)",
    )
    live_equation(
        rf"{sym('ts', 't^*', 4)} = \frac{{1}}{{1 + r}} \qquad \text{{cost}} = r\,n_{{\text{{esc}}}} + n_{{\text{{ovk}}}}",
        rf"{sym('ts', 't^*', 4)} = \frac{{1}}{{1 + {val(cost_ratio, '.0f')}}} = {val(t_star, '.4f', 4)} \qquad "
        rf"\text{{cost}}({sym('t', 't', 3)} = {val(threshold, '.2f', 3)}) = {val(cost_ratio, '.0f')}\cdot{val(fn, '.0f')} + {val(fp, '.0f')}",
        result=rf"\text{{cost}} = {cost_now} \quad\text{{vs}}\quad \text{{cost}}({sym('ts', 't^*', 4)}) = {cost_star}",
        title="Cost-optimal threshold and total cost on lot D",
    )
    param_legend([
        (r"\beta_0", "intercept: log-odds of failing for an average die", f"{b0:.3f}", 0),
        (r"\beta_1", "weight of the standardised vref offset", f"{b1:.3f}", 1),
        (r"\beta_2", "weight of the standardised log leakage", f"{b2:.3f}", 2),
        ("t", "decision threshold (slider)", f"{threshold:.2f}", 3),
        ("t^*", "cost-optimal threshold for honest probabilities", f"{t_star:.4f}", 4),
        ("z, P", "the probe die: standardised inputs and predicted probability", f"({z1_probe:.2f},{z2_probe:.2f}),\\ {p_probe:.3f}", 5),
    ])
    st.caption("Move the threshold $t$ slider and watch the purple $t$ term change in the decision rule and the boundary "
               "line move on the left chart; move the probe sliders and watch the sky-blue $z$ and $P$ values and the star move.")
with le2:
    use_style()
    fig_s, ax_s = plt.subplots(figsize=(5.6, 4.4))
    lim = max(8.0, abs(logit_probe) + 1.0)
    zz = np.linspace(-lim, lim, 400)
    ax_s.plot(zz, 1 / (1 + np.exp(-zz)), color="k", lw=1.5, label=r"$\sigma(\ell) = 1/(1+e^{-\ell})$")
    ax_s.axhline(threshold, color=PARAM_COLORS[3], ls="--", label=rf"$t = {threshold:.2f}$")
    if np.isfinite(logit_t) and abs(logit_t) < lim:
        ax_s.axvline(logit_t, color=PARAM_COLORS[3], ls=":", lw=1)
        ax_s.annotate(rf"$\ln\frac{{t}}{{1-t}} = {logit_t:.2f}$", (logit_t, threshold), xytext=(8, -18),
                      textcoords="offset points", color=PARAM_COLORS[3], fontsize=9)
    ax_s.axhline(t_star, color=PARAM_COLORS[4], ls=":", label=rf"$t^* = {t_star:.3f}$")
    ax_s.plot(0, 0.5, "o", color="grey", ms=6)
    ax_s.annotate(r"midpoint $\sigma(0) = 0.5$", (0, 0.5), xytext=(-110, 12), textcoords="offset points", fontsize=8, color="grey")
    ax_s.plot(logit_probe, p_probe, "*", color=PARAM_COLORS[5], ms=16, mec="k", label="probe die")
    ax_s.annotate(rf"$P = {p_probe:.3f}$", (logit_probe, p_probe), xytext=(10, 6), textcoords="offset points",
                  color=PARAM_COLORS[5], fontsize=10)
    ax_s.set(xlabel=r"logit $\ell = \beta_0 + \beta_1 z_1 + \beta_2 z_2$", ylabel=r"$P(\mathrm{fail})$",
             title=r"Sigmoid: logit $\to$ probability", ylim=(-0.03, 1.03))
    ax_s.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    _chart1.pyplot(fig_s)
    plt.close(fig_s)
    _notes1.caption("How to read this chart: x = the logit (score) of a die, y = its predicted fail probability. The black S-curve "
               "is the sigmoid; the sky-blue star is the probe die; dies whose star is above the purple dashed line $t$ are rejected.")

st.markdown(r"*In test terms:* on the left chart each dot is one lot D die placed by its two WS readings (vref offset, log "
            r"leakage) and coloured by its FT result; the purple line is your reject limit $t$ drawn on the combined score, and "
            r"the other two charts show how many FT fails that limit catches and how many good dies it scraps.")
use_style()
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
g1, g2 = np.meshgrid(np.linspace(Xall[:, 0].min(), Xall[:, 0].max(), 200), np.linspace(Xall[:, 1].min(), Xall[:, 1].max(), 200))
pg = model.predict_proba(scaler.transform(np.column_stack([g1.ravel(), g2.ravel()])))[:, 1].reshape(g1.shape)
cs = axes[0].contourf(g1, g2, pg, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35)
if 0 < threshold < 1 and pg.min() < threshold < pg.max():
    axes[0].contour(g1, g2, pg, levels=[threshold], colors=PARAM_COLORS[3], linewidths=2.5)
    axes[0].plot([], [], color=PARAM_COLORS[3], lw=2.5, label=rf"boundary $P = t = {threshold:.2f}$")
xt = Xall[~tr]
axes[0].scatter(xt[y_te == 0, 0], xt[y_te == 0, 1], s=4, color="C0", alpha=0.4, label="FT pass")
axes[0].scatter(xt[y_te == 1, 0], xt[y_te == 1, 1], s=10, color="C3", label="FT fail")
axes[0].plot(x1_probe, x2_probe, "*", color=PARAM_COLORS[5], ms=18, mec="k", label=rf"probe die, $P = {p_probe:.3f}$")
axes[0].annotate(rf"$\ell = {logit_probe:.2f}$", (x1_probe, x2_probe), xytext=(10, 8), textcoords="offset points",
                 color=PARAM_COLORS[5], fontsize=10)
axes[0].set(xlabel=r"$x_1 = v_{\mathrm{ref,WS}} - 1250$ (mV)", ylabel=r"$x_2 = \ln I_{\mathrm{leak,WS}}$",
            title=r"lot D: $P(\mathrm{fail})$ shading, coloured line $P = t$")
axes[0].legend(fontsize=8, loc="lower left")
fig.colorbar(cs, ax=axes[0], label=r"$P(\mathrm{fail})$")
if two_classes:
    fpr, tpr, _ = roc_curve(y_te, p_te)
    axes[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_te, p_te):.3f}")
    axes[1].plot(fp / max(fp + tn, 1), recall, "o", color=PARAM_COLORS[3], ms=9, label=rf"your $t = {threshold:.2f}$")
    axes[1].plot([0, 1], [0, 1], "k:")
    pr_p, pr_r, _ = precision_recall_curve(y_te, p_te)
    axes[2].plot(pr_r, pr_p, label=f"AP = {average_precision_score(y_te, p_te):.3f}")
    axes[2].plot(recall, precision, "o", color=PARAM_COLORS[3], ms=9, label=rf"your $t = {threshold:.2f}$")
    axes[2].axhline(y_te.mean(), color="k", ls=":", label="random = fail rate")
axes[1].set(xlabel=r"false-positive rate $\mathrm{FP}/(\mathrm{FP}+\mathrm{TN})$", ylabel=r"recall $\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$", title="ROC (lot D)")
axes[2].set(xlabel="recall", ylabel=r"precision $\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$", title="precision-recall (lot D)", ylim=(0, 1.02))
axes[1].legend(fontsize=8)
axes[2].legend(fontsize=8)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.caption("How to read these charts. Left: each dot is a lot D die (blue = FT pass, red = FT fail), x = vref offset, "
           "y = log leakage. Background shading = predicted $P(\\text{fail})$ (blue low, red high); the purple line is your threshold $t$, "
           "dies on the red side are rejected. Middle: ROC curve, capture vs false-positive rate (share of good dies "
           "rejected) for every threshold; the purple dot is yours. The dotted diagonal is random guessing; AUC near 1 = "
           "excellent ranking, 0.5 = useless. Right: precision vs capture; the dotted line is random (= fail rate). AP "
           "(average precision) well above the fail rate = useful screen. With rare fails, trust this chart more than ROC.")
if two_classes:
    auc_now = roc_auc_score(y_te, p_te)
    ap_now = average_precision_score(y_te, p_te)
    st.info(f"AUC = {auc_now:.3f} and AP = {ap_now:.3f} (random AP = {y_te.mean():.3f}, so {ap_now / max(y_te.mean(), 1e-12):.1f}x better). "
            + ("ROC looks good but precision is weak: typical of rare fails." if auc_now > 0.85 and ap_now < 0.4 else
               "The two curves agree on how useful the screen is."))

st.subheader("Overkill and escapes for every threshold (lot D)")
grid = np.linspace(0.0, 1.0, 201)
ovk = np.array([np.sum((p_te >= t) & (y_te == 0)) for t in grid])
esc = np.array([np.sum((p_te < t) & (y_te == 1)) for t in grid])
fig2, ax2 = plt.subplots(1, 2, figsize=(13, 3.8))
ax2[0].plot(grid, ovk, label="overkill")
ax2[0].plot(grid, esc, label="escapes")
ax2[0].axvline(threshold, color=PARAM_COLORS[3], ls="--", label=rf"your $t = {threshold:.2f}$")
ax2[0].axvline(t_star, color=PARAM_COLORS[4], ls=":", lw=2, label=rf"$t^* = 1/(1+r) = {t_star:.3f}$")
ax2[0].set(xlabel=r"threshold $t$", ylabel="dies", title="the threshold trades one error for the other")
ax2[0].legend(fontsize=8)
ax2[1].plot(grid, cost_ratio * esc + ovk, color="C4")
ax2[1].axvline(threshold, color=PARAM_COLORS[3], ls="--")
ax2[1].axvline(t_star, color=PARAM_COLORS[4], ls=":", lw=2)
ax2[1].plot(threshold, cost_now, "o", color=PARAM_COLORS[3], ms=8)
ax2[1].annotate(rf"cost$(t) = {cost_now}$", (threshold, cost_now), xytext=(8, 8), textcoords="offset points", color=PARAM_COLORS[3])
ax2[1].set(xlabel=r"threshold $t$", ylabel="total cost", title=rf"cost $= {cost_ratio}\,n_{{\mathrm{{esc}}}} + n_{{\mathrm{{ovk}}}}$")
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read these charts. Left: x = threshold, y = number of dies; blue = overkill (falls as t rises), "
           "orange = escapes (rises as $t$ rises). Purple dashed = your $t$, orange dotted = $t^*$ from the cost ratio. Right: total "
           "cost for every threshold; the lowest point is the best threshold for this lot. Good: your purple line near the bottom of the cost curve.")

st.subheader("Coefficients (per 1 sd of each input)")
st.dataframe(pd.DataFrame({"coef": np.r_[model.intercept_, model.coef_.ravel()],
                           "odds ratio": np.exp(np.r_[model.intercept_, model.coef_.ravel()])},
                          index=["intercept (beta_0)", "vref_ws (beta_1)", "log ileak_ws (beta_2)"]).style.format("{:.4f}"))
st.caption("How to read this table: coef = change in log-odds of failing for a 1-standard-deviation increase in that "
           "input (inputs are standardised on lots A-C); rows are $\\beta_0$, $\\beta_1$, $\\beta_2$. "
           "Odds ratio $= e^{\\beta_j}$: 2 means the odds of failing double per "
           "1 sd; 1 means no effect; below 1 means the input lowers the risk. The intercept $\\beta_0$ is the log-odds for an average die.")
st.info("Things to try: threshold 0.5 vs t* at fail rate 0.05 (most fails escape at 0.5); class_weight on: AUC barely "
        "moves but the mean predicted P(fail) jumps far above the observed rate; fail rate 0.005: the PR curve "
        "collapses while ROC still looks good; $\\log_{10} C = -3$: everything shrinks toward the base rate.")
with st.expander("Key takeaways", expanded=False):
    st.markdown(
        "- Logistic regression outputs a probability of failing; the reject decision comes from a threshold you choose.\n"
        "- The threshold trades overkill against escapes; with costs known, $t^* = 1/(1 + r)$ for honest probabilities.\n"
        "- 0.5 is rarely the right threshold when fails are rare or escapes are expensive.\n"
        "- ROC/AUC can look good on rare fails while precision is poor; check the precision-recall curve.\n"
        "- class_weight='balanced' distorts the probabilities; regularisation (small $C$) shrinks them toward the base rate.")
    st.markdown("**Key formula:**")
    st.latex(r"P(\text{fail}\mid x) = \sigma(\beta_0 + \beta^\top x) = \frac{1}{1 + e^{-(\beta_0 + \beta^\top x)}}"
             r"\qquad t^* = \frac{1}{1 + c_{\text{esc}}/c_{\text{ovk}}}")
    st.markdown(
        "- $x$: the die's WS readings (vref offset $x_1$, log leakage $x_2$), standardised to $z_j = (x_j - \\mu_j)/s_j$ with the mean $\\mu_j$ and sd $s_j$ of lots A-C.\n"
        "- $\\beta^\\top x$: short for $\\beta_1 z_1 + \\beta_2 z_2$.\n"
        "- $\\beta_0$: intercept; $\\beta$: the coefficients; $\\beta_0 + \\beta^\\top x$: the logit (log-odds of failing).\n"
        "- $\\sigma$: the sigmoid, which turns any score into a probability between 0 and 1.\n"
        "- $t^*$: cost-optimal threshold; $r = c_{\\text{esc}}/c_{\\text{ovk}}$: cost of one escape divided by cost of one overkill (the cost slider).")
    st.markdown("**Go deeper:** `modules/b1_linear/m09_logistic_regression/lesson.ipynb`")
module_nav("m09_logistic_regression")
