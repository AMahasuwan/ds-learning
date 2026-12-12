"""m30 Hidden Markov models: handler-state explorer (simulated hidden states vs Viterbi, posteriors, live forward recursion, HMM filter alarm vs a run rule)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import HANDLER_BINS, HANDLER_STATES, hmm_sample  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import assignment_panel, demo_block, module_nav  # noqa: E402
st.title("m30 Hidden Markov model (HMM) explorer")
assignment_panel("m30_hmm")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **hidden Markov model** describes a system whose real condition (the **hidden state**) you never see, "
        "only noisy observations it produces. Here the hidden state is the condition of one handler / contactor "
        "site: **good**, **intermittent contact** or **failing**. Every touchdown you only see the **bin**: pass, "
        "contact (open/short) fail, or parametric fail.\n\n"
        r"Two ingredients: the **transition matrix** $A$ ($A_{ij}$ = probability to go from state $i$ to state $j$ "
        r"at the next touchdown; a large diagonal means states persist) and the **emission matrix** $B$ "
        r"($B_j(o)$ = probability of bin $o$ in state $j$). Three algorithms answer three questions: the **forward "
        r"algorithm** gives the likelihood and the real-time state probability $P(s_t \mid o_{1:t})$; **Viterbi** "
        r"gives the single most likely state path; **Baum-Welch** (EM, as in m19) learns $A$ and $B$ from bins alone.\n\n"
        "**Analogy:** you cannot see the weather, only whether a friend carries an umbrella. Umbrella days come in "
        "runs because rain persists; from the runs you infer the hidden weather.\n\n"
        "**The data here:** a simulated bin sequence of one site, generated from the $A$ and $B$ you set with the "
        "sliders. The page decodes it with the true parameters (in real life you would first fit them with "
        "Baum-Welch, see the lesson).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Keep the defaults and look at the top chart -> the orange Viterbi path follows the blue true state "
        "closely -> because the states persist and emit different bins.\n"
        r"2. Lower **P(contact fail | intermittent)** to 0.10 -> the Viterbi path misses most intermittent stretches "
        "-> because the intermittent state now emits almost the same bins as the good one: the data has no evidence.\n"
        r"3. Lower **stay good** to 0.85 -> states switch every few touchdowns and the decode gets noisier -> short "
        "stretches give the filter too little evidence before the state changes again.\n"
        r"4. Move the **probe touchdown** -> the live equation shows the forward step at that touchdown: yesterday's "
        r"belief pushed through $A$ (predict), times the bin likelihood $B_j(o_t)$ (update), normalised.\n"
        "5. Move the **alarm threshold** -> watch false alarms and sensitivity of the HMM filter trade off, and compare "
        "with the run rule '3 fails in the last 10 touchdowns'.")
use_style()
_chart1, _ctl1, _notes1 = demo_block("30_hmm_1")
c1 = c2 = c3 = _ctl1
a_good = c1.slider("stay good  A(good, good)", 0.80, 0.995, 0.97, step=0.005, format="%.3f",
                   help="Probability that a good site is still good at the next touchdown. Mean good stretch = "
                        "1 / (1 - value) touchdowns (0.97 -> 33). Real handlers: 0.99 or higher.")
a_int = c1.slider("stay intermittent  A(int, int)", 0.50, 0.98, 0.85, step=0.01,
                  help="Persistence of the intermittent-contact state. 0.85 -> stretches of about 7 touchdowns. The "
                       "rest of the row goes 2/3 back to good, 1/3 on to failing.")
a_fail = c1.slider("stay failing  A(fail, fail)", 0.50, 0.98, 0.90, step=0.01,
                   help="Persistence of the failing state (until someone cleans or replaces the contactor). The rest "
                        "of the row goes 80 % to intermittent, 20 % to good.")
cf_int = c2.slider("P(contact fail | intermittent)", 0.05, 0.80, 0.40, step=0.05,
                   help="How strongly the intermittent state shows itself in the bins. The good state has 0.02. The "
                        "closer the two, the harder the states are to tell apart.")
pf_fail = c2.slider("P(param fail | failing)", 0.10, 0.80, 0.45, step=0.05,
                    help="Share of parametric fails when the site is failing; the rest splits 55/45 between pass and "
                         "contact fail.")
n = c2.slider("number of touchdowns", 200, 1000, 500, step=50,
              help="Length of the simulated sequence. Longer = more state visits; the page stays fast up to 1000.")
seed = c3.number_input("Seed", min_value=0, max_value=10000, value=0, step=1,
                       help="Seed of the simulation; change it to see another realisation of the same model.")
thr = c3.slider("alarm threshold on P(not good | past)", 0.10, 0.90, 0.50, step=0.05,
                help="The filter alarms when the real-time probability that the site is not good exceeds this. "
                     "Lower = earlier alarms but more false alarms. 0.5 is a neutral start.")
probe = c3.slider("probe touchdown t", 1, int(n) - 1, min(40, int(n) - 1),
                  help="Touchdown whose forward step (predict -> update) is shown in the live equation and bar chart.")
A = np.array([[a_good, (1 - a_good) * 5 / 6, (1 - a_good) / 6],
              [(1 - a_int) * 2 / 3, a_int, (1 - a_int) / 3],
              [(1 - a_fail) * 0.2, (1 - a_fail) * 0.8, a_fail]])
B = np.array([[0.95, 0.02, 0.03], [0.95 - cf_int, cf_int, 0.05], [(1 - pf_fail) * 0.55, (1 - pf_fail) * 0.45, pf_fail]])
pi = np.array([0.90, 0.08, 0.02])
@st.cache_data(show_spinner=False)
def run(A_, B_, pi_, n_, seed_):
    s_, o_ = hmm_sample(A_, B_, pi_, int(n_), seed=int(seed_))
    T, K = len(o_), len(pi_)
    al, c, pred = np.zeros((T, K)), np.zeros(T), np.zeros((T, K))
    pred[0] = pi_
    a = pi_ * B_[:, o_[0]]
    c[0] = a.sum()
    al[0] = a / c[0]
    for t in range(1, T):
        pred[t] = al[t - 1] @ A_
        a = pred[t] * B_[:, o_[t]]
        c[t] = a.sum()
        al[t] = a / c[t]
    be = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        be[t] = A_ @ (B_[:, o_[t + 1]] * be[t + 1]) / c[t + 1]
    gam = al * be
    lA, lB = np.log(A_), np.log(B_)
    d = np.log(pi_) + lB[:, o_[0]]
    psi = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        cand = d[:, None] + lA
        psi[t] = cand.argmax(0)
        d = cand.max(0) + lB[:, o_[t]]
    path = np.zeros(T, dtype=int)
    path[-1] = d.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = psi[t, path[t]]
    return s_, o_, al, pred, c, gam, path, float(d.max())
s, o, alpha, pred, cc, gamma, vpath, vlog = run(A, B, pi, n, seed)
loglik = float(np.log(cc).sum())
acc_v = float(np.mean(vpath == s))
acc_map = float(np.mean(gamma.argmax(1) == s))
p_bad = alpha[:, 1] + alpha[:, 2]
alarm_hmm = p_bad > thr
fails = (o > 0).astype(int)
cs = np.r_[0, np.cumsum(fails)]
win = cs[1:] - cs[np.maximum(np.arange(1, len(o) + 1) - 10, 0)]
alarm_run = win >= 3
bad = s > 0
def rates(al_):
    fa = float(al_[~bad].mean()) if (~bad).any() else float("nan")
    se = float(al_[bad].mean()) if bad.any() else float("nan")
    return fa, se
fa_h, se_h = rates(alarm_hmm)
fa_r, se_r = rates(alarm_run)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Viterbi accuracy vs true state", f"{acc_v:.1%}")
m2.metric("per-step argmax of posterior", f"{acc_map:.1%}")
m3.metric("log-likelihood log P(bins)", f"{loglik:.1f}")
m4.metric("share of touchdowns not good", f"{bad.mean():.1%}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        "- **Viterbi accuracy**: share of touchdowns where the single most likely path equals the true (simulated) "
        "state. Only computable here because the data is synthetic.\n"
        r"- **argmax of posterior**: the state with the highest smoothed probability $\gamma_t$ at each step "
        "separately; usually close to Viterbi, sometimes slightly better per step.\n"
        r"- **log-likelihood** $\sum_t \log c_t$: how probable the bin sequence is under the current $A$, $B$; "
        "Baum-Welch maximises it when fitting.\n"
        "- **share not good**: how often the simulated site was intermittent or failing.")
# ---------------------------------------------------------------- live forward step
t = int(probe)
j_show = 2
names = HANDLER_STATES
st.markdown(rf"**Live equation: one forward step at touchdown $t = {t}$** (observed bin: `{HANDLER_BINS[o[t]]}`)")
terms = " + ".join(rf"{val(alpha[t - 1, i], '.3f', 0)}\cdot{val(A[i, j_show], '.3f', 0)}" for i in range(3))
live_equation(
    symbolic=(rf"\hat\alpha_t(j) = \frac{{1}}{{{sym('c', 'c_t', 3)}}}\,"
              rf"\underbrace{{\Big[\sum_i {sym('a', r'\hat\alpha_{t-1}(i)', 0)}\,A_{{ij}}\Big]}}_{{\text{{predict}}}}\;"
              rf"\underbrace{{{sym('b', 'B_j(o_t)', 1)}}}_{{\text{{update}}}}"),
    substituted=(rf"\hat\alpha_{{{t}}}(\text{{failing}}) = \frac{{1}}{{{val(cc[t], '.4f', 3)}}}\,"
                 rf"\big[{terms}\big]\cdot{val(B[j_show, o[t]], '.3f', 1)}"
                 rf" = \frac{{{val(pred[t, j_show], '.4f', 0)}\cdot{val(B[j_show, o[t]], '.3f', 1)}}}{{{val(cc[t], '.4f', 3)}}}"),
    result=(rf"P(s_{{{t}}} \mid o_{{1:{t}}}) = (\text{{good}}\ {val(alpha[t, 0], '.3f', 2)},\ "
            rf"\text{{int.}}\ {val(alpha[t, 1], '.3f', 2)},\ \text{{failing}}\ {val(alpha[t, 2], '.3f', 2)}),\qquad "
            rf"\log P(o_{{1:T}}) = \textstyle\sum_t \log c_t = {loglik:.1f}"),
    title="Predict with the transition matrix, update with the emission probability of the observed bin, normalise",
)
param_legend([
    (r"\hat\alpha_{t-1}(i)", "belief about the state at the previous touchdown (input of the predict step)",
     ", ".join(f"{v:.3f}" for v in alpha[t - 1]), 0),
    (r"\sum_i \hat\alpha_{t-1}(i)A_{ij}", "predicted probability of each state before seeing bin t (blue bars)",
     ", ".join(f"{v:.3f}" for v in pred[t]), 0),
    ("B_j(o_t)", f"probability of the observed bin '{HANDLER_BINS[o[t]]}' in each state (vermillion bars)",
     ", ".join(f"{v:.3f}" for v in B[:, o[t]]), 1),
    ("c_t", "normaliser = P(o_t | o_1..t-1), its log adds to the log-likelihood", f"{cc[t]:.4f}", 3),
    (r"\hat\alpha_t(j)", "filtered (real-time) state probability after the update (green bars)",
     ", ".join(f"{v:.3f}" for v in alpha[t]), 2),
])
shift = int(np.argmax(np.abs(alpha[t] - pred[t])))
if B[:, o[t]].max() / B[:, o[t]].min() < 2:
    st.info(f"At touchdown {t} the bin '{HANDLER_BINS[o[t]]}' is almost equally likely in every state: the update "
            "barely moves the belief, so the prediction (memory of the past) dominates.")
else:
    st.info(f"At touchdown {t} the bin '{HANDLER_BINS[o[t]]}' moves the belief most for state '{names[shift]}' "
            f"({pred[t, shift]:.2f} -> {alpha[t, shift]:.2f}). True state: '{names[s[t]]}', Viterbi: "
            f"'{names[vpath[t]]}'.")
# ---------------------------------------------------------------- main chart
st.markdown("*In test terms: the top panel is what really happened to the site (blue, never visible on a real "
            "tester) and what the Viterbi decoder reconstructs from the bins alone (orange); the dots underneath are "
            "the bins you actually log. The dashed line is the probe touchdown.*")
fig, axes = plt.subplots(2, 1, figsize=(13, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
tt = np.arange(len(o))
axes[0].step(tt, s, where="mid", color=PARAM_COLORS[0], lw=2, label="true hidden state")
axes[0].step(tt, vpath + 0.08, where="mid", color=PARAM_COLORS[4], lw=1.5, label="Viterbi decode (+0.08 offset)")
axes[0].set(yticks=[0, 1, 2], yticklabels=names, title=f"Hidden state vs Viterbi decode: accuracy {acc_v:.1%}")
axes[0].legend(fontsize=8, loc="upper right", ncol=2)
for b_, col in zip(range(3), [PARAM_COLORS[2], PARAM_COLORS[1], PARAM_COLORS[3]]):
    m_ = o == b_
    axes[1].scatter(tt[m_], o[m_], s=7, color=col)
axes[1].set(yticks=[0, 1, 2], yticklabels=HANDLER_BINS, xlabel="touchdown", title="observed bins")
for ax_ in axes:
    ax_.axvline(t, color="k", ls="--", lw=1)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: top, blue = the simulated true state of the site at each touchdown, orange = "
           "the most likely state path given all bins (Viterbi). Where orange follows blue, the bins carried enough "
           "evidence. Bottom: green dots = pass, vermillion = contact fail, purple = parametric fail. Clusters of "
           "fails are what lets the model infer a bad stretch; isolated fails in a good stretch are ignored as noise.")
if acc_v < 0.8:
    st.warning(f"Viterbi accuracy is only {acc_v:.0%}: the states emit bins that are too similar, or they switch "
               "too fast to accumulate evidence. Better observations (e.g. a contact-resistance reading), not a "
               "better algorithm, are the fix.")
else:
    st.success(f"Viterbi recovers {acc_v:.0%} of the touchdowns' states from bins alone.")
# ---------------------------------------------------------------- posterior chart + probe bars
fig2, ax2 = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={"width_ratios": [3, 1]})
ax2[0].stackplot(tt, gamma.T, colors=[PARAM_COLORS[2], PARAM_COLORS[4], PARAM_COLORS[3]], alpha=0.55,
                 labels=[f"smoothed P({nm})" for nm in names])
ax2[0].plot(tt, p_bad, color="k", lw=1.2, label="filtered P(not good | past)")
ax2[0].axhline(thr, color=PARAM_COLORS[1], ls="--", lw=1.5, label=f"alarm threshold {thr:.2f}")
ax2[0].axvline(t, color="k", ls=":", lw=1)
ax2[0].set(xlabel="touchdown", ylabel="probability", ylim=(0, 1), title="Posterior state probabilities")
ax2[0].legend(fontsize=7, loc="upper right", ncol=3)
xk = np.arange(3)
ax2[1].bar(xk - 0.27, pred[t], 0.27, color=PARAM_COLORS[0], label="predict")
ax2[1].bar(xk, B[:, o[t]], 0.27, color=PARAM_COLORS[1], label=r"$B_j(o_t)$")
ax2[1].bar(xk + 0.27, alpha[t], 0.27, color=PARAM_COLORS[2], label="updated")
ax2[1].set_xticks(xk, ["good", "int.", "failing"])
ax2[1].set(ylim=(0, 1.05), title=f"Forward step at t = {t}")
ax2[1].legend(fontsize=7)
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read these charts. **Left**: coloured bands = smoothed probability of each state given the whole "
           "sequence (past and future; green good, orange intermittent, purple failing; they stack to 1). Black line "
           "= the filtered probability of 'not good' using only the past: the one a live alarm can use; it reacts a "
           "few touchdowns later than the bands. Dashed line = alarm threshold. **Right**: the forward step at the "
           "probe: blue = prediction from the previous belief, vermillion = how likely today's bin is in each state, "
           "green = the normalised product.")
# ---------------------------------------------------------------- alarm comparison
tab = pd.DataFrame({"alarm": [f"HMM filter P(not good) > {thr:.2f}", "run rule: >= 3 fails in last 10"],
                    "false-alarm rate (good touchdowns)": [fa_h, fa_r],
                    "sensitivity (not-good touchdowns)": [se_h, se_r]})
st.dataframe(tab.round(3), hide_index=True, width="stretch")
st.caption("How to read this table: false-alarm rate = share of truly good touchdowns that raise an alarm (lower is "
           "better); sensitivity = share of truly intermittent/failing touchdowns that raise one (higher is better). "
           "Both alarms see exactly the same bins.")
if fa_h < fa_r and se_h >= se_r - 0.05:
    st.info(f"The HMM filter alarms on {fa_h:.1%} of good touchdowns vs {fa_r:.1%} for the run rule at a similar "
            "sensitivity: it weighs each bin by its likelihood in each state and remembers how persistent states are.")
else:
    st.warning("At this threshold the HMM filter is not better than the run rule on both scores: move the threshold "
               "(it trades delay against false alarms like a control limit) and tune it on historical sequences.")
st.info("Things to try: P(contact fail | intermittent) = 0.1 (states become indistinguishable), stay good = 0.85 "
        "(fast switching), threshold 0.2 vs 0.8 (false alarms vs sensitivity).")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m30 HMM", [
        {"concept": r"Forward algorithm (scaled): filtered $P(s_t \mid o_{1:t})$",
         "formula": r"\hat\alpha_t(j) \propto \Big[\sum_i \hat\alpha_{t-1}(i)A_{ij}\Big]B_j(o_t)",
         "ds_role": "Online state estimation / sequential Bayes",
         "ds_detail": "Recursive predict-update of a belief over discrete states; the discrete twin of the Kalman "
                      "filter (m29). Gives a real-time probability, not just a label.",
         "elec": "Handler / contactor health alarm",
         "elec_detail": "Data: the bin of every touchdown per site, in time order. Decision: stop and clean the "
                        "contactor when P(not good) passes a threshold. Pitfall: alarming on smoothed probabilities "
                        "looks good on history but uses the future."},
        {"concept": r"Viterbi: most likely state path",
         "formula": r"\delta_t(j) = \max_i[\delta_{t-1}(i) + \log A_{ij}] + \log B_j(o_t)",
         "ds_role": "Sequence labelling / segmentation",
         "ds_detail": "Dynamic programming over $K^T$ paths in $O(TK^2)$; the same idea labels speech, genes and "
                      "text.",
         "elec": "Segment a tester log into good / bad periods",
         "elec_detail": "Data: bins or fail flags per touchdown over a shift. Decision: which units were tested while "
                        "the site was bad (retest candidates). Pitfall: the labels are only as good as the emission "
                        "contrast between states."},
        {"concept": r"Baum-Welch (EM): expected counts",
         "formula": r"A_{ij} = \frac{\sum_t \xi_t(i,j)}{\sum_t \gamma_t(i)}",
         "ds_role": "Latent-variable model fitting (EM)",
         "ds_detail": "Same E/M structure as the GMM of m19 with a Markov chain on the labels; monotone but local, "
                      "and the state labels can switch between fits.",
         "elec": "Learn handler behaviour from history",
         "elec_detail": "Data: months of bin sequences per site (`lengths` per sequence). Decision: typical dwell "
                        "times 1/(1-A_ii) of intermittent episodes, used for maintenance intervals. Pitfall: several "
                        "random starts and relabelling by P(pass) are mandatory."},
        {"concept": r"Gaussian HMM: regime switching",
         "formula": r"y_t \mid s_t = j \sim \mathcal N(\mu_j, \sigma_j^2)",
         "ds_role": "Change-point / regime detection in time series",
         "ds_detail": "A non-stationary series modelled as stationary pieces with Markov switching; complements "
                      "ARIMA (m28) and the Kalman filter (m29).",
         "elec": "Yield regime changes",
         "elec_detail": "Data: daily or per-lot FT yield. Decision: when did the product enter a degraded regime, "
                        "and is it still in it? Pitfall: a slow drift is not a regime switch: use m29 for drifts."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF datalogs take, per site, the hard/soft bin of every touchdown in time order (PRR records "
        "with the handler site number); map bins to a few groups: pass / contact fail / other fail.\n"
        "2. Concatenate the sequences of all sites and keep the length of each (hmmlearn `lengths`).\n"
        "3. `CategoricalHMM(n_components=3, n_iter=300, random_state=s).fit(X, lengths)` for several seeds; keep the "
        "best `score`, relabel the states by P(pass), compare K = 2, 3, 4 with BIC.\n"
        "4. Run the forward filter on new touchdowns and alarm on P(not good); check false alarms and delay on a "
        "held-out week before using it live.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- The quantity drifts smoothly instead of jumping between a few states: use a Kalman filter (m29) or "
        "ARIMA (m28).\n"
        "- The order of the data carries no meaning (shuffled dies, independent units): use a mixture model (m19).\n"
        "- State durations are strongly regular (e.g. maintenance every 500 touchdowns): the geometric dwell time of "
        "an HMM is wrong; use a semi-Markov model or time features.\n"
        "- The states emit almost the same observations: no algorithm can separate them; add better measurements.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Speech recognition**: hidden phonemes emitting acoustic frames (the classic HMM application).\n"
        "- **Bioinformatics**: gene finding and protein families (coding / non-coding regions).\n"
        "- **Finance**: bull / bear market regimes from returns (Gaussian HMM).\n"
        "- **Predictive maintenance**: machine health states from alarm codes.")
st.subheader("Key takeaways")
st.markdown(
    r"- An HMM = a Markov chain of hidden states ($A$, $\pi$) plus an emission distribution per state ($B$)." "\n"
    r"- Forward: predict with $A$, update with $B_j(o_t)$, normalise; $\log P(o) = \sum_t \log c_t$." "\n"
    r"- Viterbi replaces the sum by a max (in logs) for the best path; $\gamma$ gives per-step smoothed probabilities." "\n"
    r"- Baum-Welch = EM with expected transition and emission counts; local optima and label switching." "\n"
    "- Live alarms must use the filtered probability; states are only as separable as their emissions.")
st.markdown("**Key formula**")
st.latex(r"\hat\alpha_t(j) = \frac{1}{c_t}\Big[\sum_{i=1}^{K}\hat\alpha_{t-1}(i)\,A_{ij}\Big]B_j(o_t),\qquad "
         r"\log P(o_{1:T}) = \sum_{t=1}^{T}\log c_t")
st.markdown(
    r"- $\hat\alpha_t(j)$: probability that the site is in state $j$ at touchdown $t$ given the bins so far; "
    r"$A_{ij}$: transition probability; $B_j(o_t)$: probability of the observed bin in state $j$; $c_t$: normaliser.")
module_nav("m30_hmm")
