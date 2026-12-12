"""m29 Kalman filter: Q/R explorer on a drifting tester reference (estimate vs readings, live predict/update at a probe step, covariance and gain converging to steady state, EWMA link, limit alarm)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import kalman_drift_track  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import assignment_panel, demo_block, module_nav  # noqa: E402
CITE = "NIST/SEMATECH e-Handbook › 6.4.4.2 Stationarity › p.1843; › 6.6.2.4 Model Validation (Ljung-Box) › p.1979"
st.title("m29 Kalman filter explorer")
assignment_panel("m29_kalman_filter")
with st.expander("What is this?", expanded=True):
    st.markdown(
        r"A **Kalman filter** tracks a hidden quantity that drifts over time (here: the true vref deviation of a tester, "
        r"in mV) from noisy readings. It keeps a **belief** about the true value as a Gaussian $\mathcal N(\hat x_t, P_t)$: "
        r"an estimate $\hat x_t$ and its variance $P_t$. At every touchdown it does two steps:"
        "\n\n"
        r"- **Predict**: the true value may have moved, so the belief widens: $P_t^- = P_{t-1} + Q$."
        "\n"
        r"- **Update**: blend the prediction with the new reading $z_t$ using the **Kalman gain** "
        r"$K_t = P_t^-/(P_t^- + R)$: $\hat x_t = \hat x_t^- + K_t(z_t - \hat x_t^-)$, and the belief sharpens: "
        r"$P_t = (1-K_t)P_t^-$."
        "\n\n"
        r"$Q$ = how much the truth can move per touchdown (process noise variance); $R$ = how noisy one reading is "
        r"(measurement noise variance, from a gauge study). Only their ratio $Q/R$ shapes the estimate: small = smooth "
        r"but slow, large = fast but noisy. Once $P_t$ settles, the filter is exactly an **EWMA** with "
        r"$\lambda = K_\infty$."
        "\n\n"
        "**Analogy:** navigating a ship in fog: dead reckoning (predict) gets less certain the longer you sail; a "
        "glimpse of a lighthouse (a reading) pulls your position estimate toward it, in proportion to how much more you "
        "trust the lighthouse than your reckoning.\n\n"
        r"**The data here:** `kalman_drift_track`: 200 touchdowns, the true level random-walks with $q_{true} = 0.01$ "
        r"mV$^2$, each reading adds noise with $r_{true} = 1$ mV$^2$; optional probe-card step at touchdown 120. "
        f"Sources: {CITE}.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Leave $\log_{10} Q = -2$ and $\log_{10} R = 0$ (the true values) -> the blue estimate follows the black "
        "truth with an honest band; the metrics show NIS close to 1 and a band coverage near 95 % -> the filter's "
        "assumptions match the data.\n"
        r"2. Lower $\log_{10} Q$ to -4 -> the estimate becomes very smooth but lags behind the truth; NIS rises above 1 "
        "-> the filter believes the tester cannot drift, so it is surprised by every real change.\n"
        r"3. Raise $\log_{10} Q$ to 0 -> the estimate copies the noisy readings; NIS falls below 1 -> too much trust in "
        "single readings.\n"
        r"4. Move the **probe touchdown** slider -> the live equation shows predict and update with the numbers at that "
        r"step, and the purple marker shows where it sits; early steps have a large gain (little knowledge), later ones "
        r"settle at $K_\infty$.\n"
        "5. Tick **probe-card step** -> watch the delay before the estimate crosses the recalibration limit, then tick "
        r"**reset P at the step** -> the filter forgets its old certainty and follows the step at once.")
use_style()
_chart1, _ctl1, _notes1 = demo_block("29_kalman_filter_1")
c1 = c2 = c3 = _ctl1
logq = c1.slider(r"filter process noise $\log_{10} Q$", -4.0, 0.0, -2.0, step=0.25,
                 help="How much the filter assumes the true vref can move per touchdown (variance, mV^2, log scale). "
                      "True value here: -2 (Q = 0.01). Small = smooth but slow; large = fast but noisy.")
logr = c1.slider(r"filter measurement noise $\log_{10} R$", -2.0, 1.0, 0.0, step=0.25,
                 help="How noisy the filter assumes one reading is (variance, mV^2, log scale). True value here: 0 "
                      "(R = 1). In practice take it from a gauge repeatability study.")
step_on = c2.checkbox("probe-card step at touchdown 120", value=False,
                      help="Adds a sudden +step to the true level at touchdown 120 (a probe-card change).")
step_size = c2.slider("step size (mV)", 0.5, 5.0, 3.0, step=0.5,
                      help="Size of the probe-card step; only used when the step is ticked.")
reset_p = c2.checkbox("reset P at the step (logged event)", value=False,
                      help="At a known maintenance event set P = 10 R so the filter forgets its old certainty. "
                           "Recommended whenever the event is logged.")
limit = c3.slider("recalibration limit (mV)", 0.5, 5.0, 2.0, step=0.25,
                  help="Alarm when the estimate (or a raw reading) is above this deviation.")
seed = c3.number_input("Seed", value=4, step=1, min_value=0, max_value=999,
                       help="Seed of the synthetic tester log; change it to see another drift path.")
N = 200
probe = c3.slider("probe touchdown t", 0, N - 1, 40,
                  help="The step whose predict / update numbers are shown in the live equation.")
@st.cache_data(show_spinner=False)
def make_data(seed_, step_on_, step_size_):
    d = kalman_drift_track(N, q=0.01, r=1.0, step_at=120 if step_on_ else None, step_size=float(step_size_), seed=int(seed_))
    return d["z"].to_numpy(), d["x_true"].to_numpy()
@st.cache_data(show_spinner=False)
def run_filter(z_, q_, r_, reset_):
    n = len(z_)
    xp, Pp, K, xf, Pf, nu, S = (np.zeros(n) for _ in range(7))
    x, P = float(z_[0]), float(r_)
    for t in range(n):
        if t > 0:
            P = P + q_
        if reset_ and t == 120:
            P = 10 * r_
        xp[t], Pp[t] = x, P
        S[t] = P + r_
        K[t] = P / S[t]
        nu[t] = z_[t] - x
        x = x + K[t] * nu[t]
        P = (1 - K[t]) * P
        xf[t], Pf[t] = x, P
    return xp, Pp, K, xf, Pf, nu, S
z, x_true = make_data(seed, step_on, step_size)
Q, R = 10 ** logq, 10 ** logr
xp, Pp, K, xf, Pf, nu, S = run_filter(z, Q, R, bool(reset_p and step_on))
Pm_inf = (Q + np.sqrt(Q * Q + 4 * Q * R)) / 2
K_inf = Pm_inf / (Pm_inf + R)
# ---------------------------------------------------------------- live equation
t = int(probe)
st.markdown(r"**Live equation: predict and update at the probe touchdown**")
live_equation(
    symbolic=(rf"{sym('Pm', 'P_t^-', 0)} = P_{{t-1}} + {sym('Q', 'Q', 4)},\quad "
              rf"{sym('K', 'K_t', 1)} = \frac{{{sym('Pm', 'P_t^-', 0)}}}{{{sym('Pm', 'P_t^-', 0)} + {sym('R', 'R', 5)}}},\quad "
              rf"{sym('x', r'\hat x_t', 2)} = \hat x_t^- + {sym('K', 'K_t', 1)}\,({sym('z', 'z_t', 7)} - \hat x_t^-),\quad "
              rf"{sym('P', 'P_t', 3)} = (1 - {sym('K', 'K_t', 1)})\,{sym('Pm', 'P_t^-', 0)}"),
    substituted=(rf"P_{{{t}}}^- = {val(Pp[t], '.4f', 0)},\quad K_{{{t}}} = \frac{{{val(Pp[t], '.4f', 0)}}}"
                 rf"{{{val(Pp[t], '.4f', 0)} + {val(R, '.3g', 5)}}} = {val(K[t], '.4f', 1)},\quad "
                 rf"\hat x_{{{t}}} = {val(xp[t], '.3f')} + {val(K[t], '.4f', 1)}\,({val(z[t], '.3f', 7)} - {val(xp[t], '.3f')})"),
    result=(rf"\hat x_{{{t}}} = {xf[t]:.3f}\ \text{{mV}},\quad P_{{{t}}} = {Pf[t]:.4f},\quad "
            rf"\text{{band}}\ \pm 2\sqrt{{P_t}} = \pm {2 * np.sqrt(Pf[t]):.3f}\ \text{{mV}},\quad K_\infty = {K_inf:.4f}"),
    title=f"Touchdown {t}: Q = {Q:.3g}, R = {R:.3g} (Q/R = {Q / R:.3g})",
)
param_legend([
    ("Q", "process noise variance assumed by the filter (how far the truth may move per touchdown)", f"{Q:.3g}", 4),
    ("R", "measurement noise variance assumed by the filter (one reading's noise)", f"{R:.3g}", 5),
    ("P_t^-", "predicted variance before the reading (blue line, lower chart)", f"{Pp[t]:.4f}", 0),
    ("K_t", "Kalman gain: share of the surprise believed (vermillion line, lower chart)", f"{K[t]:.4f}", 1),
    ("z_t", "the reading at the probe touchdown (grey dot, ringed)", f"{z[t]:.3f}", 7),
    (r"\hat x_t", "updated estimate (green line and purple marker, main chart)", f"{xf[t]:.3f}", 2),
    ("P_t", "updated variance (pink line, lower chart)", f"{Pf[t]:.4f}", 3),
])
# ---------------------------------------------------------------- metrics + interpretation
rmse_raw = float(np.sqrt(np.mean((z - x_true) ** 2)))
rmse_kf = float(np.sqrt(np.mean((xf - x_true) ** 2)))
nis = float(np.mean(nu ** 2 / S))
cover = float(np.mean(np.abs(x_true - xf) <= 2 * np.sqrt(Pf)))
u = nu / np.sqrt(S)
lag1 = float(np.corrcoef(u[:-1], u[1:])[0, 1])
m1, m2, m3, m4 = st.columns(4)
m1.metric("RMSE raw / Kalman (mV)", f"{rmse_raw:.3f} / {rmse_kf:.3f}")
m2.metric("mean NIS (ideal 1)", f"{nis:.2f}")
m3.metric("band coverage (ideal 0.95)", f"{cover:.2f}")
m4.metric("lag-1 autocorr of innovations", f"{lag1:+.2f}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        "- **RMSE**: typical error against the (normally unknown) truth, for single readings and for the estimate.\n"
        r"- **NIS** = mean of $\nu_t^2/S_t$, the squared surprise divided by the variance the filter expected. About 1 "
        "when Q and R are right; above 1 = the filter is overconfident; below 1 = underconfident.\n"
        r"- **band coverage**: share of touchdowns where the truth is inside $\hat x_t \pm 2\sqrt{P_t}$.\n"
        "- **lag-1 autocorrelation of the innovations**: positive = the filter lags (Q too small), negative = it chases "
        "noise (Q too large). White innovations mean the model has used all the information.")
if nis > 1.5 or lag1 > 0.3:
    st.warning(f"NIS = {nis:.2f}, lag-1 = {lag1:+.2f}: the filter is surprised too often and its errors are one-sided: "
               "Q is too small (or R too small) for this tester, so the estimate lags real drift. Raise Q.")
elif nis < 0.6 or lag1 < -0.25:
    st.warning(f"NIS = {nis:.2f}, lag-1 = {lag1:+.2f}: the filter expects bigger surprises than it gets and chases "
               "noise: Q (or R) is too large. Lower Q.")
else:
    st.info(f"NIS = {nis:.2f} and lag-1 = {lag1:+.2f}: the innovations look white; the assumed Q/R = {Q / R:.3g} is "
            f"consistent with the data. The estimate reduces the error from {rmse_raw:.2f} to {rmse_kf:.2f} mV.")
# ---------------------------------------------------------------- main chart
tt = np.arange(N)
true_cross = int(np.argmax(x_true > limit)) if (x_true > limit).any() else None
alarm_raw = z > limit
alarm_kf = xf > limit
st.markdown("*In test terms: each grey dot is one vref reading at one touchdown; the black line is the true "
            "deviation of the tester (unknown in real life); the green line is the filter's running best estimate with "
            "its 95 % band; the red dashed line is the recalibration limit; triangles mark alarms from single readings, "
            "the green diamond the first alarm from the estimate.*")
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.plot(tt, z, ".", ms=4, color=PARAM_COLORS[7], alpha=0.6, label=r"reading $z_t$")
ax.plot(tt, x_true, color="k", lw=1.2, label=r"true level $x_t$")
ax.plot(tt, xf, color=PARAM_COLORS[2], lw=2, label=r"estimate $\hat x_t$")
ax.fill_between(tt, xf - 2 * np.sqrt(Pf), xf + 2 * np.sqrt(Pf), color=PARAM_COLORS[2], alpha=0.18, label=r"$\hat x_t \pm 2\sqrt{P_t}$")
ax.axhline(limit, color="r", ls="--", lw=1.3, label="recalibration limit")
ax.scatter(tt[alarm_raw], z[alarm_raw], marker="^", s=30, color="r", alpha=0.6, label="raw-reading alarm")
if alarm_kf.any():
    i0 = int(np.argmax(alarm_kf))
    ax.scatter([i0], [xf[i0]], marker="D", s=90, color=PARAM_COLORS[2], edgecolors="k", zorder=6, label="first estimate alarm")
ax.scatter([t], [z[t]], s=110, facecolors="none", edgecolors="k", lw=1.5, zorder=6)
ax.scatter([t], [xf[t]], s=110, color=PARAM_COLORS[3], edgecolors="k", zorder=7, label=f"probe t = {t}")
if step_on:
    ax.axvline(120, color=PARAM_COLORS[4], ls=":", lw=1.5, label="probe-card step")
ax.set(xlabel="touchdown t", ylabel="vref deviation (mV)", title=f"Q/R = {Q / R:.3g}: readings, truth and Kalman estimate")
ax.legend(ncol=5, fontsize=7, loc="upper left")
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: x = touchdown, y = vref deviation from nominal. The green band is the filter's "
           "own 95 % uncertainty; when Q and R are right the black truth stays inside it about 95 % of the time. A "
           "smooth green line that trails the black one = Q too small (lag); a green line as jagged as the dots = Q "
           "too large. Red triangles = single readings over the limit (many are noise); the green diamond = the first "
           "time the estimate itself crosses the limit.")
fa_raw = int(alarm_raw[:true_cross].sum()) if true_cross is not None else int(alarm_raw.sum())
fa_kf = int(alarm_kf[:true_cross].sum()) if true_cross is not None else int(alarm_kf.sum())
if true_cross is None:
    st.info(f"The true level never exceeds {limit:.2f} mV: every alarm is false. Raw readings alarm {fa_raw} times, "
            f"the estimate {fa_kf} times.")
else:
    after = np.flatnonzero(alarm_kf[true_cross:])
    delay = f"{int(after[0])} touchdowns" if after.size else "no alarm"
    msg = (f"True level crosses {limit:.2f} mV at touchdown {true_cross}. False alarms before that: raw readings "
           f"{fa_raw}, Kalman estimate {fa_kf}. Detection delay of the estimate: {delay}.")
    (st.warning if fa_kf > 0 else st.info)(msg + " Fewer false alarms cost some delay: the time version of "
                                                   "overkill vs escapes.")
# ---------------------------------------------------------------- covariance chart
st.markdown("*In test terms: how sure the filter is about the tester's true vref after each touchdown, and how much it "
            "trusts each new reading.*")
fig2, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].plot(tt, Pp, color=PARAM_COLORS[0], lw=1.8, label=r"$P_t^-$ (before the reading)")
axes[0].plot(tt, Pf, color=PARAM_COLORS[3], lw=1.8, label=r"$P_t$ (after the reading)")
axes[0].axhline(Pm_inf, color=PARAM_COLORS[0], ls=":", label=r"$P^-_\infty$ (Riccati)")
axes[0].axhline(Pm_inf * (1 - K_inf), color=PARAM_COLORS[3], ls=":", label=r"$P_\infty$")
axes[0].axvline(t, color="k", ls="--", lw=0.8)
axes[0].set_yscale("log")
axes[0].set(xlabel="touchdown t", ylabel="variance (mV$^2$)", title="Covariance shrinking to steady state")
axes[0].legend(fontsize=7)
axes[1].plot(tt, K, color=PARAM_COLORS[1], lw=1.8, label=r"$K_t$")
axes[1].axhline(K_inf, color=PARAM_COLORS[1], ls=":", label=rf"$K_\infty$ = EWMA $\lambda$ = {K_inf:.3f}")
axes[1].axvline(t, color="k", ls="--", lw=0.8)
axes[1].set_ylim(0, 1.02)
axes[1].set(xlabel="touchdown t", ylabel="gain", title="Kalman gain")
axes[1].legend(fontsize=7)
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read these charts: left, the variance before (blue) and after (pink) each reading on a log scale; "
           "the saw-tooth is predict (up by Q) and update (down by the factor 1-K). Both settle on the dotted "
           r"Riccati steady-state values within a few dozen touchdowns. Right, the gain starts near 1 (the first "
           r"readings are all we know) and settles at $K_\infty$, the optimal EWMA smoothing constant for this Q/R. "
           "A P reset at the step shows as a spike in both charts.")
st.info(rf"Steady state: $K_\infty$ = {K_inf:.3f}. An EWMA chart with $\lambda$ = {K_inf:.3f} gives the same estimate "
        rf"as this filter once it has converged; the common SPC choice $\lambda = 0.2$ corresponds to $Q/R \approx 0.05$.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m29 Kalman filter", [
        {"concept": r"Predict / update: Bayes for Gaussians, gain $K = P^-/(P^- + R)$",
         "formula": r"\hat x_t = \hat x_t^- + K_t (z_t - \hat x_t^-)",
         "ds_role": "Online state estimation / filtering",
         "ds_detail": "A recursive estimator that updates a belief with each new data point at O(1) cost, with an "
                      "uncertainty band; the basis of streaming analytics and sensor fusion.",
         "elec": "Track a drifting tester reference",
         "elec_detail": "Data: vref (or a calibration standard) read at every touchdown per tester. Decision: "
                        "recalibrate when the estimate crosses the limit. Pitfall: mixing testers or sites in one "
                        "filter."},
        {"concept": r"Steady-state gain $K_\infty$ from the Riccati equation",
         "formula": r"(P^-)^2 = Q(P^- + R),\quad \lambda_{EWMA} = K_\infty",
         "ds_role": "Smoothing / SPC (EWMA chart)",
         "ds_detail": "The EWMA is the steady-state Kalman filter of a random-walk level: the filter tells which "
                      "smoothing constant is optimal for a given signal-to-noise ratio.",
         "elec": "Choose the EWMA lambda for a parametric SPC chart",
         "elec_detail": "Data: a monitored parametric (e.g. median Vth per wafer). Decision: lambda from the "
                        "estimated Q/R instead of a habit value. Pitfall: lambda tuned on an excursion period."},
        {"concept": r"Constant-velocity state (level, rate)",
         "formula": r"F = \begin{pmatrix}1 & \Delta t\\ 0 & 1\end{pmatrix}",
         "ds_role": "Trend estimation and forecasting",
         "ds_detail": "Hidden components (a rate, a slope) are inferred from readings that never measure them "
                      "directly, with uncertainty; forecasts come from the same model.",
         "elec": "Contact-resistance drift rate and time to maintenance",
         "elec_detail": "Data: Kelvin contact resistance per touchdown per site. Decision: clean or replace the "
                        "probe card before the forecast crosses the limit. Pitfall: steps at cleaning events need a P "
                        "reset."},
        {"concept": r"Innovations likelihood and NIS",
         "formula": r"\log L = -\tfrac12\sum_t[\log 2\pi S_t + \nu_t^2/S_t]",
         "ds_role": "Parameter estimation (MLE) and model checking",
         "ds_detail": "Q and R are fitted by maximum likelihood; white innovations with NIS about 1 validate the "
                      "model (the Ljung-Box test of m28).",
         "elec": "Estimate gauge noise and drift from production logs",
         "elec_detail": "Data: a long log of one tester. Decision: R vs a gauge study, Q as the drift rate. Pitfall: "
                        "a short log makes Q collapse to 0."},
        {"concept": r"RTS smoother = GP posterior with a Brownian kernel",
         "formula": r"k(s,t) = q\min(s,t)",
         "ds_role": "Regression with Gaussian processes at O(n)",
         "ds_detail": "State-space form of a GP (m27): the same posterior in linear time, which makes GP smoothing "
                      "of long logs feasible.",
         "elec": "Post-mortem of a lot's drift",
         "elec_detail": "Data: all readings of a finished lot. Decision: which units were tested while the tester "
                        "was out of calibration (smoothed estimate above the limit). Pitfall: the smoother uses the "
                        "future, so never for real-time alarms."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the datalog take one monitored value per touchdown (a calibration check, a reference reading or the "
        "Kelvin resistance), one tester and one site at a time, sorted by time.\n"
        "2. Estimate R from a gauge repeatability study (sd squared), or fit both by MLE: "
        "`sm.tsa.UnobservedComponents(z, level='local level').fit()`.\n"
        "3. Run the filter, check NIS about 1 and the Ljung-Box test of the standardised innovations.\n"
        "4. Alarm on the estimate (or its lower bound) crossing the limit; reset P at logged maintenance events; use "
        "the smoothed estimate to find the units tested while out of calibration.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- The readings are independent with a stable mean: a plain Shewhart or EWMA chart is simpler.\n"
        "- Strongly non-linear dynamics or non-Gaussian noise (counts, bin flags): use an extended / unscented filter, "
        "a particle filter or an HMM (m30) for discrete states.\n"
        "- Frequent unknown jumps between regimes: a change-point method or a switching model fits better.\n"
        "- Too little data to estimate Q: fix R from a gauge study and treat Q as a tuning choice, stated explicitly.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Navigation (GPS / IMU)**: fusing a fast drifting gyro with slow noisy GPS fixes (the Apollo guidance "
        "computer used it).\n"
        "- **Econometrics**: unobserved trend and cycle components of GDP; time-varying regression coefficients.\n"
        "- **Battery management**: state-of-charge estimation from voltage and current.\n"
        "- **Process control**: soft sensors that estimate an unmeasured concentration from cheap measurements.")
st.subheader("Key takeaways")
st.markdown(
    r"- The filter keeps a Gaussian belief $\mathcal N(\hat x_t, P_t)$: predict widens it by $Q$, update sharpens it."
    "\n"
    r"- The gain $K = P^-/(P^- + R)$ is the share of the surprise believed; only $Q/R$ shapes the estimate (lag vs noise)."
    "\n"
    r"- In steady state the local-level filter is an EWMA with $\lambda = K_\infty$ (Riccati equation)."
    "\n"
    r"- Innovations give the likelihood (MLE of $Q$, $R$) and the model check (white, NIS about 1)."
    "\n"
    "- The RTS smoother uses all data (post-mortem); it equals GP regression with a Brownian kernel, at O(n).")
st.markdown("**Key formula**")
st.latex(r"P_t^- = FP_{t-1}F^\top + Q,\quad K_t = P_t^-H^\top(HP_t^-H^\top + R)^{-1},\quad "
         r"\hat x_t = F\hat x_{t-1} + K_t(z_t - HF\hat x_{t-1}),\quad P_t = (I - K_tH)P_t^-")
st.markdown(
    r"- $F$: state transition (1 for a level); $H$: what the reading sees of the state; $Q$, $R$: process and "
    "measurement noise covariances.\n"
    r"- $P_t^-$, $P_t$: variance before and after the reading; $K_t$: Kalman gain; $\hat x_t$: the estimate.")
module_nav("m29_kalman_filter")
