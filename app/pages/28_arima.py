"""m28 ARIMA: simulate ARIMA(2,d,1), live ACF/PACF, live AR recursion at a probe time, forecast fan, and the
autocorrelated-SPC demo (Shewhart individuals limits vs the AR-residual chart)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import arima_series, tester_drift_spc  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import assignment_panel, demo_block, module_nav  # noqa: E402
st.title("m28 ARIMA explorer: memory in time-ordered test data")
assignment_panel("m28_arima")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "Most models assume every row is independent. Readings logged **in time order** on a tester or handler are "
        "often not: a warm handler stays warm, a worn contactor stays worn, a calibration drifts. An **ARIMA(p, d, q)** "
        "model describes that memory with three parts:\n\n"
        r"- **AR (p)**: today's deviation keeps a share $\phi_i$ of the last $p$ deviations.""\n"
        r"- **I (d)**: difference the series $d$ times ($y_t - y_{t-1}$) to remove a wandering level or a trend.""\n"
        r"- **MA (q)**: today also carries a share $\theta_j$ of the last $q$ random shocks $e_t$.""\n\n"
        "The **ACF** (autocorrelation function) shows how strongly the series correlates with itself $k$ steps "
        "back; the **PACF** shows the same after removing the lags in between. Their shapes tell you $p$ and $q$. "
        "A forecast runs the model forward with future shocks set to 0, and its interval widens with the horizon.\n\n"
        "**Analogy:** an oven with a sluggish thermostat. A hot reading is followed by warm readings, then it "
        r"settles ($\phi<1$, AR). With no thermostat at all the temperature wanders anywhere ($\phi = 1$, a random "
        "walk, which needs $d = 1$).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Set $\phi_1 = 0.8$, everything else 0 -> the series makes slow excursions and the ACF decays like "
        r"$0.8^k$ while the PACF has a single spike at lag 1 -> because an AR(1) remembers through one lag only.""\n"
        r"2. Set $\phi_1 = 0$, $\theta_1 = 0.8$ -> now the ACF has one spike and the PACF tails off -> MA(1) memory "
        "lasts exactly one step.\n"
        "3. Set d = 1 -> the series wanders, the ACF decays almost linearly and the forecast fan opens without "
        "limit -> a unit root: the level has no home value.\n"
        "4. Move the **probe time** slider -> the live equation shows how that one reading is built from the previous "
        "two readings, the previous shock and a new shock.\n"
        "5. Part B: raise the tester memory to 0.8 -> the Shewhart individuals chart alarms on many in-control "
        "touchdowns, while the AR-residual chart stays quiet; add a step and see which chart catches it.")
use_style()
# ---------------------------------------------------------------- part A
st.header("A. Simulate an ARIMA(2, d, 1) series")
_chart1, _ctl1, _notes1 = demo_block("28_arima_1")
c1 = c2 = c3 = _ctl1
phi1 = c1.slider(r"$\phi_1$ (AR lag 1)", -0.95, 0.95, 0.6, step=0.05,
                 help="Share of the last deviation kept in the next reading. 0 = no memory, 0.9 = long slow "
                      "excursions. Typical tester-drift data: 0.5-0.9.")
phi2 = c1.slider(r"$\phi_2$ (AR lag 2)", -0.9, 0.9, 0.2, step=0.05,
                 help="Share of the deviation two steps back. Negative values give oscillation. The pair (phi1, "
                      "phi2) must be inside the stationarity triangle; the page clips phi2 if not.")
theta1 = c2.slider(r"$\theta_1$ (MA lag 1)", -0.9, 0.9, 0.0, step=0.05,
                   help="Share of the previous random shock carried into this reading (e.g. a disturbance whose "
                        "effect lasts one touchdown). Kept in (-1, 1) so the model is invertible.")
d = c2.slider("d (number of differences)", 0, 2, 0,
              help="0 = the series itself is stationary; 1 = its changes are stationary (random-walk-like level, "
                   "e.g. a calibration that drifts); 2 is rarely needed.")
n = c3.slider("number of touchdowns n", 100, 600, 300, step=50,
              help="Length of the simulated series. The ACF band is +-1.96/sqrt(n): more points = sharper "
                   "identification.")
seed = c3.number_input("Seed", value=0, step=1, help="Seed of the random shocks; change it to see sampling noise.")
h = c3.slider("forecast horizon h", 5, 60, 30, step=5,
              help="Steps ahead to forecast. Stationary models converge to the mean; integrated ones keep widening.")
phi2_max = 0.98 - abs(phi1)
clipped = phi2 > phi2_max
if clipped:
    phi2 = round(phi2_max, 3)
    st.warning(rf"$(\phi_1, \phi_2)$ was outside the stationarity triangle ($\phi_2 < 1 - |\phi_1|$): "
               rf"$\phi_2$ clipped to {phi2:.2f} so the AR part does not explode.")
@st.cache_data(show_spinner=False)
def simulate(phi1_, phi2_, theta1_, d_, n_, seed_):
    rng = np.random.default_rng(int(seed_))
    m = n_ + 200
    e = rng.normal(size=m)
    w = np.zeros(m)
    for t in range(m):
        w[t] = e[t] + (phi1_ * w[t - 1] + theta1_ * e[t - 1] if t >= 1 else 0.0) + (phi2_ * w[t - 2] if t >= 2 else 0.0)
    w, e = w[200:], e[200:]
    y = w.copy()
    for _ in range(int(d_)):
        y = np.cumsum(y)
    return w, e, y
def acf_np(x, k):
    x = np.asarray(x, float)
    c = x - x.mean()
    g = np.array([c[: len(x) - j] @ c[j:] / len(x) for j in range(k + 1)])
    return g / g[0]
def pacf_np(r, k):
    out, ph = [1.0], np.zeros(0)
    for j in range(1, k + 1):
        a = r[1] if j == 1 else (r[j] - ph @ r[j - 1:0:-1]) / (1 - ph @ r[1:j])
        ph = np.r_[ph - a * ph[::-1], a]
        out.append(a)
    return np.array(out)
def psi_full(ph1, ph2, th1, dd, H):
    a = np.array([1.0, -ph1, -ph2])
    for _ in range(int(dd)):
        a = np.convolve(a, [1.0, -1.0])
    ar = -a[1:]
    psi = np.zeros(H)
    psi[0] = 1.0
    for j in range(1, H):
        psi[j] = (th1 if j == 1 else 0.0) + sum(ar[i] * psi[j - 1 - i] for i in range(min(j, len(ar))))
    return psi
w, e, y = simulate(phi1, phi2, theta1, d, n, seed)
probe = _ctl1.slider("probe time t", 2, int(n) - 1, min(150, int(n) - 1),
                  help="One touchdown whose value is rebuilt live from the AR recursion below (it is marked on the "
                       "series chart).")
t = int(probe)
w_hat = phi1 * w[t - 1] + phi2 * w[t - 2] + theta1 * e[t - 1]
lbl = "w_t" if d > 0 else "y_t"
st.markdown(rf"**Live equation: the ARMA recursion at the probe time t = {t}**"
            + (r" (on the differenced series $w_t = \nabla^d y_t$)" if d > 0 else ""))
live_equation(
    symbolic=(rf"{lbl} = {sym('p1', r'\phi_1', 0)}\,w_{{t-1}} + {sym('p2', r'\phi_2', 1)}\,w_{{t-2}} + "
              rf"{sym('th', r'\theta_1', 2)}\,e_{{t-1}} + {sym('e', 'e_t', 3)}"),
    substituted=(rf"{lbl} = {val(phi1, '.2f', 0)}\,({w[t - 1]:.3f}) + {val(phi2, '.2f', 1)}\,({w[t - 2]:.3f}) + "
                 rf"{val(theta1, '.2f', 2)}\,({e[t - 1]:.3f}) + {val(e[t], '.3f', 3)}"),
    result=(rf"\hat w_{{t|t-1}} = {val(w_hat, '.3f', 4)}\ \ (\text{{one-step forecast}}),\qquad "
            rf"{lbl} = {w[t]:.3f}\ \ (\text{{forecast}} + \text{{new shock}})"),
    title="Each reading = a share of the last two deviations + a share of the last shock + a new shock",
)
param_legend([
    (r"\phi_1", "AR weight on the previous value", f"{phi1:.2f}", 0),
    (r"\phi_2", "AR weight on the value two steps back", f"{phi2:.2f}", 1),
    (r"\theta_1", "MA weight on the previous shock", f"{theta1:.2f}", 2),
    ("e_t", "the new random shock at the probe time (unpredictable part)", f"{e[t]:.3f}", 3),
    (r"\hat w_{t|t-1}", "one-step forecast made at t-1 (orange marker on the chart)", f"{w_hat:.3f}", 4),
])
roots = np.roots([-phi2, -phi1, 1.0]) if phi2 != 0 else (np.array([1 / phi1]) if phi1 != 0 else np.array([np.inf]))
min_root = float(np.min(np.abs(roots)))
if d > 0:
    st.warning(f"d = {d}: the level y is integrated (non-stationary). It has no fixed mean to return to, the ACF of "
               "y decays very slowly, and forecast uncertainty grows without bound.")
elif min_root < 1.1:
    st.warning(rf"The smallest AR root has modulus {min_root:.2f}, close to 1: the process is stationary but very "
               "persistent (near a unit root). An ADF test on a short series may fail to tell it from a random walk.")
elif abs(phi1) < 0.1 and abs(phi2) < 0.1 and abs(theta1) < 0.1:
    st.info("All coefficients near 0: this is close to white noise. Every reading is a fresh draw; ordinary "
            "Shewhart limits are appropriate.")
else:
    st.info(rf"Stationary ARMA (smallest AR root modulus {min_root:.2f} > 1): the series is pulled back to its mean; "
            "the memory shows in the ACF bars outside the grey band.")
st.markdown("*In test terms: each point is one touchdown's reading (e.g. a reference voltage, deviation from nominal); "
            "the orange marker is what the model predicted for the probe touchdown from the previous ones, and the "
            "shaded fan is where the next h touchdowns are expected to fall (95 %).*")
H = int(h)
psi = psi_full(phi1, phi2, theta1, d, H)
se = np.sqrt(np.cumsum(psi ** 2))
wf = [w[-2], w[-1]]
ef = [e[-1]]
for k in range(H):
    wf.append(phi1 * wf[-1] + phi2 * wf[-2] + (theta1 * ef[-1] if k == 0 else 0.0))
wf = np.array(wf[2:])
yf = wf.copy()
if d >= 1:
    if d == 1:
        yf = y[-1] + np.cumsum(wf)
    else:
        dy_last = y[-1] - y[-2]
        yf = y[-1] + np.cumsum(dy_last + np.cumsum(wf))
fig, ax = new_figure("", "touchdown t", "y" + (" (integrated level)" if d else ""), figsize=(12, 4))
ax.plot(np.arange(n), y, color="grey", lw=0.9, label="simulated series")
tt = np.arange(n, n + H)
ax.plot(tt, yf, color=PARAM_COLORS[4], lw=2, label="forecast (true parameters)")
ax.fill_between(tt, yf - 1.96 * se, yf + 1.96 * se, color=PARAM_COLORS[4], alpha=0.25, label="95 % interval")
if d == 0:
    ax.scatter([t], [w_hat], s=90, color=PARAM_COLORS[4], edgecolors="k", zorder=6, label="one-step forecast at probe")
ax.scatter([t], [y[t]], s=90, color=PARAM_COLORS[3], edgecolors="k", zorder=7, label=f"probe t = {t}")
ax.legend(fontsize=8, ncol=3, loc="upper left")
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: grey = the simulated readings in time order; purple = the probe touchdown and "
           "(for d = 0) orange = its one-step forecast, the gap between them is the shock $e_t$. The orange line and "
           r"band on the right are the h-step forecast and its 95 % interval $\pm 1.96\sigma\sqrt{\sum_{j<h}\psi_j^2}$. "
           "A stationary model: the fan flattens at a fixed width and the forecast returns to the mean. d >= 1: the "
           "fan keeps opening.")
nl = 25
_chart2, _ctl2, _notes2 = demo_block("28_arima_2")
show_diff = _ctl2.checkbox("show the ACF / PACF of the differenced series w (instead of y)", value=d > 0,
                        help="Identification is done on the stationary series: for d >= 1 look at the differenced data.")
series = w if show_diff else y
r = acf_np(series, nl)
pa = pacf_np(r, nl)
band = 1.96 / np.sqrt(n)
fig2, axes = plt.subplots(1, 2, figsize=(13, 3.6))
lags = np.arange(nl + 1)
axes[0].bar(lags, r, width=0.4, color=PARAM_COLORS[0], label="sample ACF")
if d == 0 or show_diff:
    psi_w = psi_full(phi1, phi2, theta1, 0, 400)
    rth = np.array([psi_w[: 400 - k] @ psi_w[k:] for k in range(nl + 1)]) / (psi_w @ psi_w)
    axes[0].plot(lags, rth, "o--", color=PARAM_COLORS[1], ms=3, label="theoretical ACF")
axes[1].bar(lags, pa, width=0.4, color=PARAM_COLORS[2], label="sample PACF")
for a_, nm in [(axes[0], r"ACF $\hat\rho_k$"), (axes[1], r"PACF $\hat\alpha_k$")]:
    a_.axhspan(-band, band, color="grey", alpha=0.25, label=r"$\pm1.96/\sqrt{n}$")
    a_.set(xlabel="lag k", ylabel=nm, ylim=(-1.05, 1.05))
    a_.legend(fontsize=8)
plt.tight_layout()
_chart2.pyplot(fig2)
plt.close(fig2)
_notes2.caption("How to read these charts: bar k = correlation between the series and itself k steps back (left) and the "
           "same after removing lags 1..k-1 (right). Bars inside the grey band are compatible with zero. AR(p): PACF "
           "cuts off after lag p, ACF tails off. MA(q): ACF cuts off after lag q. A very slow, almost straight ACF "
           "decay = not stationary: difference it (tick the box).")
n_out = int(np.sum(np.abs(pa[3:]) > band))
st.info(f"PACF bars outside the band beyond lag 2: {n_out} of {nl - 2} (about {0.05 * (nl - 2):.1f} expected by "
        "chance). " + ("Consistent with an AR order of at most 2." if n_out <= 2 else
                       "More than chance: an MA term or differencing is needed (the PACF tails off)."))
# ---------------------------------------------------------------- part B
st.header("B. Autocorrelated SPC: why Shewhart individuals limits fail")
_chart3, _ctl3, _notes3 = demo_block("28_arima_3")
b1 = b2 = b3 = _ctl3
phi_spc = b1.slider(r"tester memory $\phi$", 0.0, 0.95, 0.8, step=0.05,
                    help="AR(1) coefficient of the reference-voltage readings (thermal / contact memory). 0 = "
                         "independent readings, where I-MR limits are valid.")
step_mv = b2.slider("step in Phase II (mV)", 0.0, 3.0, 1.5, step=0.25,
                    help="A sudden shift of the reference (e.g. a relay or probe-card change) at touchdown 300. "
                         "0 = no special cause.")
seed_b = b3.number_input("Seed (tester)", value=4, step=1, help="Seed of the simulated tester readings.")
@st.cache_data(show_spinner=False)
def spc(phi_, step_, seed_):
    x = tester_drift_spc(400, phi=float(phi_), sigma=0.5, seed=int(seed_))["vref_mv"].to_numpy().copy()
    x[300:] += step_
    ph1 = x[:200]
    cl = ph1.mean()
    sig_mr = np.mean(np.abs(np.diff(ph1))) / 1.128
    c = ph1 - cl
    phat = float(c[:-1] @ c[1:] / (c @ c))
    res = x[1:] - cl - phat * (x[:-1] - cl)
    sig_r = np.mean(np.abs(np.diff(res[:199]))) / 1.128
    return x, cl, sig_mr, phat, res, sig_r
x, cl, sig_mr, phat, res, sig_r = spc(phi_spc, step_mv, seed_b)
fa_raw = float(np.mean(np.abs(x[:300] - cl) > 3 * sig_mr))
fa_res = float(np.mean(np.abs(res[:299]) > 3 * sig_r))
det_raw = np.flatnonzero(np.abs(x[300:] - cl) > 3 * sig_mr)
det_res = np.flatnonzero(np.abs(res[299:]) > 3 * sig_r)
m1, m2, m3, m4 = st.columns(4)
m1.metric("I-MR false-alarm rate (t < 300)", f"{fa_raw:.1%}", help="nominal 0.27 %")
m2.metric("residual-chart false-alarm rate", f"{fa_res:.1%}")
m3.metric("sigma_MR / true sd", f"{sig_mr / np.std(x[:200], ddof=1):.2f}")
m4.metric("first residual alarm after the step", f"+{det_res[0]}" if det_res.size and step_mv > 0 else "none")
st.markdown("**Live equation: why the moving range underestimates the spread of AR(1) data**")
ratio_th = np.sqrt(1 - phi_spc)
live_equation(
    symbolic=(rf"\hat\sigma_{{MR}} = \frac{{\overline{{MR}}}}{{1.128}} \approx \sigma_y\sqrt{{1-{sym('phi', r'\phi', 0)}}},"
              rf"\qquad {sym('e', r'\hat e_t', 2)} = y_t - \bar y - {sym('phi', r'\hat\phi', 0)}\,(y_{{t-1}} - \bar y)"),
    substituted=(rf"\sqrt{{1 - {val(phi_spc, '.2f', 0)}}} = {ratio_th:.2f},\qquad \hat\phi = {val(phat, '.3f', 0)}"),
    result=(rf"\text{{I-MR limits sit at }} \pm{3 * ratio_th:.2f}\,\sigma_y \Rightarrow "
            rf"\text{{about }} {100 * 2 * (1 - stats.norm.cdf(3 * ratio_th)):.1f}\%\ \text{{false alarms}}"),
    title="Phase I = touchdowns 0-199; residual chart = one-step AR(1) prediction errors",
)
param_legend([
    (r"\phi", "true tester memory (slider) and its Phase I estimate", f"{phi_spc:.2f}\\ /\\ {phat:.3f}", 0),
    (r"\hat\sigma_{MR}", "Shewhart sigma from the average moving range (red limits, top chart)", f"{sig_mr:.3f}", 1),
    (r"\hat e_t", "AR(1) residual = special-cause signal (green, bottom chart)", f"sd\\ {np.std(res[:199]):.3f}", 2),
])
if fa_raw > 0.02:
    st.warning(f"The I-MR chart alarms on {fa_raw:.1%} of in-control touchdowns (nominal 0.27 %): the limits are "
               "too narrow because consecutive readings are correlated. Do not chase these alarms.")
else:
    st.info("With little memory the I-MR limits behave close to nominal.")
st.markdown("*In test terms: top = the reference-voltage reading at every touchdown with the textbook I-MR limits; "
            "bottom = what is left after the tester's memory is predicted away. A real special cause (the step at "
            "touchdown 300) shows up as a spike in the bottom chart.*")
fig3, axs = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
td = np.arange(400)
axs[0].plot(td, x, lw=0.8, color=PARAM_COLORS[7])
for v_ in (cl + 3 * sig_mr, cl - 3 * sig_mr):
    axs[0].axhline(v_, color=PARAM_COLORS[1], ls="--")
axs[0].axvline(299.5, color="k", lw=1)
axs[0].set(ylabel="vref (mV)", title="Individuals chart, limits from the moving range")
axs[1].plot(td[1:], res, lw=0.8, color=PARAM_COLORS[2])
for v_ in (3 * sig_r, -3 * sig_r):
    axs[1].axhline(v_, color=PARAM_COLORS[1], ls="--")
axs[1].axvline(299.5, color="k", lw=1)
axs[1].set(xlabel="touchdown", ylabel="AR(1) residual (mV)", title="Special-cause chart on the AR(1) residuals")
plt.tight_layout()
_chart3.pyplot(fig3)
plt.close(fig3)
_notes3.caption("How to read this chart: x = touchdown order; the black line marks the step at 300. Top: raw readings with "
           "+-3 sigma_MR limits (vermillion): with memory, slow excursions cross them all the time. Bottom: one-step "
           "prediction errors, which are nearly independent, with their own limits; points outside = special causes. "
           "A step appears as one spike of size about the step, then the AR model 'absorbs' it.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m28 ARIMA", [
        {"concept": r"Autocorrelation $\rho(k)$ and the PACF",
         "formula": r"\hat\rho(k) = \hat\gamma(k)/\hat\gamma(0)",
         "ds_role": "Checking the independence assumption",
         "ds_detail": "Every i.i.d. method (t-tests, CIs, cross-validation) assumes independent rows; the ACF and "
                      "Ljung-Box test check that, and the effective sample size corrects it.",
         "elec": "Autocorrelated SPC data",
         "elec_detail": "Data: one reading per touchdown per tester. Decision: are I-MR limits valid? Pitfall: "
                        "positive memory makes the chart alarm far above 0.27 %."},
        {"concept": r"AR($p$) by Yule-Walker / ARIMA by maximum likelihood",
         "formula": r"R_p\,\phi = \rho_{1..p}",
         "ds_role": "Time-series forecasting",
         "ds_detail": "A forecast with an honest interval that widens with the horizon; the baseline for any "
                      "fancier sequence model (RNN/LSTM, m34).",
         "elec": "Tester / handler drift forecast",
         "elec_detail": "Data: reference or contact-resistance readings over touchdowns. Decision: when to "
                        "recalibrate or clean, using the upper forecast band against the spec. Pitfall: one model for "
                        "all testers."},
        {"concept": r"Differencing and the ADF unit-root test",
         "formula": r"\nabla y_t = \alpha + \beta y_{t-1} + \sum\delta_i\nabla y_{t-i} + \varepsilon_t",
         "ds_role": "Stationarity / data preparation",
         "ds_detail": "Wandering levels create spurious correlations between series; differencing or detrending "
                      "is the time-series equivalent of centring.",
         "elec": "Calibration drift",
         "elec_detail": "Data: daily calibration offsets. Decision: is the offset drifting (d = 1) or mean-reverting? "
                        "Pitfall: a single recalibration step looks like a unit root; model it as a step."},
        {"concept": r"Model residuals + Ljung-Box",
         "formula": r"Q_{LB} = n(n+2)\sum_{k\le h}\hat\rho_k^2/(n-k)",
         "ds_role": "Anomaly detection on sequences",
         "ds_detail": "Predict the normal behaviour, then flag large one-step errors: the same idea as residual-based "
                      "detectors and the EWMA = ARIMA(0,1,1) link.",
         "elec": "Special-cause chart on tester data",
         "elec_detail": "Data: Phase I in-control touchdowns. Decision: alarm on AR residuals beyond 3 sigma. "
                        "Pitfall: slow drifts hide in the residuals; watch the level too."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet take one parametric test of one tester/site (e.g. the reference check or a "
        "continuity value) sorted by test time; one row per touchdown.\n"
        "2. Plot it in order; compute `acf` / `pacf` and run `adfuller`. Difference if the ACF decays very slowly.\n"
        "3. Fit `ARIMA(x, order=(p, d, q))` for p, q <= 2; keep the lowest AIC whose residuals pass Ljung-Box.\n"
        "4. For SPC chart the residuals; for maintenance forecast with `get_forecast(h)` and compare the upper band "
        "with the limit.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Irregularly spaced or interleaved data from several testers: regularise and split first.\n"
        "- The behaviour is driven by known causes (temperature, lot, recipe): use regression with ARMA errors "
        "(`exog`) or a state-space model (m29).\n"
        "- Regime switching (good / intermittent / failing states): an HMM (m30) fits better.\n"
        "- Long, non-linear patterns with many inputs: consider gradient boosting on lag features or sequence "
        "models (m34), with ARIMA as the baseline.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Economics**: GDP, inflation and sales forecasting (Box-Jenkins).\n"
        "- **Chemical process control**: residual-based SPC for autocorrelated sensor readings.\n"
        "- **Energy**: load forecasting with seasonal ARIMA (daily, weekly periods).\n"
        "- **Hydrology**: river-flow models, where differencing removes trends.")
st.subheader("Key takeaways")
st.markdown(
    "- Stationary = constant mean, variance and autocorrelation; check with the run plot, the ACF and ADF; "
    "difference (d) when the level wanders.\n"
    r"- AR(p): PACF cuts off at p (Yule-Walker $R_p\phi = \rho$); MA(q): ACF cuts off at q; ARMA: choose by AIC, "
    "confirm with Ljung-Box.\n"
    r"- Forecast variance $\sigma^2\sum_{j<h}\psi_j^2$: bounded for stationary models, growing for $d \ge 1$.""\n"
    r"- Autocorrelated SPC data breaks I-MR limits ($\hat\sigma_{MR}\approx\sigma\sqrt{1-\phi}$): chart the "
    "residuals or use EWMA (= ARIMA(0,1,1)).")
st.markdown("**Key formula**")
st.latex(r"\phi(B)(1-B)^d y_t = c + \theta(B)e_t,\qquad \hat y_{n+h} \pm 1.96\,\sigma\sqrt{\textstyle\sum_{j=0}^{h-1}\psi_j^2}")
st.markdown(
    r"- $\phi(B) = 1 - \phi_1B - \dots - \phi_pB^p$: AR polynomial, $B$ = backshift ($By_t = y_{t-1}$); "
    r"$\theta(B)$: MA polynomial; $d$: number of differences.""\n"
    r"- $e_t$: white-noise shocks with variance $\sigma^2$; $\psi_j$: weights of the infinite-MA form (impulse response).")
module_nav("m28_arima")
