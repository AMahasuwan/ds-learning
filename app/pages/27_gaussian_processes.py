"""m27 Gaussian processes: drift-vs-temperature GP with kernel / length-scale / noise sliders and added points, a live predictive mean/variance equation at a probe temperature, Bayesian optimisation of a trim setting, and wafer-map kriging."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy import linalg, optimize, stats
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import drift_truth, drift_vs_temp, trim_error_truth, trim_measure, wafer_map_param  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import assignment_panel, demo_block, module_nav  # noqa: E402
st.title("m27 Gaussian processes explorer")
assignment_panel("m27_gaussian_processes")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **Gaussian process (GP)** is a probability distribution over whole **curves**. Its **kernel** "
        r"$k(x, x')$ says how strongly the curve's values at two inputs move together: close temperatures are "
        "almost equal, distant ones are unrelated. The kernel's **length-scale** $\\ell$ is the distance over "
        r"which the curve changes, the **signal sd** $\sigma_f$ its typical size and the **noise sd** $\sigma_n$ "
        "the repeatability of one measurement.\n\n"
        "Given measurements, the GP posterior (the Gaussian conditional of m03) gives a **mean curve** "
        r"$\bar f(x_*) = k_*^\top (K + \sigma_n^2 I)^{-1} y$ and a **variance** "
        r"$k(x_*, x_*) - k_*^\top (K + \sigma_n^2 I)^{-1} k_*$ that is small near the data and grows between and "
        "beyond them.\n\n"
        "**Analogy:** a flexible ruler bent through the measured points, which also tells you how much it could "
        "plausibly bend differently in the gaps.\n\n"
        "**The data here.** A: an offset drift (mV) measured at a few chamber temperatures (`drift_vs_temp`), with "
        "the true curve shown dashed. B: a trim setting whose output error you minimise with few bench "
        "measurements. C: a wafer parameter signature interpolated from a few probed dies (kriging).")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Part A, set the length-scale to 5 C -> the mean jumps between points and the band balloons in the "
        "gaps -> the prior believes the drift changes within 5 C, so nothing is known between measurements.\n"
        "2. Set it to 200 C -> the curve becomes almost a straight line and misses the bow -> too smooth a prior.\n"
        "3. Tick **fit hyperparameters** -> the values that maximise the log marginal likelihood are used: a "
        "data-driven compromise.\n"
        "4. Type a temperature in **add a measurement** and press the button (Streamlit cannot take clicks on the "
        "chart) -> the band pinches at that temperature -> the GP variance depends only on *where* you "
        "measured.\n"
        "5. Move the **probe temperature** -> the live equation shows the mean as a weighted sum of the data and "
        "the variance reduction; the bar chart shows the weights.\n"
        "6. Part B, advance the **BO step** -> each step measures where the expected improvement (green) peaks; "
        "the red point converges on the minimum.")
use_style()
def k_rbf(r, ell, sf):
    return sf ** 2 * np.exp(-0.5 * (r / ell) ** 2)
def k_m15(r, ell, sf):
    a = np.sqrt(3) * r / ell
    return sf ** 2 * (1 + a) * np.exp(-a)
def k_m25(r, ell, sf):
    a = np.sqrt(5) * r / ell
    return sf ** 2 * (1 + a + a ** 2 / 3) * np.exp(-a)
def k_per(r, ell, sf, period=60.0):
    return sf ** 2 * np.exp(-2 * np.sin(np.pi * r / period) ** 2 / (ell / 30.0) ** 2)
KERNELS = {
    "RBF (very smooth)": (k_rbf, r"\sigma_f^2\exp\!\big(-\tfrac{(x-x')^2}{2\ell^2}\big)"),
    "Matern 3/2 (rough)": (k_m15, r"\sigma_f^2(1+\tfrac{\sqrt3 r}{\ell})e^{-\sqrt3 r/\ell}"),
    "Matern 5/2 (default for physics)": (k_m25, r"\sigma_f^2(1+\tfrac{\sqrt5 r}{\ell}+\tfrac{5r^2}{3\ell^2})e^{-\sqrt5 r/\ell}"),
    "Periodic (P = 60 C)": (k_per, r"\sigma_f^2\exp\!\big(-\tfrac{2\sin^2(\pi r/P)}{(\ell/30)^2}\big)"),
    "RBF + periodic (sum)": (lambda r, ell, sf: k_rbf(r, ell, sf) + 0.3 * k_per(r, ell, sf),
                             r"k_{RBF} + 0.3\,k_{per}"),
}
def gram(kf, A, B, ell, sf):
    return kf(np.abs(np.asarray(A)[:, None] - np.asarray(B)[None, :]), ell, sf)
def gp_fit_predict(kf, x, y, xs, ell, sf, sn):
    ym = y.mean()
    Ky = gram(kf, x, x, ell, sf) + (sn ** 2 + 1e-9) * np.eye(len(x))
    L = np.linalg.cholesky(Ky)
    alpha = linalg.solve_triangular(L.T, linalg.solve_triangular(L, y - ym, lower=True), lower=False)
    Ks = gram(kf, x, xs, ell, sf)
    v = linalg.solve_triangular(L, Ks, lower=True)
    mean = Ks.T @ alpha + ym
    var = np.clip(kf(np.zeros(len(xs)), ell, sf) - (v ** 2).sum(0), 0, None)
    lml = -0.5 * (y - ym) @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(x) * np.log(2 * np.pi)
    return mean, var, float(lml), alpha, Ks, v
# ---------------------------------------------------------------- part A
st.header("A. GP regression: offset drift vs temperature")
_chart1, _ctl1, _notes1 = demo_block("27_gaussian_processes_1")
c1 = c2 = c3 = _ctl1
kname = c1.selectbox("kernel", list(KERNELS), index=2,
                     help="The prior's idea of smoothness. Matern 5/2 is a good default for physical drifts; RBF "
                          "assumes infinite smoothness; periodic only for cyclic effects (e.g. daily).")
ell = c1.slider(r"length-scale $\ell$ (C)", 5.0, 200.0, 40.0, step=1.0,
                help="Temperature distance over which the drift changes appreciably. Small = wiggly, large = "
                     "nearly straight. Recommended: fit it (checkbox) and check it is physically sensible.")
sf = c2.slider(r"signal sd $\sigma_f$ (mV)", 0.1, 3.0, 1.0, step=0.05,
               help="Typical size of the drift around its mean; also the band width far from all data.")
sn = c2.slider(r"noise sd $\sigma_n$ (mV)", 0.01, 0.5, 0.08, step=0.01,
               help="Repeatability of one chamber measurement (from a gauge study). Too small = the curve chases "
                    "the noise; never use 0.")
n0 = c3.slider("initial measurements", 3, 30, 8, help="Chamber temperatures measured at random in -40..125 C.")
seed = c3.number_input("Seed", value=1, step=1, help="Seed of the measurement temperatures and noise.")
fit_hp = c1.checkbox("fit hyperparameters (max log marginal likelihood)", value=False,
                     help="Replace the three sliders by the values that maximise the log marginal likelihood.")
if "gp_added" not in st.session_state:
    st.session_state["gp_added"] = []
a1 = a2 = a3 = _ctl1
new_t = a1.number_input("add a measurement at temperature (C)", min_value=-40.0, max_value=125.0, value=60.0,
                        step=5.0, help="A new chamber point; its value is simulated from the true drift plus noise.")
def _add():
    st.session_state["gp_added"] = st.session_state["gp_added"] + [float(new_t)]
def _clear():
    st.session_state["gp_added"] = []
a2.button("add measurement", on_click=_add, help="Append the temperature on the left to the data.")
a3.button("clear added", on_click=_clear, help="Remove all added measurements.")
d0 = drift_vs_temp(n=int(n0), noise_sd=0.08, seed=int(seed))
added = np.array(st.session_state["gp_added"], dtype=float)
rng_add = np.random.default_rng(1000 + int(seed))
y_add = drift_truth(added) + rng_add.normal(0, 0.08, len(added)) if len(added) else np.empty(0)
xt = np.r_[d0["temp"].to_numpy(), added]
yt = np.r_[d0["value"].to_numpy(), y_add]
kf, kform = KERNELS[kname]
@st.cache_data(show_spinner=False)
def fit_hyper(kn, x, y):
    kfun = KERNELS[kn][0]
    def nl(th):
        try:
            return -gp_fit_predict(kfun, x, y, x[:1], *np.exp(th))[2]
        except np.linalg.LinAlgError:
            return 1e10
    best = None
    for s0 in [(np.log(30), 0.0, np.log(0.1)), (np.log(80), 0.0, np.log(0.05)), (np.log(10), 0.0, np.log(0.2))]:
        r = optimize.minimize(nl, s0, method="L-BFGS-B",
                              bounds=[(np.log(5), np.log(400)), (np.log(0.05), np.log(10)), (np.log(0.005), np.log(1))])
        if best is None or r.fun < best.fun:
            best = r
    return tuple(float(v) for v in np.exp(best.x))
if fit_hp:
    ell, sf, sn = fit_hyper(kname, xt, yt)
    st.info(rf"Fitted by max LML: $\ell$ = {ell:.1f} C, $\sigma_f$ = {sf:.3f} mV, $\sigma_n$ = {sn:.3f} mV "
            "(true noise 0.08 mV). The sliders are ignored while the box is ticked.")
Tg = np.linspace(-60, 145, 300)
mean, var, lml, alpha, Ks, v = gp_fit_predict(kf, xt, yt, Tg, ell, sf, sn)
sd = np.sqrt(var)
probe = _ctl1.slider("probe temperature x* (C)", -60.0, 145.0, 0.0, step=1.0,
                  help="Temperature where the predictive mean and variance are computed term by term below.")
mp, vp, _, al_p, Ks_p, v_p = gp_fit_predict(kf, xt, yt, np.array([probe]), ell, sf, sn)
kstar = Ks_p[:, 0]
order = np.argsort(-np.abs(kstar * al_p))
top = order[:3]
terms = " + ".join(rf"{val(al_p[i], '.2f', 0)}\cdot{val(kstar[i], '.3f', 1)}" for i in top)
if len(xt) > 3:
    terms += r" + \dots"
kss = float(kf(np.zeros(1), ell, sf)[0])
red = float((v_p[:, 0] ** 2).sum())
st.markdown(f"**Live equation: predictive mean and variance at x* = {probe:.0f} C**")
live_equation(
    symbolic=(rf"\bar f(x_*) = \bar y + \sum_i {sym('a', r'\alpha_i', 0)}\,{sym('k', r'k(x_*, x_i)', 1)},\quad "
              rf"{sym('a', r'\alpha', 0)} = (K + {sym('sn', r'\sigma_n', 4)}^2 I)^{{-1}}(y-\bar y),\quad "
              rf"\operatorname{{Var}} f(x_*) = {sym('kss', r'k(x_*,x_*)', 2)} - {sym('r', r'k_*^\top(K+\sigma_n^2I)^{-1}k_*', 3)},"
              rf"\quad k(r) = {kform}"),
    substituted=(rf"\bar f = {val(yt.mean(), '.3f')} + {terms},\qquad \operatorname{{Var}} f = {val(kss, '.4f', 2)} - "
                 rf"{val(red, '.4f', 3)}"),
    result=(rf"\bar f({probe:.0f}\,^\circ C) = {mp[0]:.3f}\ \text{{mV}},\quad \text{{sd}}(f) = {np.sqrt(vp[0]):.3f},\quad "
            rf"95\%\ \text{{band}} = [{mp[0] - 1.96 * np.sqrt(vp[0]):.3f},\ {mp[0] + 1.96 * np.sqrt(vp[0]):.3f}],\quad "
            rf"\text{{truth}} = {float(drift_truth(probe)):.3f},\quad \log p(y) = {lml:.2f}"),
    title="The three largest terms of the weighted sum are shown; weights alpha (blue) x kernel values (vermillion)",
)
param_legend([
    (r"\alpha_i", "weight of measurement i (bar chart, blue)", ", ".join(f"{al_p[i]:.2f}" for i in top), 0),
    (r"k(x_*,x_i)", "kernel between probe and measurement i (bar chart, vermillion)", ", ".join(f"{kstar[i]:.3f}" for i in top), 1),
    (r"k(x_*,x_*)", "prior variance at the probe", f"{kss:.4f}", 2),
    (r"k_*^\top K_y^{-1}k_*", "variance removed by the data", f"{red:.4f}", 3),
    (r"\ell,\ \sigma_f,\ \sigma_n", "length-scale (C), signal sd, noise sd (mV)", f"{ell:.1f},\\ {sf:.3f},\\ {sn:.3f}", 4),
])
in_range = xt.min() <= probe <= xt.max()
if not in_range:
    st.warning(f"The probe {probe:.0f} C is outside the measured range ({xt.min():.0f} to {xt.max():.0f} C): the GP "
               "is extrapolating, the mean drifts back to the data average and the band grows toward "
               rf"$\pm 1.96\,\sigma_f$. Do not trust it there; measure instead.")
elif ell < 12:
    st.warning("Length-scale below about 12 C: the prior allows the drift to change between neighbouring "
               "chamber points, so the band balloons in every gap.")
else:
    st.info(f"Inside the data range. Variance at the probe: prior {kss:.3f} -> posterior {vp[0]:.4f} "
            f"({1 - vp[0] / kss:.0%} removed by the data).")
rmse = float(np.sqrt(np.mean((mean - drift_truth(Tg)) ** 2)[()]))
st.markdown("*In test terms: dots are chamber measurements of one part's offset drift; the blue curve is the best "
            "estimate at every temperature, the band is where the true drift lies with 95 % probability, and the "
            "dashed curve is the (normally unknown) truth. The widest part of the band is where the next chamber "
            "point is worth most.*")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]
ax.fill_between(Tg, mean - 1.96 * sd, mean + 1.96 * sd, color=PARAM_COLORS[0], alpha=0.2, label=r"95 % band of $f$")
ax.plot(Tg, mean, color=PARAM_COLORS[0], lw=2.2, label="posterior mean")
ax.plot(Tg, drift_truth(Tg), "k--", lw=1, label="truth")
ax.scatter(d0["temp"], d0["value"], color="k", zorder=5, label="measurements")
if len(added):
    ax.scatter(added, y_add, color=PARAM_COLORS[4], s=70, edgecolors="k", zorder=6, label="added")
ax.axvline(probe, color=PARAM_COLORS[3], lw=1.5)
ax.errorbar([probe], mp, yerr=1.96 * np.sqrt(vp), fmt="o", color=PARAM_COLORS[3], capsize=5, zorder=7, label="probe")
ax.axvspan(-60, -40, color="grey", alpha=0.1)
ax.axvspan(125, 145, color="grey", alpha=0.1)
ax.set(xlabel="temperature (C)", ylabel="offset drift (mV)", title=f"{kname}: RMSE vs truth {rmse:.3f} mV")
ax.legend(fontsize=7, loc="lower left")
srt = np.argsort(xt)
axes[1].bar(np.arange(len(xt)) - 0.2, al_p[srt], width=0.4, color=PARAM_COLORS[0], label=r"$\alpha_i$")
axes[1].bar(np.arange(len(xt)) + 0.2, kstar[srt], width=0.4, color=PARAM_COLORS[1], label=r"$k(x_*, x_i)$")
axes[1].set_xticks(np.arange(len(xt)), [f"{t:.0f}" for t in xt[srt]], rotation=90, fontsize=7)
axes[1].set(xlabel="measurement temperature (C)", title="weights at the probe")
axes[1].legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: the band is narrow at measurements (only noise is left) and widens "
           "in gaps and beyond the measured range (grey zones: extrapolation). A good fit: dashed truth inside the "
           "band, band not much wider than needed. **Right**: the probe's mean is the sum of blue x vermillion over "
           "all measurements; only measurements within about one length-scale of the probe have a sizeable kernel "
           "value, so distant points barely matter.")
# ---------------------------------------------------------------- part B
st.header("B. Bayesian optimisation: tune a trim with few measurements")
_chart2, _ctl2, _notes2 = demo_block("27_gaussian_processes_2")
b1 = b2 = b3 = _ctl2
bo_steps = b1.slider("BO step (measurements after the 3 starting ones)", 0, 12, 3,
                     help="Each step: fit the GP, measure where the expected improvement is largest.")
xi = b2.slider(r"exploration margin $\xi$", 0.0, 0.3, 0.01, step=0.01,
               help="Extra improvement demanded. 0 = greedy (exploit), larger = explore uncertain codes. "
                    "Recommended 0.01 x the range of the objective.")
ell_b = b3.slider(r"length-scale $\ell$ (trim code units)", 0.02, 0.5, 0.1, step=0.01,
                  help="How quickly the error changes with the trim code. Too large misses narrow minima.")
grid = np.linspace(0, 1, 301)
def ei(mu, s, best, xi_):
    s = np.maximum(s, 1e-9)
    z = (best - xi_ - mu) / s
    return (best - xi_ - mu) * stats.norm.cdf(z) + s * stats.norm.pdf(z)
@st.cache_data(show_spinner=False)
def run_bo(steps, xi_, l_):
    xb = np.array([0.1, 0.5, 0.9])
    yb = trim_measure(xb, seed=0)
    hist = []
    for it in range(steps + 1):
        ysd = yb.std() if yb.std() > 0 else 1.0
        m_, v_, _, _, _, _ = gp_fit_predict(k_m25, xb, (yb - yb.mean()) / ysd, grid, l_, 1.0, 0.05)
        mu = m_ * ysd + yb.mean()
        s = np.sqrt(v_) * ysd
        e = ei(mu, s, yb.min(), xi_)
        hist.append((xb.copy(), yb.copy(), mu, s, e))
        if it < steps:
            xn = grid[np.argmax(e)]
            xb = np.r_[xb, xn]
            yb = np.r_[yb, trim_measure(np.array([xn]), seed=10 + it)]
    return hist
xb, yb, mu_b, s_b, ei_b = run_bo(int(bo_steps), float(xi), float(ell_b))[-1]
j = int(np.argmax(ei_b))
gplus = float(yb.min())
z = (gplus - xi - mu_b[j]) / max(s_b[j], 1e-9)
st.markdown(f"**Live equation: expected improvement at the next proposed code x = {grid[j]:.3f}**")
live_equation(
    symbolic=(rf"\text{{EI}}(x) = ({sym('g', 'g^+', 2)} - {sym('xi', r'\xi', 6)} - {sym('mu', r'\mu', 0)})\,\Phi(z) + "
              rf"{sym('s', 's', 1)}\,\phi(z),\qquad z = \frac{{g^+ - \xi - \mu}}{{s}}"),
    substituted=(rf"\text{{EI}} = ({val(gplus, '.3f', 2)} - {val(xi, '.2f', 6)} - {val(mu_b[j], '.3f', 0)})\,"
                 rf"\Phi({val(z, '.2f')}) + {val(s_b[j], '.3f', 1)}\,\phi({val(z, '.2f')})"),
    result=rf"\text{{EI}} = {ei_b[j]:.4f}\ \text{{LSB}},\qquad \text{{best so far }} g^+ = {gplus:.3f}\ \text{{at code }} {xb[np.argmin(yb)]:.3f}",
    title="Exploitation term (low mean) + exploration term (high uncertainty)",
)
param_legend([
    ("g^+", "best measured error so far (green dashed line)", f"{gplus:.3f}", 2),
    (r"\mu", "GP mean at the proposed code (blue curve)", f"{mu_b[j]:.3f}", 0),
    ("s", "GP sd at the proposed code (band)", f"{s_b[j]:.3f}", 1),
    (r"\xi", "exploration margin", f"{xi:.2f}", 6),
])
true_best = grid[np.argmin(trim_error_truth(grid))]
if abs(xb[np.argmin(yb)] - true_best) < 0.04:
    st.success(f"After {len(xb)} measurements the best code {xb[np.argmin(yb)]:.3f} is at the true optimum "
               f"({true_best:.3f}).")
else:
    st.info(f"After {len(xb)} measurements the best code is {xb[np.argmin(yb)]:.3f}; the true optimum is "
            f"{true_best:.3f}. Advance the BO step, or raise xi to explore more.")
st.markdown("*In test terms: each red point is one bench measurement of the output error at a trim code; the GP "
            "guesses the error curve between them, and the green curve says where one more measurement is most "
            "likely to beat the best trim so far.*")
fig2, ax2 = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
ax2[0].plot(grid, trim_error_truth(grid), "k--", lw=1, label="truth")
ax2[0].plot(grid, mu_b, color=PARAM_COLORS[0], label="GP mean")
ax2[0].fill_between(grid, mu_b - 1.96 * s_b, mu_b + 1.96 * s_b, color=PARAM_COLORS[0], alpha=0.2)
ax2[0].scatter(xb, yb, color="r", zorder=5, label="measurements")
ax2[0].axhline(gplus, color=PARAM_COLORS[2], ls="--", lw=1)
ax2[0].axvline(grid[j], color=PARAM_COLORS[3])
ax2[0].set(ylabel="|error| (LSB)")
ax2[0].legend(fontsize=8)
ax2[1].plot(grid, ei_b, color=PARAM_COLORS[2])
ax2[1].axvline(grid[j], color=PARAM_COLORS[3], label="next measurement")
ax2[1].set(xlabel="trim code (scaled 0..1)", ylabel="EI")
ax2[1].legend(fontsize=8)
plt.tight_layout()
_chart2.pyplot(fig2)
plt.close(fig2)
_notes2.caption("How to read this chart: top = what the GP believes about the error vs trim code (band = 95 %), red = "
           "measurements so far, green dashed = best so far. Bottom = expected improvement: tall where the mean is "
           "low (exploit) or the band is wide (explore). The purple line is the next code to measure.")
# ---------------------------------------------------------------- part C
st.header("C. Wafer-map kriging from a few probed dies")
_chart3, _ctl3, _notes3 = demo_block("27_gaussian_processes_3")
w1 = w2 = _ctl3
n_probe = w1.slider("probed dies", 10, 150, 50, step=5, help="Dies actually measured; the rest are predicted.")
ell_w = w2.slider(r"spatial length-scale $\ell$ (wafer radii)", 0.05, 2.0, 0.5, step=0.05,
                  help="Distance over which the wafer signature changes. Too small = islands around each probed "
                       "die; too large = a flat tilted plane.")
@st.cache_data(show_spinner=False)
def krige(npb, l_):
    w = wafer_map_param(radius=12, noise_sd=0.3, n_outliers=0, seed=0)
    XY = w[["x", "y"]].to_numpy() / 12.0
    idx = np.random.default_rng(0).choice(len(w), int(npb), replace=False)
    v = w["value"].to_numpy()[idx]
    d2 = ((XY[idx][:, None] - XY[idx][None]) ** 2).sum(-1)
    Ky = v.var() * np.exp(-0.5 * d2 / l_ ** 2) + 0.09 * np.eye(len(idx))
    L = np.linalg.cholesky(Ky)
    al = linalg.solve_triangular(L.T, linalg.solve_triangular(L, v - v.mean(), lower=True), lower=False)
    Ks = v.var() * np.exp(-0.5 * ((XY[idx][:, None] - XY[None]) ** 2).sum(-1) / l_ ** 2)
    m = Ks.T @ al + v.mean()
    vv = linalg.solve_triangular(L, Ks, lower=True)
    s = np.sqrt(np.clip(v.var() - (vv ** 2).sum(0), 0, None))
    return w, idx, m, s
w, idx, m_w, s_w = krige(n_probe, ell_w)
rm_w = float(np.sqrt(np.mean((m_w - w["trend"]) ** 2)))
st.info(f"RMSE of the kriged map vs the true signature: {rm_w:.3f} mV (single-die noise 0.3 mV, signature range "
        f"{w['trend'].max() - w['trend'].min():.1f} mV).")
st.markdown("*In test terms: each square is a die; the left map is the (unknown) true signature, the middle the "
            "map estimated from the probed dies (red dots), the right the uncertainty: dark near probed dies, "
            "bright in unprobed regions.*")
fig3, ax3 = plt.subplots(1, 3, figsize=(15, 4.5))
vmin, vmax = float(w["trend"].min()), float(w["trend"].max())
for a_, vals, ttl in [(ax3[0], w["trend"], "true signature"), (ax3[1], m_w, f"kriged mean ({n_probe} dies)"),
                      (ax3[2], s_w, "kriging sd")]:
    sc = a_.scatter(w["x"], w["y"], c=vals, s=30, marker="s", cmap="viridis",
                    vmin=None if a_ is ax3[2] else vmin, vmax=None if a_ is ax3[2] else vmax)
    a_.set(title=ttl, aspect="equal", xticks=[], yticks=[])
    fig3.colorbar(sc, ax=a_, shrink=0.8)
ax3[1].scatter(w["x"].iloc[idx], w["y"].iloc[idx], s=8, color="r")
plt.tight_layout()
_chart3.pyplot(fig3)
plt.close(fig3)
_notes3.caption("How to read these maps: compare left and middle (same colour scale): a good kriging reproduces the "
           "bowl and the left-right gradient without copying the die noise. The right map shows where the "
           "estimate is weak: probe more dies there.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m27 Gaussian processes", [
        {"concept": "GP posterior from the Gaussian conditional",
         "formula": r"\bar f_* = K_*^\top (K+\sigma_n^2I)^{-1}y",
         "ds_role": "Non-parametric regression with uncertainty",
         "ds_detail": "Fits a smooth curve without choosing a functional form and returns a calibrated band.",
         "elec": "Parameter drift vs temperature or time",
         "elec_detail": "Data: a few chamber or burn-in readouts per part. Decision: guard-band where the band is "
                        "wide; plan the next temperature. Pitfall: extrapolating beyond the measured range."},
        {"concept": "Kernel length-scale and the log marginal likelihood",
         "formula": r"\log p(y) = -\tfrac12 y^\top K_y^{-1}y - \tfrac12\log|K_y| - \tfrac n2\log 2\pi",
         "ds_role": "Hyperparameter learning (empirical Bayes)",
         "ds_detail": "Balances data fit against complexity without a validation split.",
         "elec": "Spatial correlation length on a wafer",
         "elec_detail": "Data: probed dies with x, y. Decision: how many dies to probe for a given map accuracy. "
                        "Pitfall: sharp local defects are smoothed away."},
        {"concept": "Kriging (2-D GP interpolation)",
         "formula": r"\bar f(x_*) = \sum_i \alpha_i k(x_*, x_i)",
         "ds_role": "Spatial interpolation",
         "ds_detail": "The geostatistics origin of GPs: predicts unmeasured locations with an error map.",
         "elec": "Sample-probe wafer maps",
         "elec_detail": "Data: a subset of dies measured on a slow test. Decision: skip the slow test on the rest "
                        "or flag regions to measure. Pitfall: edge effects need edge dies in the sample."},
        {"concept": "Expected improvement",
         "formula": r"\text{EI} = (g^+-\xi-\mu)\Phi(z) + s\phi(z)",
         "ds_role": "Bayesian optimisation / experiment design",
         "ds_detail": "Chooses the next expensive evaluation, trading exploitation against exploration.",
         "elec": "Trim or bias tuning with few bench measurements",
         "elec_detail": "Data: measured error at a few trim settings. Decision: next setting to try. Pitfall: a "
                        "too-long length-scale skips narrow minima."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Take one parameter vs one or two continuous inputs (temperature, stress time, die x/y) for a few parts.\n"
        "2. Scale the inputs to about unit range and fit `GaussianProcessRegressor(C(1)*Matern(nu=2.5)+WhiteKernel(), "
        "normalize_y=True, n_restarts_optimizer=5)`.\n"
        "3. Check the fitted length-scale and noise against physics and your gauge study; look at the band on "
        "held-out points.\n"
        "4. Use the sd map to choose the next measurement points.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- More than a few thousand points: $O(n^3)$; use sparse GPs, boosting (m17) or splines.\n"
        "- Many inputs (tens of WS tests): distances lose meaning; use tree models or linear models.\n"
        "- Sharp steps or local defects (edge rings, scratches): a stationary smooth kernel blurs them.\n"
        "- You need predictions far outside the measured range: the GP only returns its prior there.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Geostatistics / mining**: kriging of ore grades (where GPs started).\n"
        "- **Machine learning**: hyperparameter tuning of neural networks by Bayesian optimisation.\n"
        "- **Climate and sensors**: interpolating temperature fields from weather stations.\n"
        "- **Robotics**: learning dynamics models with uncertainty from few trials.")
st.subheader("Key takeaways")
st.markdown(
    "- A GP is a joint Gaussian over function values; the kernel's length-scale, signal and noise sd are the prior.\n"
    "- The posterior mean is a kernel-weighted sum of the data; the variance shrinks near data and returns to the "
    "prior far away.\n"
    "- Fit the hyperparameters by maximising the log marginal likelihood; always include noise.\n"
    "- Exact GPs cost $O(n^3)$: fine for hundreds to a few thousand points.\n"
    "- Expected improvement picks the next expensive measurement.")
st.markdown("**Key formula**")
st.latex(r"\bar f_* = K_*^\top (K+\sigma_n^2 I)^{-1} y,\qquad \operatorname{cov}(f_*) = K_{**} - K_*^\top "
         r"(K+\sigma_n^2 I)^{-1}K_*,\qquad \log p(y) = -\tfrac12 y^\top K_y^{-1}y - \tfrac12\log|K_y| - \tfrac n2\log2\pi")
st.markdown(
    r"- $K$: kernel matrix of the measured inputs; $K_*$: kernel between measured and new inputs; $K_{**}$: kernel "
    r"of the new inputs; $\sigma_n^2$: noise variance; $K_y = K + \sigma_n^2 I$.")
module_nav("m27_gaussian_processes")
