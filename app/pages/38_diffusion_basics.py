"""m38 Diffusion basics: forward noising q(x_t|x_0) explorer with schedules, the DDPM sampler driven by the exact noise predictor of a known mixture, wafer-map noising, and a replay of the Keras 2-D DDPM on WS device parameters."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m37_m38 import OFFSET_MIX, device_params, mixture_cdf, mixture_pdf, wafer_pattern_map  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import key_formula, module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSETS = (Path(__file__).resolve().parents[2] / "modules" / "b5_deep_learning" / "m38_diffusion_basics" / "assets"
          / "m38_assets.npz")
page_header("m38_diffusion_basics", "m38 Diffusion models (DDPM) explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **diffusion model** generates data by learning to undo noise. The **forward process** adds a little "
        r"Gaussian noise at each of $T$ steps, $x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon$, until "
        r"every sample is pure $N(0,1)$ noise. In closed form $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,"
        r"\varepsilon$ with $\bar\alpha_t = \prod_s(1-\beta_s)$, so any noise level can be sampled in one shot.\n\n"
        r"A network $\varepsilon_\theta(x_t, t)$ is trained by plain regression to predict the added noise "
        r"(the **simplified loss** $\|\varepsilon - \varepsilon_\theta\|^2$). To generate, start from noise and apply "
        "the **DDPM step** $T$ times, each removing a little of the predicted noise and adding a little fresh noise.\n\n"
        "**Analogy:** ink spreading in water, filmed and played backwards one frame at a time: each frame is easy to "
        "predict from the next, even though jumping from grey water to the drop at once is impossible.\n\n"
        "**The data here.** A-B: amplifier offset (mV) of two fab lines (a known bimodal mixture), standardised. "
        "C: an edge-ring wafer fail map. D: `device_params` (vth_mv, log10_ioff), the same data as m37.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Part A, move the step $t$ -> the two modes shrink toward 0 and blur into one bump; the live equation "
        r"shows $\sqrt{\bar\alpha_t}$ and $\sqrt{1-\bar\alpha_t}$ -> by the last step the data are $N(0,1)$.\n"
        r"2. Switch the schedule to cosine -> $\bar\alpha_t$ falls more evenly; the linear schedule spends many late "
        "steps on almost pure noise.\n"
        "3. Part B, the sampler uses the *exact* noise predictor of the mixture: with T = 200 the KS is near the "
        "noise floor -> the sampler formula is right. Drop T to 5 -> KS grows: too few, too large reverse steps.\n"
        r"4. Lower the end noise $\beta_{max}$ -> $\bar\alpha_T$ is no longer near 0, the sampler starts from the wrong "
        "distribution and the result is wrong.\n"
        "5. Part D, move through the reverse chain of the trained Keras model -> noise turns into the curved, "
        "correlated vth / ioff cloud.")
use_style()
def linear_betas(T, b1=1e-4, bT=0.02):
    s = 1000 / T
    return np.clip(np.linspace(b1 * s, bT * s, T), 1e-8, 0.999)
def cosine_betas(T, s=0.008):
    f = lambda t: np.cos((t / T + s) / (1 + s) * np.pi / 2) ** 2
    ab = f(np.arange(T + 1)) / f(0)
    return np.clip(1 - ab[1:] / ab[:-1], 1e-8, 0.999)
def make_schedule(kind, T, bmax_scale=1.0):
    b = (linear_betas(T) if kind == "linear" else cosine_betas(T)) * bmax_scale
    b = np.clip(b, 1e-8, 0.999)
    return b, 1 - b, np.cumprod(1 - b)
# standardised mixture of the two fab lines
_mu, _sd = np.asarray(OFFSET_MIX["mu"]), np.asarray(OFFSET_MIX["sd"])
_w = np.asarray(OFFSET_MIX["w"])
M_MEAN = float((_w * _mu).sum())
M_SD = float(np.sqrt((_w * (_sd ** 2 + _mu ** 2)).sum() - M_MEAN ** 2))
ZMU, ZSD = (_mu - M_MEAN) / M_SD, _sd / M_SD
def q_t_pdf(x, ab):
    v = ab * ZSD ** 2 + 1 - ab
    return (_w * np.exp(-0.5 * (x[..., None] - np.sqrt(ab) * ZMU) ** 2 / v) / np.sqrt(2 * np.pi * v)).sum(-1)
def eps_star(x, ab):
    m, v = np.sqrt(ab) * ZMU, ab * ZSD ** 2 + 1 - ab
    lr = np.log(_w) - 0.5 * np.log(v) - 0.5 * (x[..., None] - m) ** 2 / v
    r = np.exp(lr - lr.max(-1, keepdims=True))
    r /= r.sum(-1, keepdims=True)
    return -np.sqrt(1 - ab) * (r * (-(x[..., None] - m) / v)).sum(-1)
@st.cache_data(show_spinner=False)
def run_sampler(kind, T, bmax_scale, var, n=4000, seed=0):
    b, a, ab = make_schedule(kind, T, bmax_scale)
    abp = np.r_[1.0, ab[:-1]]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    keep = {T: x.copy()}
    for t in range(T - 1, -1, -1):
        x = (x - b[t] / np.sqrt(1 - ab[t]) * eps_star(x, ab[t])) / np.sqrt(a[t])
        if t > 0:
            s2 = b[t] if var == "beta" else b[t] * (1 - abp[t]) / (1 - ab[t])
            x = x + np.sqrt(s2) * rng.normal(size=n)
        if t in (int(T * 0.5), int(T * 0.1)):
            keep[t] = x.copy()
    keep[0] = x
    return keep
@st.cache_data(show_spinner=False)
def load_assets(path: str, mtime: float) -> dict:
    del mtime
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
@st.cache_data(show_spinner=False)
def real_test():
    return device_params(4000, seed=2)[["vth_mv", "log10_ioff"]].to_numpy(), \
        device_params(4000, seed=1)[["vth_mv", "log10_ioff"]].to_numpy()
# ---------------------------------------------------------------- part A
st.header("A. The forward process: noising in closed form")
_chart1, _ctl1, _notes1 = demo_block("38_diffusion_basics_1")
a1 = a2 = a3 = _ctl1
kind = a1.radio("noise schedule", ["linear", "cosine"], horizontal=True,
                help="Linear (Ho et al.): beta from 1e-4 to 0.02 at T = 1000, scaled for other T. Cosine (Nichol & "
                     "Dhariwal): destroys information more evenly. Recommended: linear for T >= 200, cosine for small T.")
T_a = a2.slider("number of steps $T$", 10, 1000, 200, step=10,
                help="More steps = smaller noise per step. 200-1000 is typical.")
t_a = a3.slider("current step $t$", 1, int(T_a), max(1, int(T_a) // 4),
                help="How far along the forward process to look.")
b_a, al_a, ab_a = make_schedule(kind, int(T_a))
abt = float(ab_a[t_a - 1])
x0_probe = float(ZMU[1])
live_equation(
    rf"x_t = {sym('sa', r'\sqrt{\bar\alpha_t}', 0)}\,x_0 + {sym('sn', r'\sqrt{1-\bar\alpha_t}', 1)}\,\varepsilon,"
    rf"\qquad \bar\alpha_t = \prod_{{s\le t}}(1-{sym('b', r'\beta_s', 2)})",
    rf"x_{{{t_a}}} = {val(np.sqrt(abt), '.4f', 0)}\,x_0 + {val(np.sqrt(1 - abt), '.4f', 1)}\,\varepsilon,\qquad "
    rf"{sym('b', r'\beta_t', 2)} = {val(b_a[t_a - 1], '.2e', 2)}",
    result=rf"\bar\alpha_t = {abt:.4f},\quad \mathrm{{SNR}} = \bar\alpha_t/(1-\bar\alpha_t) = {abt / max(1 - abt, 1e-12):.3g},"
           rf"\quad \text{{line-B die }} x_0 = {x0_probe:.2f} \to E[x_t] = {np.sqrt(abt) * x0_probe:.3f}",
    title="Closed-form forward process at the chosen step")
param_legend([
    (r"\sqrt{\bar\alpha_t}", "how much of the clean die survives", f"{np.sqrt(abt):.4f}", 0),
    (r"\sqrt{1-\bar\alpha_t}", "sd of the added noise", f"{np.sqrt(1 - abt):.4f}", 1),
    (r"\beta_t", "noise variance added at this one step", f"{b_a[t_a - 1]:.2e}", 2),
])
xg = np.linspace(-4, 4, 801)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].plot(xg, q_t_pdf(xg, 1.0), color=PARAM_COLORS[7], ls="--", label="data $q(x_0)$ (standardised)")
axes[0].plot(xg, q_t_pdf(xg, abt), color=PARAM_COLORS[0], label=f"$q(x_t)$, t = {t_a}")
axes[0].plot(xg, stats.norm.pdf(xg), color=PARAM_COLORS[1], ls=":", label="N(0, 1)")
axes[0].set_xlabel("x")
axes[0].legend(fontsize=8)
_, _, ab_lin = make_schedule("linear", int(T_a))
_, _, ab_cos = make_schedule("cosine", int(T_a))
tt = np.arange(1, int(T_a) + 1)
axes[1].plot(tt, ab_lin, color=PARAM_COLORS[0], lw=2.2 if kind == "linear" else 1, label="linear")
axes[1].plot(tt, ab_cos, color=PARAM_COLORS[2], lw=2.2 if kind == "cosine" else 1, label="cosine")
axes[1].axvline(t_a, color=PARAM_COLORS[7], ls=":")
axes[1].set_xlabel("step t")
axes[1].set_ylabel(r"$\bar\alpha_t$")
axes[1].legend()
plt.tight_layout()
_chart1.pyplot(fig, clear_figure=True)
plt.close(fig)
# ---------------------------------------------------------------- part B
st.header("B. The DDPM sampler with the exact noise predictor")
st.markdown(
    r"For a Gaussian-mixture data distribution the optimal noise predictor $\varepsilon^*(x_t,t) = "
    r"-\sqrt{1-\bar\alpha_t}\,\nabla\log q_t(x_t)$ is known exactly, so the sampler can be tested on its own: if the "
    "formula is right, the samples must have the data distribution.")
_chart2, _ctl2, _notes2 = demo_block("38_diffusion_basics_2")
b1c = b2c = b3c = _ctl2
kind_b = b1c.radio("schedule for sampling", ["linear", "cosine"], index=1, horizontal=True,
                   help="Cosine works better with few steps.")
T_b = b2c.select_slider("sampler steps $T$", options=[5, 10, 20, 50, 100, 200], value=200,
                        help="Each step costs one network call. Fewer steps = coarser approximation.")
bscale = b2c.slider("end-noise scale (x beta)", 0.05, 1.0, 1.0, step=0.05,
                    help="Shrinks every beta. Below about 0.3 the total noise is too small: abar_T is not near 0.")
var_b = b3c.radio("sampler variance $\\sigma_t^2$", ["beta", "beta_tilde"], horizontal=True,
                  help="The two standard valid choices (Ho et al. 2020).")
keep = run_sampler(kind_b, int(T_b), float(bscale), var_b)
_, _, ab_b = make_schedule(kind_b, int(T_b), float(bscale))
xs = keep[0] * M_SD + M_MEAN
ks_b = stats.kstest(xs, mixture_cdf)
t_step = max(1, int(T_b) // 2)
b_b, al_b, _ = make_schedule(kind_b, int(T_b), float(bscale))
live_equation(
    rf"x_{{t-1}} = \frac{{1}}{{\sqrt{{{sym('a', r'\alpha_t', 0)}}}}}\Big(x_t - \frac{{{sym('b', r'\beta_t', 1)}}}"
    rf"{{\sqrt{{1-{sym('ab', r'\bar\alpha_t', 2)}}}}}\,\varepsilon_\theta(x_t,t)\Big) + \sigma_t z",
    rf"x_{{{t_step - 1}}} = \frac{{1}}{{\sqrt{{{val(al_b[t_step - 1], '.4f', 0)}}}}}\Big(x_{{{t_step}}} - "
    rf"\frac{{{val(b_b[t_step - 1], '.4f', 1)}}}{{\sqrt{{1-{val(ab_b[t_step - 1], '.4f', 2)}}}}}\,\varepsilon^*\Big) + \sigma_t z",
    result=rf"\bar\alpha_T = {ab_b[-1]:.2e},\quad D_{{KS}} = {ks_b.statistic:.4f}\ (\text{{5 \% critical }} "
           rf"{1.36 / np.sqrt(len(xs)):.4f})",
    title=f"Reverse step at t = {t_step} of {int(T_b)}, and the KS test of the final samples against the exact CDF")
fig, axes = plt.subplots(1, 3, figsize=(14, 3.3), sharey=True)
og = np.linspace(-3.5, 3.5, 700)
for ax, (t_k, lab) in zip(axes, [(int(T_b), "start: pure noise"), (int(T_b * 0.1), "10 % of steps left"), (0, "final")]):
    xk = keep.get(t_k, keep[0]) * M_SD + M_MEAN
    ax.hist(xk, bins=70, range=(-3.5, 3.5), density=True, alpha=0.5, color=PARAM_COLORS[0])
    ax.plot(og, mixture_pdf(og), color=PARAM_COLORS[1], label="real density")
    ax.set_title(f"t = {t_k} ({lab})")
    ax.set_xlabel("offset (mV)")
axes[0].legend()
plt.tight_layout()
_chart2.pyplot(fig, clear_figure=True)
plt.close(fig)
if ab_b[-1] > 1e-2:
    st.warning(f"abar_T = {ab_b[-1]:.3f}: the forward process does not reach N(0,1), but the sampler starts from "
               f"N(0,1). The samples are wrong (KS {ks_b.statistic:.3f}).")
elif ks_b.statistic > 2 * 1.36 / np.sqrt(len(xs)):
    st.warning(f"KS {ks_b.statistic:.3f}: with T = {int(T_b)} the reverse steps are too large for the Gaussian "
               "approximation. Use more steps or the cosine schedule.")
else:
    st.success(f"KS {ks_b.statistic:.4f} (p = {ks_b.pvalue:.2f}): the samples match the two-line offset "
               f"distribution; share on line B {np.mean(xs > 0.2):.3f} (real 0.40).")
# ---------------------------------------------------------------- part C
st.header("C. The same forward process on a wafer map")
_chart3, _ctl3, _notes3 = demo_block("38_diffusion_basics_3")
cc1 = cc2 = _ctl3
pattern = cc1.selectbox("fail pattern", ["edge_ring", "centre", "scratch", "random"],
                        help="Spatial signature of the fails. Fail = +1, pass = -1 before noising.")
t_w = cc1.slider("noise step t (T = 200, linear)", 0, 200, 30,
                 help="Partial noising (t of about 20-60) then denoising with a trained conv net gives a new map with the "
                      "same signature (SDEdit-style augmentation).")
_, _, ab_w = make_schedule("linear", 200)
wm = wafer_pattern_map(pattern, 24, seed=0)
on = ~np.isnan(wm)
x0w = np.where(on, 2 * np.nan_to_num(wm) - 1, 0.0)
abw = 1.0 if t_w == 0 else float(ab_w[t_w - 1])
xtw = np.sqrt(abw) * x0w + np.sqrt(1 - abw) * np.random.default_rng(1).normal(size=x0w.shape)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
axes[0].imshow(np.where(on, x0w, np.nan), cmap="coolwarm", vmin=-2.5, vmax=2.5)
axes[0].set_title("clean map")
axes[1].imshow(np.where(on, xtw, np.nan), cmap="coolwarm", vmin=-2.5, vmax=2.5)
axes[1].set_title(f"t = {t_w}, abar = {abw:.3f}")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
cc2.pyplot(fig, clear_figure=True)
plt.close(fig)
cc1.caption(f"Signal kept: {np.sqrt(abw):.2f}, noise sd: {np.sqrt(1 - abw):.2f}. Red = fail, blue = pass.")
# ---------------------------------------------------------------- part D
st.header("D. Replay: the Keras 2-D DDPM on WS device parameters")
if not ASSETS.exists():
    st.error("Assets not found. Run `python scripts/make_m38.py` once to train the model and save the reverse chain.")
else:
    A = load_assets(str(ASSETS), ASSETS.stat().st_mtime)
    X_te, X_va = real_test()
    tlist = [int(t) for t in A["traj_t"]]
    t_d = _ctl3.select_slider("reverse-chain step t", options=tlist, value=0,
                           help=f"T = {int(A['T'])} reverse steps; t = {int(A['T'])} is pure noise, t = 0 the samples.")
    P = A["traj"][tlist.index(t_d)]
    ks_d = [stats.ks_2samp(P[:, j], X_te[:2000, j]).statistic for j in range(2)]
    fl = [stats.ks_2samp(X_va[:2000, j], X_te[:2000, j]).statistic for j in range(2)]
    tbl = pd.DataFrame({"samples at this t vs test": [ks_d[0], ks_d[1], np.corrcoef(P.T)[0, 1]],
                        "real vs real (noise floor)": [fl[0], fl[1], np.corrcoef(X_va.T)[0, 1]]},
                       index=["KS vth_mv", "KS log10_ioff", "Pearson r"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].scatter(X_te[:2000, 0], X_te[:2000, 1], s=3, alpha=0.3, color=PARAM_COLORS[0], label="real (test)")
    axes[0].scatter(P[:, 0], P[:, 1], s=3, alpha=0.35, color=PARAM_COLORS[1], label=f"chain at t = {t_d}")
    axes[0].set_xlim(370, 530)
    axes[0].set_ylim(-11, -6)
    axes[0].set_xlabel("vth (mV)")
    axes[0].set_ylabel("log10 ioff")
    axes[0].legend()
    axes[1].plot(np.arange(1, len(A["loss_hist"]) + 1) * 250, A["loss_hist"], marker="o", color=PARAM_COLORS[2])
    axes[1].set_xlabel("training step")
    axes[1].set_ylabel("batch simplified loss")
    plt.tight_layout()
    _chart3.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.dataframe(tbl.style.format("{:.3f}"))
    if t_d == 0:
        st.info(f"Final samples: KS {max(ks_d):.3f} (noise floor {max(fl):.3f}). Training took "
                f"{float(A['train_seconds']):.0f} s on the GPU; no snapshot picking was needed, unlike the m37 GAN.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m38 Diffusion", [
        {"concept": r"Reverse diffusion sampler with a noise predictor $\varepsilon_\theta$",
         "formula": r"x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon_\theta\big) + \sigma_t z",
         "ds_role": "Synthetic data / simulation",
         "ds_detail": "Stable, mode-covering generator for multivariate tabular data.",
         "elec": "Realistic parametric populations",
         "elec_detail": "Data: one row per die, standardised (log for currents) WS parameters. Use: what-if studies "
                        "of screens and correlations. Pitfall: tails and DPPM still come from real dies only."},
        {"concept": "Partial noising + denoising",
         "formula": r"x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\varepsilon",
         "ds_role": "Data augmentation",
         "ds_detail": "Noise a real example part-way and denoise it: a new example with the same structure.",
         "elec": "Wafer-map augmentation",
         "elec_detail": "Data: labelled wafer fail maps, few of the rare pattern. Needs a conv noise predictor (m33). "
                        "Pitfall: validate the defect classifier on real held-out maps only."},
        {"concept": r"Score $\nabla\log q_t$ = scaled noise prediction",
         "formula": r"\varepsilon^* = -\sqrt{1-\bar\alpha_t}\,\nabla_{x}\log q_t(x)",
         "ds_role": "Imputation / anomaly scoring",
         "ds_detail": "Conditioning the reverse chain on known coordinates fills missing ones; large denoising error "
                      "marks points far from the learned density.",
         "elec": "Fill a skipped test, flag odd dies",
         "elec_detail": "Data: dies with one parametric not measured (test-time reduction). Pitfall: an imputed value "
                        "is a guess with spread; never bin a die on it."},
    ])
with st.expander("Applications", expanded=False):
    st.markdown("#### Electronics first")
    st.markdown(
        "1. **Generating realistic parametric populations** (Part D) for simulation of screens and limits studies.\n"
        "2. **Wafer-map augmentation** of rare spatial signatures for a defect classifier (Part C idea).\n"
        "3. **Imputation** of tests skipped by test-time reduction, from the correlated tests.\n"
        "4. **Anomaly scoring** by denoising error at small t.")
    st.markdown("#### Honest caveats")
    st.markdown(
        "- Synthetic dies add no information: never compute DPPM, Cpk or limits from them.\n"
        "- Sampling costs T network calls; check KS vs T before cutting steps.\n"
        "- Always ship KS, quantiles, correlation, C2ST and the real-vs-real noise floor with synthetic data.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Images and video**: Stable Diffusion, Imagen, text-to-image.\n"
        "- **Audio**: speech and music generation (DiffWave).\n"
        "- **Molecules and proteins**: structure generation (RFdiffusion).\n"
        "- **Weather**: probabilistic forecast ensembles.")
st.subheader("Key takeaways")
st.markdown(
    r"- Forward process in closed form: $q(x_t\mid x_0) = N(\sqrt{\bar\alpha_t}x_0, (1-\bar\alpha_t)I)$; need $\bar\alpha_T\approx 0$." "\n"
    r"- Train by regression: $L_{simple} = \|\varepsilon - \varepsilon_\theta(x_t, t)\|^2$ at a random step per sample." "\n"
    r"- The noise predictor is a scaled score; the DDPM step removes predicted noise and adds $\sigma_t z$." "\n"
    "- Standardise the data; check the loss per t; fewer steps cost accuracy.\n"
    "- Judge samples like any generator: KS, quantiles, correlation, C2ST vs the noise floor.")
key_formula(r"L_{simple} = \mathbb{E}\big\|\varepsilon - \varepsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\varepsilon,\ t)\big\|^2,"
            r"\qquad x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon_\theta\Big) + \sigma_t z",
            "Noise a die to a random level and learn to predict the noise; to sample, remove the predicted noise step by step.")
st.markdown("**Go deeper:** `modules/b5_deep_learning/m38_diffusion_basics/lesson.ipynb`")
module_nav("m38_diffusion_basics")
