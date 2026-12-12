"""m37 GANs: optimal discriminator and JS divergence explorer, saturating vs non-saturating generator gradient, replay of the from-scratch 1-D GAN and of the Keras 2-D GAN on WS device parameters with distribution tests."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m37_m38 import device_params, mixture_cdf, mixture_pdf, offset_two_lines  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import key_formula, module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b5_deep_learning" / "m37_gan" / "assets" / "m37_assets.npz"
page_header("m37_gan", "m37 Generative adversarial networks (GAN) explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **GAN** learns to *generate* new samples that look like the real ones. Two networks play a game: the "
        r"**generator** $G$ turns random noise $z$ into a fake die $x = G(z)$; the **discriminator** $D$ outputs the "
        "probability that a die is real. $D$ is trained as a classifier (real = 1, fake = 0); $G$ is trained to make "
        "$D$ say 'real', using the gradient that flows back through $D$.\n\n"
        r"For a fixed generator the best discriminator is $D^*(x) = p_{data}(x)/(p_{data}(x)+p_g(x))$, and the game "
        r"value at $D^*$ is $-\log 4 + 2\,\mathrm{JSD}(p_{data}\|p_g)$: training $G$ against a perfect $D$ shrinks the "
        "Jensen-Shannon divergence, which is zero only when the fakes have the real distribution.\n\n"
        "**Analogy:** a counterfeiter of components and an incoming inspector. Each new tell the inspector finds is "
        "fixed by the counterfeiter, until the inspector can only guess 50/50.\n\n"
        "**The data here.** A-C: amplifier input offset (mV) from two fab lines (60 % line A near -1 mV, 40 % line B "
        "near +1.4 mV), so the real density is bimodal and known exactly. D: `device_params`: threshold voltage "
        "`vth_mv` and `log10_ioff` per die: correlated, curved and right-skewed.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Part A, set the generator to mean 0, sd 1.3 -> $D^*$ dips below 0.5 between the modes and the JSD is "
        "large -> the generator puts too much mass in the dip.\n"
        "2. Move the generator mean to +4 -> the JSD approaches log 2 = 0.693 and stops changing, while the "
        r"Wasserstein distance keeps growing -> with no overlap JS gives no gradient: the reason for WGAN.\n"
        r"3. Part B, slide $D(G(z))$ down to 0.01 -> the saturating gradient is 0.01, the non-saturating one 0.99 -> "
        "use the non-saturating loss.\n"
        "4. Part C, pick each loss and move the snapshot slider -> the KS curve oscillates rather than falls -> "
        "keep the best validated snapshot, never just the last.\n"
        "5. Part D, move the snapshot -> watch the scatter, the KS and the correlation error; the best step is marked "
        "-> judge every synthetic population against the real-vs-real noise floor.")
use_style()
@st.cache_data(show_spinner=False)
def load_assets(path: str, mtime: float) -> dict:
    del mtime
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
@st.cache_data(show_spinner=False)
def real_sets():
    cols = ["vth_mv", "log10_ioff"]
    return (device_params(4000, seed=0)[cols].to_numpy(), device_params(4000, seed=1)[cols].to_numpy(),
            device_params(4000, seed=2)[cols].to_numpy(), offset_two_lines(4000, seed=1))
X_tr, X_va, X_te, offs = real_sets()
A = load_assets(str(ASSETS), ASSETS.stat().st_mtime) if ASSETS.exists() else None
# ---------------------------------------------------------------- part A
st.header("A. The optimal discriminator and the Jensen-Shannon divergence")
_chart1, _ctl1, _notes1 = demo_block("37_gan_1")
c1 = c2 = c3 = _ctl1
mu_g = c1.slider("generator mean $\\mu_g$ (mV)", -4.0, 4.0, 0.0, step=0.1,
                 help="Centre of a Gaussian generator p_g. The real data have two modes at -1.0 and +1.4 mV.")
s_g = c2.slider("generator sd $\\sigma_g$ (mV)", 0.2, 2.5, 1.3, step=0.05,
                help="Spread of the Gaussian generator. A single Gaussian can never fit two modes: watch D*.")
x_p = c3.slider("probe offset $x$ (mV)", -3.0, 3.0, 0.2, step=0.05,
                help="Where to read D*(x) in the live equation.")
xx = np.linspace(-9, 9, 36001)
dx = xx[1] - xx[0]
p_d, p_g = mixture_pdf(xx), stats.norm.pdf(xx, mu_g, s_g)
m = 0.5 * (p_d + p_g)
def _kl(a, b):
    ok = a > 1e-300
    return float(np.sum(a[ok] * np.log(a[ok] / b[ok])) * dx)
jsd = 0.5 * _kl(p_d, m) + 0.5 * _kl(p_g, m)
V = -np.log(4) + 2 * jsd
pdx, pgx = float(mixture_pdf(x_p)), float(stats.norm.pdf(x_p, mu_g, s_g))
dstar = pdx / (pdx + pgx) if pdx + pgx > 0 else 0.5
w1 = float(np.sum(np.abs(np.cumsum(p_d) - np.cumsum(p_g))) * dx * dx)
live_equation(
    rf"D^*(x) = \frac{{{sym('pd', 'p_{data}(x)', 0)}}}{{{sym('pd', 'p_{data}(x)', 0)} + {sym('pg', 'p_g(x)', 1)}}}",
    rf"D^*({val(x_p, '.2f', 2)}) = \frac{{{val(pdx, '.4f', 0)}}}{{{val(pdx, '.4f', 0)} + {val(pgx, '.4f', 1)}}}",
    result=rf"D^* = {dstar:.3f},\quad \mathrm{{JSD}} = {jsd:.4f},\quad V(D^*,G) = -\log 4 + 2\,\mathrm{{JSD}} = {V:.4f},\quad W_1 = {w1:.3f}\ \mathrm{{mV}}",
    title="Optimal discriminator at the probe offset, and the game value")
param_legend([
    ("p_{data}(x)", "real density (two fab lines)", f"{pdx:.4f}", 0),
    ("p_g(x)", "generator density N(mu_g, sigma_g^2)", f"{pgx:.4f}", 1),
    ("x", "probe offset (mV)", f"{x_p:.2f}", 2),
])
fig, ax = new_figure(10, 3.6)
ax.plot(xx, p_d, color=PARAM_COLORS[0], label="$p_{data}$")
ax.plot(xx, p_g, color=PARAM_COLORS[1], label="$p_g$")
ax.axvline(x_p, color=PARAM_COLORS[2], ls=":", label="probe x")
ax.set_xlim(-4, 6)
ax.set_xlabel("offset (mV)")
ax.set_ylabel("density")
ax2 = ax.twinx()
ax2.plot(xx, np.where(p_d + p_g > 1e-300, p_d / np.maximum(p_d + p_g, 1e-300), 0.5), color=PARAM_COLORS[7], ls="--",
         label="$D^*(x)$")
ax2.axhline(0.5, color="grey", lw=0.7)
ax2.set_ylim(0, 1)
ax2.set_ylabel("$D^*(x)$")
ax.legend(loc="upper left")
ax2.legend(loc="upper right")
_chart1.pyplot(fig, clear_figure=True)
plt.close(fig)
if jsd > 0.69:
    st.warning(f"JSD = {jsd:.3f}, almost log 2 = 0.693: the two densities barely overlap, so JS is flat and gives "
               f"the generator no useful gradient, while W1 = {w1:.2f} mV still measures the distance.")
else:
    st.info(f"JSD = {jsd:.3f} (0 = identical, log 2 = no overlap). D* > 0.5 marks offsets where real dies are more "
            "likely than fakes: the generator is pushed toward them.")
# ---------------------------------------------------------------- part B
st.header("B. Saturating vs non-saturating generator loss")
_chart2, _ctl2, _notes2 = demo_block("37_gan_2")
d_fake = _ctl2.slider("discriminator output on a fake, $D(G(z))$", 0.001, 0.999, 0.02, step=0.001, format="%.3f",
                   help="Early in training D rejects fakes easily, so D(G(z)) is close to 0.")
sat, nons = -d_fake, -(1 - d_fake)
live_equation(
    rf"\frac{{\partial \log(1-{sym('D', 'D', 0)})}}{{\partial a}} = -{sym('D', 'D', 0)},\qquad "
    rf"\frac{{\partial(-\log {sym('D', 'D', 0)})}}{{\partial a}} = -(1-{sym('D', 'D', 0)})",
    rf"-{val(d_fake, '.3f', 0)} = {val(sat, '.3f', 1)},\qquad -(1-{val(d_fake, '.3f', 0)}) = {val(nons, '.3f', 2)}",
    result=rf"\text{{non-saturating / saturating}} = {abs(nons) / abs(sat):.1f}",
    title="Gradient of each generator loss with respect to the discriminator logit a")
dg = np.linspace(0.001, 0.999, 400)
fig, ax = new_figure(9, 3.2)
ax.plot(dg, dg, color=PARAM_COLORS[1], label="|saturating| = D")
ax.plot(dg, 1 - dg, color=PARAM_COLORS[2], label="|non-saturating| = 1 - D")
ax.axvline(d_fake, color=PARAM_COLORS[0], ls=":")
ax.set_xlabel("D(G(z))")
ax.set_ylabel("gradient magnitude")
ax.legend()
_chart2.pyplot(fig, clear_figure=True)
plt.close(fig)
# ---------------------------------------------------------------- part C
st.header("C. Replay: the from-scratch NumPy 1-D GAN")
if A is None:
    st.error("Assets not found. Run `python scripts/make_m37.py` once to train the GANs and save the snapshots.")
else:
    names = [str(n) for n in A["np_names"]]
    labels = {"saturating": "minimax (saturating)", "nonsat": "non-saturating", "wgan": "WGAN (weight clipping)"}
    _chart3, _ctl3, _notes3 = demo_block("37_gan_3")
    loss = _ctl3.radio("generator loss", names, index=names.index("nonsat"), format_func=lambda k: labels.get(k, k),
                    horizontal=True, help="Same nets, seed and data; only the loss differs.")
    li = names.index(loss)
    steps = A["np_steps"]
    ks_curve = A["np_ks"][li]
    si = _ctl3.slider("snapshot (generator step)", 0, len(steps) - 1, int(np.argmin(ks_curve)),
                   help="Default = the snapshot with the lowest KS. Each snapshot uses the same 2000 noise values.")
    xs = A["np_snaps"][li, si]
    ks_now = float(ks_curve[si])
    crit = 1.36 / np.sqrt(len(xs))
    share_b = float((xs > 0.2).mean())
    live_equation(
        rf"D_{{KS}} = \max_x |{sym('F', 'F_g(x)', 1)} - {sym('F', 'F_{data}(x)', 0)}|",
        rf"D_{{KS}} = {val(ks_now, '.3f', 1)}\quad (\text{{5 \% critical value }} 1.36/\sqrt{{{len(xs)}}} = {crit:.3f})",
        result=rf"\text{{share on line B (offset > 0.2): }} {share_b:.3f}\ \text{{(real 0.40)}}",
        title=f"Step {int(steps[si])}: one-sample KS against the exact mixture CDF")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    axes[0].hist(xs, bins=80, range=(-4, 4), density=True, color=PARAM_COLORS[1], alpha=0.5, label="generated")
    xg = np.linspace(-4, 4, 800)
    axes[0].plot(xg, mixture_pdf(xg), color=PARAM_COLORS[0], label="real density")
    axes[0].set_xlabel("offset (mV)")
    axes[0].legend()
    for j, nm in enumerate(names):
        axes[1].plot(steps, A["np_ks"][j], marker="o", ms=3, label=labels.get(nm, nm), lw=2.2 if j == li else 1.0)
    axes[1].axhline(crit, color="grey", ls=":", label="KS 5 % critical")
    axes[1].axvline(steps[si], color=PARAM_COLORS[7], ls="--")
    axes[1].set_xlabel("generator step")
    axes[1].set_ylabel("KS")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    _chart3.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.info(f"{labels.get(loss, loss)}: best KS {ks_curve.min():.3f} at step {int(steps[np.argmin(ks_curve)])}, last "
            f"{ks_curve[-1]:.3f}. GAN training oscillates; that is why you keep the best validated snapshot.")
# ---------------------------------------------------------------- part D
st.header("D. Replay: the Keras 2-D GAN on WS device parameters")
if A is not None:
    gsteps, gscore = A["gan_steps"], A["gan_score"]
    best_i = int(np.argmin(gscore))
    _chart4, _ctl4, _notes4 = demo_block("37_gan_4")
    gi = _ctl4.slider("2-D GAN snapshot", 0, len(gsteps) - 1, best_i,
                   help="12 chunks of 250 steps. Default = the best validation score (max KS + |corr error|).")
    Xg = A["gan_snaps"][gi]
    ks_v = [stats.ks_2samp(Xg[:, j], X_te[:2000, j]).statistic for j in range(2)]
    r_g, r_r = np.corrcoef(Xg.T)[0, 1], np.corrcoef(X_te.T)[0, 1]
    fl_ks = [stats.ks_2samp(X_va[:2000, j], X_te[:2000, j]).statistic for j in range(2)]
    tbl = pd.DataFrame({
        "this snapshot vs test": [ks_v[0], ks_v[1], r_g, r_g - r_r],
        "real vs real (noise floor)": [fl_ks[0], fl_ks[1], np.corrcoef(X_va.T)[0, 1], np.corrcoef(X_va.T)[0, 1] - r_r]},
        index=["KS vth_mv", "KS log10_ioff", "Pearson r", "r error"])
    m1, m2, m3 = st.columns(3)
    m1.metric("generator step", int(gsteps[gi]))
    m2.metric("validation score", f"{gscore[gi]:.3f}", help="max marginal KS + |correlation error| vs validation dies")
    m3.metric("best step", int(gsteps[best_i]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].scatter(X_te[:2000, 0], X_te[:2000, 1], s=3, alpha=0.35, color=PARAM_COLORS[0], label="real (test)")
    axes[0].scatter(Xg[:, 0], Xg[:, 1], s=3, alpha=0.35, color=PARAM_COLORS[1], label="GAN")
    axes[0].set_xlim(np.quantile(X_te[:, 0], [0.0005, 0.9995]) + np.array([-10, 10]))
    axes[0].set_ylim(np.quantile(X_te[:, 1], [0.0005, 0.9995]) + np.array([-0.5, 0.5]))
    axes[0].set_xlabel("vth (mV)")
    axes[0].set_ylabel("log10 ioff")
    axes[0].legend()
    axes[1].plot(gsteps, gscore, marker="o", color=PARAM_COLORS[2])
    axes[1].axvline(gsteps[gi], color=PARAM_COLORS[7], ls="--")
    axes[1].set_xlabel("generator step")
    axes[1].set_ylabel("validation score (lower = better)")
    plt.tight_layout()
    _chart4.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.dataframe(tbl.style.format("{:.3f}"))
    limit = float(np.quantile(X_tr[:, 1], 0.995))
    st.info(f"Tail check: share of dies with log10_ioff above the training 99.5 % point ({limit:.2f}): real test "
            f"{100 * (X_te[:, 1] > limit).mean():.2f} %, this snapshot {100 * (Xg[:, 1] > limit).mean():.2f} %. "
            "Tails are where GANs are least reliable: never set limits from synthetic dies.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m37 GAN", [
        {"concept": r"Generator $x = G(z)$ trained against a discriminator",
         "formula": r"\min_G\max_D\ \mathbb{E}\log D(x) + \mathbb{E}\log(1-D(G(z)))",
         "ds_role": "Synthetic data / simulation",
         "ds_detail": "A learned sampler for a multivariate distribution with no formula: what-if studies, "
                      "pipeline load tests, sharing the shape of data.",
         "elec": "Synthetic WS parameter populations",
         "elec_detail": "Data: one row per die, a few log/standardised parametrics of one product. Use: try a new "
                        "correlation screen on synthetic dies before real lots. Pitfall: tails and DPPM are not "
                        "trustworthy; never set limits from synthetic dies."},
        {"concept": r"Optimal $D^*$ = density ratio",
         "formula": r"\operatorname{logit} D^* = \log p_{data} - \log p_g",
         "ds_role": "Two-sample testing / drift detection",
         "ds_detail": "A classifier that separates two samples (C2ST) is a multivariate test: AUC 0.5 = same.",
         "elec": "Tester / fab-line drift check",
         "elec_detail": "Data: this week's dies vs a reference window. AUC well above 0.5 flags a shift, and "
                        "feature importance names the tests. Pitfall: lot mix differences also raise the AUC."},
        {"concept": "Conditional generator",
         "formula": r"x = G(z, c)",
         "ds_role": "Data augmentation",
         "ds_detail": "Extra samples of a rare class to help a classifier's boundary.",
         "elec": "Rare wafer-map patterns",
         "elec_detail": "Data: labelled wafer maps with few scratch maps. Pitfall: validate only on real held-out "
                        "fails, otherwise the score measures how well the model recognises the GAN."},
    ])
with st.expander("Applications", expanded=False):
    st.markdown("#### Electronics first")
    st.markdown(
        "1. **Synthetic parametric populations** for what-if analysis of screens and correlation rules (Part D).\n"
        "2. **Drift detection** with the discriminator idea: classifier two-sample test between tester sites, "
        "probe cards or fab lines.\n"
        "3. **Augmenting rare wafer-map classes** (conditional GAN) for a defect classifier, validated on real maps.\n"
        "4. **Privacy-aware sharing** of the shape of data with a supplier, after a memorisation check.")
    st.markdown("#### Honest caveats")
    st.markdown(
        "- A GAN cannot create information: synthetic dies never tighten a yield, Cpk or DPPM estimate.\n"
        "- GANs shrink tails and can drop modes; always ship KS, quantiles, correlation, C2ST and the noise floor.\n"
        "- For 1-3 parameters a parametric model (Gaussian copula, mixture, m19) is simpler and has a likelihood.\n"
        "- Diffusion models (m38) usually cover modes better and train more stably.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Images**: photo-realistic faces and super-resolution (StyleGAN, SRGAN).\n"
        "- **Finance**: synthetic return series for stress testing.\n"
        "- **Healthcare**: synthetic patient records for method development.\n"
        "- **Physics**: fast surrogate simulators for particle-detector showers.")
st.subheader("Key takeaways")
st.markdown(
    r"- $D^* = p_{data}/(p_{data}+p_g)$; at $D^*$ the game value is $-\log 4 + 2\,\mathrm{JSD}$." "\n"
    r"- Use the non-saturating generator loss $-\log D(G(z))$: strong gradient when $D$ wins." "\n"
    "- Training oscillates and can collapse onto modes: keep the best validated snapshot and test mode coverage.\n"
    "- JS is flat for separated distributions; WGAN uses the Wasserstein distance with a Lipschitz critic.\n"
    "- Judge synthetic data with KS, quantiles, correlation and C2ST against a real-vs-real noise floor.")
key_formula(r"D^*(x) = \frac{p_{data}(x)}{p_{data}(x)+p_g(x)},\qquad V(D^*,G) = -\log 4 + 2\,\mathrm{JSD}(p_{data}\,\|\,p_g)",
            "The best discriminator is a density ratio; against it the generator minimises the Jensen-Shannon divergence.")
st.markdown("**Go deeper:** `modules/b5_deep_learning/m37_gan/lesson.ipynb`")
module_nav("m37_gan")
