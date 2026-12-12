"""m23 ICA: mix a sine, a square and a noise source with a mixing-angle slider; compare PCA and FastICA un-mixing; live kurtosis of a probe component."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy import stats
from sklearn.decomposition import PCA, FastICA
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import mixed_sources  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m23_ica", "m23 Independent component analysis (ICA) explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        r"Every measured channel $x$ is a blend of hidden **sources** $s$: $x = A s$, with an unknown **mixing "
        r"matrix** $A$. ICA estimates an un-mixing matrix $W$ so that $y = W x$ gives back the sources, using only "
        "one assumption: the sources are **independent and not Gaussian**.\n\n"
        "Why non-Gaussian? By the central limit theorem (m03) a sum of independent signals looks *more Gaussian* "
        "than each of them. So ICA turns the un-mixing weights until each output is as **non-Gaussian** as "
        r"possible (FastICA measures this with negentropy; the simplest gauge is excess kurtosis $E[y^4] - 3$, "
        "which is 0 for a Gaussian). PCA cannot do this: it only makes outputs *uncorrelated*, and uncorrelated "
        "blends are still blends.\n\n"
        "**Analogy:** the cocktail party: three microphones, three voices; each microphone hears all three. ICA "
        "plays back each voice on its own.\n\n"
        "**The data here.** Three (or two) standardised sources: a 5 Hz sine (device output), a 13 Hz square wave "
        "(supply ripple coupled through the board) and a noise source you choose; they are mixed by a crosstalk "
        "matrix whose strength you set with the mixing angle, plus a little sensor noise.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Leave the angle at 30 degrees -> the middle column (PCA) still shows blended waveforms while the right "
        "column (ICA) shows a clean sine, a clean square and the noise, possibly upside down and in another order "
        "-> because ICA is defined only up to sign, order and scale.\n"
        "2. Set the angle to 0 -> the channels are already the sources; both methods trivially work.\n"
        "3. Raise the angle to 50 -> the mixing matrix becomes nearly singular, and the small sensor noise starts "
        "to leak into the recovered sources (watch the |corr| matrix).\n"
        "4. Choose third source = Gaussian -> ICA still recovers everything (at most one Gaussian source is "
        "allowed). With two Gaussian sources it would not.\n"
        "5. Move the **probe component** -> the live kurtosis equation gives the excess kurtosis of that output: "
        "about -1.5 for a sine, -2 for a square, -1.2 uniform, +3 Laplace, 0 Gaussian. Compare it with the "
        "kurtosis of the mixed channels: closer to 0 (the CLT at work).")
use_style()
_chart1, _ctl1, _notes1 = demo_block("23_ica_1")
c1 = c2 = c3 = _ctl1
angle = c1.slider("mixing angle (degrees)", 0, 50, 30, step=1,
                  help="Strength of the crosstalk: 0 = each channel sees one source only; 50 = strong mixing "
                       "(condition number of A about 16). Real board crosstalk is usually a few % to tens of %.")
n_src = c1.radio("number of sources / channels", [2, 3], index=1, horizontal=True,
                 help="ICA needs at least as many measured channels as sources. Here channels = sources.")
third = c2.selectbox("third source (noise type)", ["uniform", "laplace", "gaussian"],
                     help="uniform: flat noise (kurtosis -1.2); laplace: spiky / bursty (kurtosis +3); gaussian: "
                          "thermal-like (kurtosis 0, the one Gaussian source ICA tolerates). Used only with 3 sources.")
n = c2.slider("number of samples", 300, 5000, 2000, step=100,
              help="Samples per channel. Higher moments are noisy: kurtosis has sd about sqrt(24/n); use thousands "
                   "of samples for reliable ICA.")
seed = c3.number_input("Seed", value=0, step=1, help="Seed for the noise and for FastICA's random start.")
probe = c3.slider("probe ICA component", 1, int(n_src), 1,
                  help="Which ICA output to evaluate in the live kurtosis equation (orange in the chart).")
@st.cache_data(show_spinner=False)
def run(n_, angle_, nsrc_, third_, seed_):
    t_, S_, X_, A_ = mixed_sources(int(n_), angle_deg=float(angle_), n_sources=int(nsrc_), third=third_, seed=int(seed_))
    Yp_ = PCA(int(nsrc_), whiten=True).fit_transform(X_)
    ica_ = FastICA(int(nsrc_), random_state=int(seed_), whiten="unit-variance", max_iter=1000)
    Yi_ = ica_.fit_transform(X_)
    return t_, S_, X_, A_, Yp_, Yi_, ica_.n_iter_
t, S, X, A, Yp, Yi, n_iter = run(n, angle, n_src, third, seed)
def abs_corr(P_, Q_):
    k_ = P_.shape[1]
    return np.abs(np.corrcoef(np.c_[P_, Q_].T)[:k_, k_:])
C_pca, C_ica = abs_corr(Yp, S), abs_corr(Yi, S)
src_names = ["sine (device)", "square (ripple)", f"{third} noise"][: int(n_src)]
y = Yi[:, probe - 1]
y = (y - y.mean()) / y.std()
m4 = float(np.mean(y ** 4))
kurt = m4 - 3
k_mix = stats.kurtosis(X, axis=0)
match = int(C_ica[probe - 1].argmax())
se = np.sqrt(24 / len(y))
st.markdown(r"**Live equation: excess kurtosis of the probe ICA component** (its non-Gaussianity)")
live_equation(
    symbolic=(rf"{sym('k', r'\kappa', 1)} = \frac{{1}}{{n}}\sum_{{i=1}}^{{{sym('n', 'n', 0)}}} {sym('y', 'y_i', 4)}^4 - 3,"
              r"\qquad y \text{ centred, unit variance}"),
    substituted=(rf"\kappa = \frac{{1}}{{{val(len(y), '.0f', 0)}}}\left({val(y[0], '.2f', 4)}^4 + {val(y[1], '.2f', 4)}^4 + "
                 rf"\dots\right) - 3 = {val(m4, '.3f', 4)} - 3"),
    result=(rf"\kappa = {kurt:+.3f}\quad(\pm {2 * se:.3f}\text{{ is the 95 \% band around 0 for Gaussian noise}})"),
    title=f"ICA component {probe}: best match = {src_names[match]} (|r| = {C_ica[probe - 1, match]:.3f})",
)
param_legend([
    ("n", "number of samples", f"{len(y)}", 0),
    ("y_i", "samples of the probe ICA output (orange trace)", f"{y[0]:.2f}, {y[1]:.2f}, ...", 4),
    (r"\kappa", "excess kurtosis: < 0 flat / bimodal, > 0 spiky, 0 Gaussian", f"{kurt:+.3f}", 1),
    (r"\kappa(x)", "kurtosis of the mixed channels (closer to 0)", ", ".join(f"{v:+.2f}" for v in k_mix), 7),
])
if abs(kurt) < 2 * se:
    st.warning(f"The probe component's kurtosis {kurt:+.3f} is inside the Gaussian noise band ±{2 * se:.3f}: it looks "
               "Gaussian. ICA cannot pin down a Gaussian component: it is identified only because the others are "
               "non-Gaussian (at most one Gaussian source).")
else:
    st.info(f"Kurtosis {kurt:+.3f}: clearly {'sub' if kurt < 0 else 'super'}-Gaussian "
            f"({'flat-topped: sine, square, uniform or bimodal' if kurt < 0 else 'spiky: bursts, heavy tails'}); "
            f"the mixed channels are at {', '.join(f'{v:+.2f}' for v in k_mix)}, closer to 0, as the CLT predicts.")
cond = np.linalg.cond(A)
worst_ica, worst_pca = C_ica.max(0).min(), C_pca.max(0).min()
m1, m2, m3, m4c = st.columns(4)
m1.metric("worst source recovery, ICA", f"{worst_ica:.3f}")
m2.metric("worst source recovery, PCA", f"{worst_pca:.3f}")
m3.metric("condition number of A", f"{cond:.1f}")
m4c.metric("FastICA iterations", f"{n_iter}")
if angle == 0:
    st.info("Angle 0: no mixing, both methods return the channels themselves (up to sign and order).")
elif worst_ica > 0.99 and worst_pca < 0.95:
    st.success(f"ICA recovers every source with |r| ≥ {worst_ica:.3f}; PCA's worst match is only {worst_pca:.3f}: it "
               "decorrelated the channels but did not un-mix them.")
elif worst_ica < 0.97:
    st.warning(f"ICA's worst recovery is {worst_ica:.3f}: with condition number {cond:.0f} the un-mixing amplifies "
               "the sensor noise, or there are too few samples. More samples or less mixing help.")
st.markdown("*In test terms: the left column is what the tester's three channels record (each a blend of device "
            "output, supply ripple and noise); the middle is PCA's attempt to separate them; the right is ICA's. A "
            "clean sine and a clean square on the right mean the device output can be measured without the "
            "ripple.*")
win = t < 0.6
fig, axes = plt.subplots(int(n_src), 3, figsize=(14, 1.9 * int(n_src) + 0.8), sharex=True)
for i in range(int(n_src)):
    axes[i, 0].plot(t[win], X[win, i], color="k", lw=0.8)
    axes[i, 0].set_ylabel(f"x{i + 1}")
    axes[i, 1].plot(t[win], Yp[win, i], color=PARAM_COLORS[0], lw=0.8)
    axes[i, 1].set_ylabel(f"PC{i + 1}")
    col = PARAM_COLORS[4] if i == probe - 1 else PARAM_COLORS[2]
    axes[i, 2].plot(t[win], Yi[win, i], color=col, lw=1.4 if i == probe - 1 else 0.8)
    axes[i, 2].set_ylabel(f"IC{i + 1}")
    axes[i, 2].text(0.99, 0.9, f"best: {src_names[int(C_ica[i].argmax())]} |r|={C_ica[i].max():.3f}",
                    transform=axes[i, 2].transAxes, ha="right", va="top", fontsize=8)
    axes[i, 1].text(0.99, 0.9, f"best |r|={C_pca[i].max():.3f}", transform=axes[i, 1].transAxes, ha="right",
                    va="top", fontsize=8)
axes[0, 0].set_title("measured channels x = A s")
axes[0, 1].set_title("PCA (whitened) outputs")
axes[0, 2].set_title("FastICA outputs")
for j in range(3):
    axes[-1, j].set_xlabel("time (s)")
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: each row is one channel / component over the first 0.6 s. Left: the raw "
           "blends. Middle: PCA outputs, uncorrelated but still blends (look for a sine with square steps on it). "
           "Right: ICA outputs; the orange trace is the probe component. The label gives the best-matching true "
           "source and the |correlation| with it: near 1 = clean separation. A flipped or reordered waveform is "
           "still a correct answer (sign and order are not identifiable).")
fig2, axs = plt.subplots(1, 3, figsize=(14, 3.6))
for ax_, C_, nm in [(axs[0], C_pca, "PCA"), (axs[1], C_ica, "ICA")]:
    im = ax_.imshow(C_, vmin=0, vmax=1, cmap="Blues")
    for a_ in range(C_.shape[0]):
        for b_ in range(C_.shape[1]):
            ax_.text(b_, a_, f"{C_[a_, b_]:.2f}", ha="center", va="center", color="k" if C_[a_, b_] < 0.6 else "w")
    ax_.set_xticks(range(len(src_names)), src_names, fontsize=8)
    ax_.set_yticks(range(C_.shape[0]), [f"{nm} {i + 1}" for i in range(C_.shape[0])])
    ax_.set_title(f"|corr({nm} output, true source)|")
bins = np.linspace(-4, 4, 50)
axs[2].hist(X[:, 0] / X[:, 0].std() - X[:, 0].mean() / X[:, 0].std(), bins=bins, density=True, alpha=0.5,
            color=PARAM_COLORS[7], label=f"channel x1 (κ={k_mix[0]:+.2f})")
axs[2].hist(y, bins=bins, density=True, alpha=0.6, color=PARAM_COLORS[4], label=f"IC{probe} (κ={kurt:+.2f})")
gx = np.linspace(-4, 4, 200)
axs[2].plot(gx, stats.norm.pdf(gx), "k--", lw=1, label="Gaussian (κ=0)")
axs[2].set(title="distribution: mixture vs probe IC", xlabel="value (sd)")
axs[2].legend(fontsize=7)
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read these charts. **Left / middle**: rows = outputs, columns = true sources; a perfect "
           "separation is one dark cell (≈1) per row and per column, the rest ≈0 (a permutation matrix). PCA shows "
           "spread-out rows; ICA shows a permutation. **Right**: histogram of the first mixed channel (grey) and of "
           "the probe IC (orange) against the Gaussian bell (dashed): the IC is further from the bell than the "
           "mixture, which is exactly what ICA maximises.")
st.markdown("**Estimated vs true mixing (columns = sources, rows = channels)**")
st.latex(r"A = " + r"\begin{bmatrix}" + r"\\".join(" & ".join(f"{v:.2f}" for v in r) for r in A) + r"\end{bmatrix}"
         + rf",\qquad \operatorname{{cond}}(A) = {cond:.1f}")
st.info("Things to try: angle 50 with 300 samples (recovery degrades), third source = gaussian (still separable), "
        "2 sources (a clean 2x2 permutation), different seeds (ICs may swap order or sign, never quality).")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m23 ICA", [
        {"concept": r"Mixing model $x = As$, un-mixing $y = Wx$",
         "formula": r"y = W x \approx P D s",
         "ds_role": "Blind source separation",
         "ds_detail": "Recovers independent signals from several recorded mixtures without knowing the mixing: "
                      "EEG / MEG artefact removal, audio separation, financial factor models.",
         "elec": "Remove supply ripple from a device-output capture",
         "elec_detail": "Data: simultaneous captures of the output and of supply / ground sense lines. Decision: "
                        "rebuild the output from its own IC only and measure the clean performance. Pitfall: "
                        "delays or filtering between channels break the instantaneous model."},
        {"concept": r"Non-Gaussianity: kurtosis, negentropy $J(y)\approx[E G(y) - E G(\nu)]^2$",
         "formula": r"\kappa = E[y^4] - 3",
         "ds_role": "Feature / component fingerprinting",
         "ds_detail": "The shape of a component's distribution says what kind of process made it (flat, "
                      "bimodal, spiky); used to rank and label components.",
         "elec": "Label the latent factors behind parametric shifts",
         "elec_detail": "Data: standardised WS tests reduced to k PCs (m22). Decision: which IC is a radial "
                        "gradient (uniform), a two-chamber split (bimodal) or an excursion-prone step (heavy "
                        "tails). Pitfall: naming an IC needs a device engineer and a split-lot confirmation."},
        {"concept": r"FastICA fixed point $w^+ = E[z g(w^\top z)] - E[g'(w^\top z)]w$",
         "formula": r"W \leftarrow (WW^\top)^{-1/2}W",
         "ds_role": "Unsupervised representation learning",
         "ds_detail": "A rotation of whitened data chosen by independence instead of variance: the bridge between "
                      "PCA (m22) and nonlinear representation methods.",
         "elec": "Test-board crosstalk diagnosis",
         "elec_detail": "Data: several sense channels on a load board. Decision: the columns of the estimated "
                        "mixing matrix give how strongly each aggressor (clock, ripple) couples into each channel. "
                        "Pitfall: read amplitudes from mixing_, not from the unit-variance ICs."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. Capture at least as many channels as the sources you expect (e.g. device output, supply sense, ground "
        "reference) simultaneously, with the same sample clock.\n"
        "2. Remove the means and any slow drift; check by cross-correlation that the channels are not delayed "
        "relative to each other.\n"
        "3. `FastICA(n_components=k, whiten=\"unit-variance\", random_state=0).fit(X)`; rerun with several seeds and "
        "keep the ICs that reappear.\n"
        "4. Label each IC by its spectrum and kurtosis; remove an aggressor with `inverse_transform` after zeroing "
        "its IC. For parametric tests: standardise, keep the k PCs from m22, then run ICA on them.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- The sources are Gaussian (thermal-like noise only): the rotation is arbitrary; PCA is all you can do.\n"
        "- Fewer channels than sources, or coupling with delays / frequency-dependent filtering: use convolutive "
        "or frequency-domain methods, or adaptive noise cancelling with a reference.\n"
        "- You need components ranked by importance: ICA has no order; use PCA.\n"
        "- Very few samples (hundreds): kurtosis estimates are too noisy.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Neuroscience**: removing eye-blink and heartbeat artefacts from EEG.\n"
        "- **Audio**: separating instruments or speakers from microphone arrays.\n"
        "- **Finance**: independent factors behind asset returns.\n"
        "- **Astronomy / remote sensing**: separating foreground emissions from the cosmic microwave background.")
st.subheader("Key takeaways")
st.markdown(
    r"- Model $x = As$; ICA finds $W$ so that $y = Wx$ has independent outputs, recovered up to sign, order and scale."
    "\n"
    "- Whitening reduces the problem to a rotation; Gaussian sources are rotation-invariant, so at most one may be "
    "Gaussian.\n"
    "- Mixtures are more Gaussian than sources (CLT): maximise non-Gaussianity (kurtosis, negentropy).\n"
    r"- FastICA: $w^+ = E[z\,g(w^\top z)] - E[g'(w^\top z)]\,w$, normalise; symmetric decorrelation for all ICs."
    "\n"
    "- PCA decorrelates, ICA un-mixes: use PCA to choose k and whiten, then ICA to rotate.")
st.markdown("**Key formula**")
st.latex(r"x = As,\quad z = Vx\ (\operatorname{Cov}z = I),\quad w^{+} = E[z\,g(w^\top z)] - E[g'(w^\top z)]\,w,"
         r"\quad W \leftarrow (WW^\top)^{-1/2}W")
st.markdown(
    r"- $x$: measured channels; $s$: independent sources; $A$: mixing matrix; $V$: whitening matrix (PCA, m22)."
    "\n"
    r"- $w$: one row of the un-mixing rotation $W$; $g = \tanh$ (from $G = \log\cosh$), $g' = 1 - \tanh^2$.")
st.markdown("**Go deeper:** `modules/b3_unsupervised/m23_ica/lesson.ipynb`")
module_nav("m23_ica")