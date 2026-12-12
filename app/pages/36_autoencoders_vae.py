"""m36 Autoencoders / VAE: reconstruction error vs code size (AE vs PCA), live VAE KL term and reparameterisation, and WS anomaly detection with AE / DAE / VAE vs the m22 and m25 methods (precomputed models)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
ASSETS = Path(__file__).resolve().parents[2] / "modules" / "b5_deep_learning" / "m36_autoencoders_vae" / "assets"
page_header("m36_autoencoders_vae", "m36 Autoencoders & VAE explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "An **autoencoder** (AE) is a network trained to copy its input to its output through a narrow "
        r"**bottleneck** (the code $z$). Encoder $f$ squeezes the 12 WS tests of a die into $k$ numbers, decoder $g$ "
        r"rebuilds the 12 tests; training minimises $\|x - g(f(x))\|^2$. A die that cannot be rebuilt well does not "
        "follow the learned structure: its **reconstruction error** is an anomaly score. A *linear* AE learns the "
        "same subspace as PCA (m22); a non-linear AE can follow curved relations between tests.\n\n"
        "A **variational autoencoder** (VAE) makes the code a distribution "
        r"$q(z\mid x) = \mathcal N(\mu, \sigma^2)$ and maximises the **ELBO** = reconstruction term minus "
        r"$D_{\text{KL}}(q\,\|\,\mathcal N(0, I))$. The **reparameterisation trick** $z = \mu + \sigma\varepsilon$ "
        "lets gradients flow through the random sample.\n\n"
        "**Analogy:** describing a die to a colleague over the phone in two numbers. If they can rebuild all 12 "
        "readings from them, the die is ordinary.\n\n"
        "**The data here.** `ws_parametric_ae`: 3000 dies x 12 WS tests driven by 2 hidden process factors through "
        "curved relations. Lots A-C train, lot D is a held-out reference. Planted outliers: `tail` (one test far "
        "out), `corr` (two tests against their correlation), `manifold` (inside the flat PCA plane but off the curved "
        "surface). Models were trained once on the GPU by `scripts/make_m36.py`.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Part A: move the **code size k** -> the PCA error equals the sum of the discarded eigenvalues; the AE "
        "error is lower at small k because it can bend -> at k = 2 the AE already rebuilds what PCA needs 3-4 "
        "components for.\n"
        r"2. Part B: set $\mu = 0$, $\sigma = 1$ -> the KL term is 0 (the code equals the prior); move $\mu$ to 2 "
        r"-> KL grows as $\mu^2/2$ -> the KL is the price a die pays for a code far from the prior.\n"
        "3. Raise the **number of samples** -> the Monte Carlo KL and the reparameterised gradient converge to the "
        "closed form.\n"
        "4. Part C: pick **PCA SPE**, then **AE recon** -> the diamond `manifold` dies rise above the threshold only "
        "for the AE -> the flat plane cannot see that they are off the curved surface.\n"
        "5. Lower the **false-alarm rate** -> the threshold rises and fewer outliers are caught: that trade-off is "
        "the overkill decision.\n"
        "6. Pick a probe die -> the bars show which tests the model could not rebuild (the start of failure "
        "analysis).")
use_style()
@st.cache_resource(show_spinner=False)
def load_assets():
    f = ASSETS / "m36_scores.npz"
    if not f.exists():
        return None
    return dict(np.load(f))
data = load_assets()
if data is None:
    st.error("Assets missing: run `python scripts/make_m36.py` to train the models and save the scores.")
    st.stop()
Z, tr, otype, TESTS = data["Z"], data["train"], data["otype"], list(data["tests"])
ev = data["pca_eigen"]
# ---------------------------------------------------------------- part A
st.header("A. Reconstruction error vs code size: PCA (linear AE) and a non-linear AE")
_chart1, _ctl1, _notes1 = demo_block("36_autoencoders_vae_1")
a1 = a2 = _ctl1
ks = list(data["ks"])
k = a1.select_slider("code size k", options=ks, value=2,
                     help="Numbers in the bottleneck. For PCA = number of principal components. Recommended: the "
                          "number of hidden process factors (here 2); too large and the AE also rebuilds anomalies.")
show_lin = a2.checkbox("show the linear-AE = PCA identity", value=True,
                       help="A linear AE trained by gradient descent reaches exactly the PCA error (lesson 3.1).")
ki = ks.index(k)
pca_err = float(data["pca_mse"][ki])
ae_err = float(data["ae_mse"][ki])
disc = ev[k:]
terms = " + ".join(val(v, ".3f", 0) for v in disc[:3]) + (r" + \dots" if len(disc) > 3 else "")
live_equation(
    symbolic=(rf"\overline{{\|\tilde z - \hat z\|^2}}_{{\text{{PCA}}}} = \sum_{{j > {sym('k', 'k', 1)}}} {sym('l', r'\lambda_j', 0)}"
              rf",\qquad \overline{{\|z - g(f(z))\|^2}}_{{\text{{AE}}}} = {sym('ae', r'r_{\text{AE}}', 2)}"),
    substituted=rf"\sum_{{j > {val(k, '.0f', 1)}}} \lambda_j = {terms}",
    result=(rf"\text{{PCA}} = {pca_err:.3f},\qquad {sym('ae', r'r_{\text{AE}}', 2)} = {ae_err:.3f}\quad"
            rf"\text{{(mean squared error per die, standardised units, of a total variance of {ev.sum():.1f})}}"),
    title="Linear AE optimum = PCA = sum of discarded eigenvalues (Eckart-Young); the non-linear AE can go lower",
)
param_legend([
    (r"\lambda_j", "PCA eigenvalues (variance of each principal direction)", ", ".join(f"{v:.2f}" for v in ev[:4]), 0),
    ("k", "code size / number of PCs kept", f"{k}", 1),
    (r"r_{\text{AE}}", "mean reconstruction error of the 12-32-16-k MLP autoencoder (green line)", f"{ae_err:.3f}", 2),
])
if ae_err < 0.7 * pca_err:
    st.success(f"At k = {k} the non-linear AE error ({ae_err:.2f}) is well below PCA's ({pca_err:.2f}): the curved "
               "relations between tests are real structure that a flat plane cannot follow.")
else:
    st.info(f"At k = {k} PCA ({pca_err:.2f}) and the AE ({ae_err:.2f}) are close: with enough components the flat "
            "model covers the bends too (and the AE gains little).")
fig, ax = new_figure("Mean reconstruction error per die vs code size", "code size k", "mean squared error", figsize=(8, 3.5))
ax.plot(ks, data["pca_mse"], "o-", color=PARAM_COLORS[0], label="PCA = optimal linear AE")
if show_lin:
    ax.plot(ks, [ev[kk:].sum() * (tr.sum() - 1) / tr.sum() for kk in ks], "x", color="k", ms=10,
            label="sum of discarded eigenvalues")
ax.plot(ks, data["ae_mse"], "s-", color=PARAM_COLORS[2], label="non-linear AE (tanh MLP)")
ax.axvline(k, color=PARAM_COLORS[1], ls="--", label=f"k = {k}")
ax.set_yscale("log")
ax.legend(fontsize=8)
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: y = how badly the model rebuilds a normal die (log scale), x = how many numbers "
           "it may keep. The blue PCA line and the black crosses coincide (a linear AE can do no better than PCA). "
           "The green AE line drops faster: it needs fewer numbers because it can bend.")
st.markdown("*In test terms: how many numbers you need to describe a good die well enough to rebuild all 12 WS "
            "readings, with a flat (PCA) or a curved (AE) description.*")
# ---------------------------------------------------------------- part B
st.header("B. The VAE: KL term in closed form and the reparameterisation trick")
_chart2, _ctl2, _notes2 = demo_block("36_autoencoders_vae_2")
b1 = b2 = b3 = _ctl2
mu = b1.slider(r"code mean $\mu$", -3.0, 3.0, 0.8, step=0.1,
               help="Mean of the encoder's code distribution q(z|x) for one die (one latent dimension).")
sigma = b1.slider(r"code sd $\sigma$", 0.1, 3.0, 0.6, step=0.05,
                  help="Spread of q(z|x): how uncertain the encoder is about this die's code.")
beta = b2.slider(r"KL weight $\beta$", 0.0, 5.0, 1.0, step=0.1,
                 help="1 = the true ELBO. Larger = smoother codes but blurrier reconstructions and risk of posterior "
                      "collapse; smaller = closer to a plain AE.")
n_s = b2.select_slider("number of samples S", options=[10, 100, 1000, 10000, 100000], value=1000,
                       help="Monte Carlo samples of eps for the KL estimate and the reparameterised gradient.")
seed_b = b3.number_input("Seed", value=0, step=1, help="Seed of the eps samples.")
kl = 0.5 * (mu ** 2 + sigma ** 2 - 1 - np.log(sigma ** 2))
@st.cache_data(show_spinner=False)
def eps_draw(n_, s_):
    return np.random.default_rng(int(s_)).normal(size=int(n_))
eps = eps_draw(n_s, seed_b)
zs = mu + sigma * eps
kl_mc = float(np.mean(-0.5 * ((zs - mu) ** 2 / sigma ** 2 + np.log(sigma ** 2)) + 0.5 * zs ** 2))
g_mu, g_s = float(np.mean(2 * zs)), float(np.mean(2 * zs * eps))
live_equation(
    symbolic=(rf"D_{{\text{{KL}}}} = \tfrac12\big({sym('mu', r'\mu', 0)}^2 + {sym('s', r'\sigma', 1)}^2 - 1 - "
              rf"\log {sym('s', r'\sigma', 1)}^2\big),\qquad z = {sym('mu', r'\mu', 0)} + {sym('s', r'\sigma', 1)}\,"
              rf"{sym('e', r'\varepsilon', 2)}"),
    substituted=(rf"D_{{\text{{KL}}}} = \tfrac12\big({val(mu, '.2f', 0)}^2 + {val(sigma, '.2f', 1)}^2 - 1 - "
                 rf"\log {val(sigma, '.2f', 1)}^2\big)"),
    result=(rf"D_{{\text{{KL}}}} = {kl:.4f}\ \ (\text{{MC with }} S = {n_s}: {kl_mc:.4f}),\quad \beta D_{{\text{{KL}}}} = "
            rf"{beta * kl:.4f},\quad \widehat{{\partial_\mu \mathbb E z^2}} = {g_mu:.3f}\ (2\mu = {2 * mu:.2f}),\ "
            rf"\widehat{{\partial_\sigma \mathbb E z^2}} = {g_s:.3f}\ (2\sigma = {2 * sigma:.2f})"),
    title="KL of the code distribution to the prior N(0, 1); reparameterised Monte Carlo gradient of E[z^2]",
)
param_legend([
    (r"\mu", "mean of q(z|x) (blue curve centre)", f"{mu:.2f}", 0),
    (r"\sigma", "sd of q(z|x) (blue curve width)", f"{sigma:.2f}", 1),
    (r"\varepsilon", "parameter-free noise N(0, 1): the only random part (green histogram of z)", f"S = {n_s}", 2),
])
if abs(mu) < 0.15 and abs(sigma - 1) < 0.1:
    st.info("The code distribution equals the prior: KL is about 0. If every die looks like this, the code carries "
            "no information about the die (posterior collapse).")
elif kl > 3:
    st.warning(f"KL = {kl:.2f} nats: this die's code is far from the prior. A VAE pays this cost only if the "
               "reconstruction improves by more; a die far from the prior is at the edge of the process.")
else:
    st.success(f"KL = {kl:.2f} nats: a moderately informative code. The Monte Carlo estimate {kl_mc:.3f} agrees "
               "with the closed form within sampling noise.")
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
zz = np.linspace(-6, 6, 400)
axes[0].plot(zz, np.exp(-0.5 * zz ** 2) / np.sqrt(2 * np.pi), color="grey", ls="--", label="prior p(z) = N(0, 1)")
axes[0].plot(zz, np.exp(-0.5 * ((zz - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), color=PARAM_COLORS[0],
             label=r"q(z|x) = N($\mu$, $\sigma^2$)")
axes[0].hist(zs[:5000], bins=60, density=True, alpha=0.35, color=PARAM_COLORS[2], label="reparameterised samples z")
axes[0].set(title=f"code distribution vs prior: KL = {kl:.3f}", xlabel="z", xlim=(-6, 6))
axes[0].legend(fontsize=8)
mus = np.linspace(-3, 3, 121)
for s_, c_ in [(0.3, PARAM_COLORS[4]), (1.0, PARAM_COLORS[7]), (sigma, PARAM_COLORS[1])]:
    axes[1].plot(mus, 0.5 * (mus ** 2 + s_ ** 2 - 1 - np.log(s_ ** 2)), color=c_, label=rf"$\sigma$ = {s_:.2f}")
axes[1].scatter([mu], [kl], s=80, color=PARAM_COLORS[0], zorder=5, label="current")
axes[1].set(title=r"KL as a function of $\mu$", xlabel=r"$\mu$", ylabel="KL (nats)")
axes[1].legend(fontsize=8)
plt.tight_layout()
_chart2.pyplot(fig)
plt.close(fig)
_notes2.caption("How to read these charts: left, the encoder's distribution for one die (blue) against the prior (grey "
           "dashed); the green histogram is z = mu + sigma * eps, so its shape follows mu and sigma exactly while "
           "eps stays the same. Right, the KL penalty as a parabola in mu, lowest at sigma = 1.")
# ---------------------------------------------------------------- part C
st.header("C. Anomaly detection on WS parametric data: AE / DAE / VAE vs PCA and m25 methods")
METHODS = {
    "AE recon (k=2)": ("rec", "rec_ae"), "DAE recon (k=2)": ("rec", "rec_dae"), "VAE recon (k=2)": ("rec", "rec_vae"),
    "PCA SPE (k=3, m22)": ("rec", "rec_pca3"), "Mahalanobis (m25)": ("score", "s_maha"),
    "Isolation forest (m25)": ("score", "s_iforest"), "LOF k=20 (m25)": ("score", "s_lof"),
}
_chart3, _ctl3, _notes3 = demo_block("36_autoencoders_vae_3")
c1 = c2 = c3 = _ctl3
method = c1.selectbox("method", list(METHODS), help="Reconstruction methods also give per-test contributions.")
alpha = c2.slider(r"false-alarm rate $\alpha$", 0.002, 0.05, 0.01, step=0.002, format="%.3f",
                  help="Share of clean reference dies (lot D, no planted outlier) allowed above the threshold. "
                       "0.01 = the 99 % quantile.")
outl_idx = np.flatnonzero(otype != "none")
probe_opts = [f"{i} ({otype[i]})" for i in outl_idx] + ["0 (none)"]
probe_s = c3.selectbox("probe die", probe_opts, help="A planted outlier (or a normal die) whose score and per-test "
                                                      "contributions are shown.")
probe = int(probe_s.split(" ")[0])
@st.cache_data(show_spinner=False)
def all_scores():
    out, recs = {}, {}
    for name, (kind, key) in METHODS.items():
        if kind == "rec":
            recs[name] = (Z - data[key]) ** 2
            out[name] = recs[name].sum(1)
        else:
            out[name] = data[key]
    return out, recs
scores, recs = all_scores()
y_out = (otype != "none").astype(int)
ref = (~tr) & (y_out == 0)
s = scores[method]
thr = float(np.quantile(s[ref], 1 - alpha))
rows = []
for name, sc in scores.items():
    th = np.quantile(sc[ref], 1 - alpha)
    rows.append({"method": name, "AP": average_precision_score(y_out, sc),
                 "false alarm (clean A-C)": float((sc[tr & (y_out == 0)] > th).mean()),
                 **{f"caught {t}": float((sc[otype == t] > th).mean()) for t in ["tail", "corr", "manifold"]}})
res = pd.DataFrame(rows).set_index("method")
m1, m2, m3, m4 = st.columns(4)
m1.metric("average precision", f"{res.loc[method, 'AP']:.3f}")
m2.metric("caught tail / corr", f"{res.loc[method, 'caught tail']:.0%} / {res.loc[method, 'caught corr']:.0%}")
m3.metric("caught manifold", f"{res.loc[method, 'caught manifold']:.0%}")
m4.metric("false alarms on clean A-C", f"{res.loc[method, 'false alarm (clean A-C)']:.1%}")
live_equation(
    symbolic=(rf"{sym('r', 'r(x)', 3)} = \sum_{{j=1}}^{{12}} (z_j - \hat z_j)^2,\qquad \text{{alarm if }} "
              rf"{sym('r', 'r(x)', 3)} > {sym('t', 't_{1-\alpha}', 1)}"),
    substituted=(rf"r(x_{{{probe}}}) = {val(s[probe], '.3f', 3)},\qquad t_{{{1 - alpha:.3f}}} = {val(thr, '.3f', 1)}"),
    result=rf"\text{{die {probe} ({otype[probe]}): }}" + (r"\text{ALARM}" if s[probe] > thr else r"\text{pass}"),
    title=f"{method}: score of the probe die and the empirical threshold from the clean reference lot",
)
param_legend([
    ("r(x)", "score of the probe die (purple marker)", f"{s[probe]:.3f}", 3),
    (r"t_{1-\alpha}", "threshold = (1 - alpha) quantile of clean lot-D scores (red dashed line)", f"{thr:.3f}", 1),
])
if method.startswith("PCA") and res.loc[method, "caught manifold"] < 0.5:
    st.warning("PCA SPE misses most `manifold` dies: they lie inside the flat 3-PC plane. Switch to an AE to see them.")
elif method.startswith(("AE", "DAE", "VAE")):
    st.success("The autoencoder learned the curved surface: off-surface (`manifold`) dies get large reconstruction "
               "errors although every single test and every PC score is ordinary.")
elif method.startswith("Isolation"):
    st.info("Isolation forest uses axis-parallel random splits: on strongly correlated, curved data it isolates the "
            "corners of the normal cloud as easily as the outliers.")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [2, 1]})
die = np.arange(len(s))
axes[0].scatter(die[y_out == 0], s[y_out == 0], s=3, color="grey", alpha=0.4, label="normal")
for t, c_, mk in [("tail", PARAM_COLORS[4], "^"), ("corr", PARAM_COLORS[2], "s"), ("manifold", PARAM_COLORS[0], "D")]:
    axes[0].scatter(die[otype == t], s[otype == t], s=45, color=c_, marker=mk, edgecolors="k", label=t)
axes[0].scatter([probe], [s[probe]], s=180, color=PARAM_COLORS[3], edgecolors="k", zorder=6, label="probe die")
axes[0].axhline(thr, color="r", ls="--", label=f"threshold ({1 - alpha:.1%})")
axes[0].set(title=method, xlabel="die index", ylabel="anomaly score")
if s.min() > 0:
    axes[0].set_yscale("log")
axes[0].legend(fontsize=7, ncol=3)
if method in recs:
    contrib = recs[method][probe]
    top = np.argsort(-contrib)[:8]
    axes[1].barh([TESTS[j] for j in top][::-1], contrib[top][::-1], color=PARAM_COLORS[1])
    axes[1].set(title=f"die {probe}: per-test squared error", xlabel=r"$(z_j - \hat z_j)^2$")
else:
    axes[1].text(0.5, 0.5, "per-test contributions are only\navailable for reconstruction methods",
                 ha="center", va="center", transform=axes[1].transAxes)
    axes[1].set_axis_off()
plt.tight_layout()
_chart3.pyplot(fig)
plt.close(fig)
_notes3.caption("How to read these charts: left, every die's score in die order (log scale); the red line is the "
           "threshold that lets the chosen share of clean reference dies through. Markers above the line are caught. "
           "Right, which tests the model could not rebuild for the probe die: one or two long bars = those tests "
           "broke the usual pattern.")
st.dataframe(res.style.format("{:.3f}"), width="stretch")
st.caption("How to read this table: AP = average precision over all thresholds (1 = perfect ranking of the 36 "
           "planted outliers); 'caught' = share of each outlier type above the threshold at the chosen alpha; "
           "false alarm = share of clean training-lot dies above it (training dies are rebuilt slightly better, so "
           "this is usually below alpha).")
if res["AP"].idxmax().startswith("LOF"):
    st.info("LOF ranks best here: 2250 training dies in 12 tests is enough to estimate local density. The AE's edge "
            "grows with the number of tests, and it gives per-test contributions and microsecond scoring.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m36 Autoencoders & VAE", [
        {"concept": r"Undercomplete AE, reconstruction error $\|x - g(f(x))\|^2$",
         "formula": r"\min_{f,g} \tfrac1n\sum_i \|x_i - g(f(x_i))\|^2",
         "ds_role": "Non-linear dimension reduction / anomaly detection",
         "ds_detail": "A bottleneck network learns the main structure of normal data; the residual is a "
                      "non-linear SPE. A linear AE spans the PCA subspace (m22).",
         "elec": "Multivariate WS parametric screening",
         "elec_detail": "Data: one row per die, standardised WS tests of known-good lots. Decision: flag dies "
                        "whose tests cannot be rebuilt (a PAT-like screen in many tests at once). Pitfall: "
                        "excursions inside the training lots are learned as normal."},
        {"concept": "Denoising AE",
         "formula": r"\min \mathbb E\|x - g(f(x+\varepsilon))\|^2",
         "ds_role": "Robust representation learning / denoising",
         "ds_detail": "Corrupting the input forces the model to learn where the data lives instead of copying; "
                      "the output points back toward high density.",
         "elec": "Clean noisy repeat measurements",
         "elec_detail": "Data: tests with known repeatability noise. Decision: a denoised estimate of each die's "
                        "true parameters, more stable scores. Pitfall: noise level much larger than the real "
                        "repeatability blurs real structure."},
        {"concept": "VAE: ELBO, KL closed form, reparameterisation",
         "formula": r"\text{ELBO} = \mathbb E_q[\log p(x\mid z)] - D_{\text{KL}}(q\|p)",
         "ds_role": "Generative modelling / likelihood-based scoring",
         "ds_detail": "A probabilistic model of the data: sample synthetic dies, score -ELBO, and get a code "
                      "distribution per die (uncertainty).",
         "elec": "Synthetic good dies and likelihood scores",
         "elec_detail": "Data: standardised WS tests. Decision: generate realistic test data for program "
                        "debug, or score dies by -ELBO. Pitfall: posterior collapse (check the KL per latent "
                        "dimension) and blurry reconstructions."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet take the WS parametric columns of known-good lots; log-transform leakage tests; "
        "drop constant columns; impute the rest with the training median.\n"
        "2. Standardise with the training mean and sd; hold out a clean lot as the threshold reference.\n"
        "3. Train `dense_ae(p, k)` (lesson Part 6) with k from the PCA parallel analysis (m22); compare k - 1 and "
        "k + 1 on a validation lot.\n"
        "4. Threshold at the 99 % quantile of the reference lot; compare AP and catches with PCA SPE and LOF on "
        "known failures; read the per-test contributions of every alarm.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- The structure is linear: PCA with T^2 / SPE limits (m22) is simpler and has statistical limits.\n"
        "- Few dies (hundreds): the network memorises; use PCA, Mahalanobis or LOF (m25).\n"
        "- You need a guaranteed false-alarm rate without a clean reference lot.\n"
        "- You want to predict an FT outcome: use a supervised model (m16, m17) on the labelled data.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Predictive maintenance**: AE reconstruction error on vibration and sensor streams.\n"
        "- **Fraud detection**: transactions that a model of normal behaviour cannot rebuild.\n"
        "- **Image generation and compression**: VAEs are the latent space of modern diffusion models (m38).\n"
        "- **Drug discovery**: VAEs generate new molecules from a learned latent space.")
st.subheader("Key takeaways")
st.markdown(
    r"- AE: minimise $\|x - g(f(x))\|^2$ through a bottleneck; the reconstruction error is a non-linear SPE." "\n"
    "- A linear AE reaches exactly the PCA error (same subspace, arbitrary basis).\n"
    "- DAE: rebuild the clean input from a noisy copy; it learns where the data lives.\n"
    r"- VAE: maximise the ELBO; $D_{\text{KL}} = \frac12(\mu^2 + \sigma^2 - 1 - \log\sigma^2)$; "
    r"$z = \mu + \sigma\varepsilon$ makes sampling differentiable." "\n"
    "- Thresholds are empirical quantiles on a clean held-out lot; watch capacity, contamination and collapse.")
st.markdown("**Key formula**")
st.latex(r"r(x) = \|x - g(f(x))\|^2,\qquad \text{ELBO}(x) = \mathbb E_{q(z\mid x)}[\log p(x\mid z)] - "
         r"\tfrac12\sum_m\big(\mu_m^2 + \sigma_m^2 - 1 - \log\sigma_m^2\big)")
st.markdown(
    r"- $f$, $g$: encoder and decoder; $r(x)$: reconstruction error (anomaly score)." "\n"
    r"- $q(z\mid x) = \mathcal N(\mu, \sigma^2)$: the VAE encoder; $p(x\mid z)$: the decoder's Gaussian likelihood.")
st.markdown("**Go deeper:** `modules/b5_deep_learning/m36_autoencoders_vae/lesson.ipynb`")
module_nav("m36_autoencoders_vae")
