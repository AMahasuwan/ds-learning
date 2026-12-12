"""m19 Gaussian mixtures + EM: n_components / covariance_type / EM-iteration stepper, ellipses, probe responsibilities, log-likelihood curve, BIC/AIC."""
import sys
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.patches import Ellipse
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import bimodal_population  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
warnings.filterwarnings("ignore", category=ConvergenceWarning)
CITE_MIX = "PSDS › Ch. 7 Unsupervised Learning › Model-Based Clustering / Mixtures of Normals › p.330-331"
CITE_BIC = "PSDS › Ch. 7 › Model-Based Clustering / Selecting the Number of Clusters › p.333-334"
CITE_NIST = "NIST/SEMATECH e-Handbook › 1.4.2.9.2 Graphical Output and Interpretation › p.599-601"
FEATS = ["vth_mv", "log10_ileak"]
MAX_IT = 60
REG = 1e-6
page_header("m19_gmm_em", "m19 Gaussian mixture & EM explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        r"A **Gaussian mixture model** (GMM) says the dies come from $K$ hidden populations, each a bell-shaped "
        r"cloud with its own share $\pi_k$, centre $\mu_k$ and covariance $\Sigma_k$ (an ellipse): "
        r"$p(x) = \sum_k \pi_k\,\mathcal N(x \mid \mu_k, \Sigma_k)$. Nobody logged which population each die came "
        r"from, so the **EM algorithm** alternates two steps. **E-step**: for every die compute its "
        r"**responsibility** $\gamma_{k}(x)$ = the probability that population $k$ made it (Bayes' rule). "
        r"**M-step**: refit each population as a weighted mean and weighted covariance, with the responsibilities "
        "as weights. Each EM iteration can only raise the log-likelihood. k-means (m18) is the special case with "
        "equal round clouds and hard 0/1 responsibilities.\n\n"
        "**Analogy:** two production recipes were mixed in one lot without a traveller. You guess which die came "
        "from which recipe, re-estimate each recipe's typical readings from your guesses, re-guess, and repeat; "
        "doubtful dies count half to each recipe.\n\n"
        "**The data here.** `bimodal_population`: WS threshold voltage `vth` (mV) and $\\log_{10}$ leakage of dies "
        "from two process populations: A (majority, tight, tilted up) and B (higher vth and leakage, wider, tilted "
        "down). Population B fails FT far more often, so $P(B \\mid x)$ is a screening score.")
    st.caption(f"Reference: {CITE_MIX}; {CITE_BIC}.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Start at the defaults (2 components, full covariance, iteration 60) -> two ellipses, one per population, "
        "ARI about 0.9 -> EM has found both recipes without labels.\n"
        "2. Set the **EM iteration** slider to 0 and step it up -> the ellipses move from the k-means start to their "
        "final shapes while the log-likelihood curve rises at every step.\n"
        "3. Switch **covariance_type** to spherical, then diag -> the ellipses become circles / axis-aligned and "
        "cannot follow the tilt; the BIC chart shows these fits are worse.\n"
        "4. Move the **probe die** across the overlap -> the live equation shows Bayes' rule with numbers and the "
        "responsibilities bar swings from A to B; in the middle both are near 0.5.\n"
        "5. Raise **n_components** to 4-6 -> the likelihood still rises, but BIC (right chart) goes up: the extra "
        "components only fit noise.\n"
        "6. Lower **population shift** to 0.4 -> the two clouds merge; BIC prefers 1 component and the "
        "responsibilities become uncertain everywhere.")
_chart1, _ctl1, _notes1 = demo_block("19_gmm_em_1")
c1 = c2 = c3 = _ctl1
K = c1.slider("n_components $K$", 1, 6, 2,
              help="How many Gaussian populations the model uses. More components always raise the likelihood; "
                   "choose K where BIC is lowest (chart below) and where it makes physical sense.")
cov_type = c1.selectbox("covariance_type", ["full", "tied", "diag", "spherical"], index=0,
                        help="Shape of each ellipse. full = any tilt and width per component (recommended for a few "
                             "tests); tied = one shared shape (like LDA); diag = axis-aligned; spherical = circles "
                             "(closest to k-means).")
it = c1.slider("EM iteration", 0, MAX_IT, MAX_IT,
               help="0 = the start (a k-means split turned into Gaussians); t = after t E-step + M-step pairs. "
                    "Watch the log-likelihood rise at every step.")
n = c2.slider("number of dies", 300, 3000, 1500, step=100,
              help="Dies in the lot. With few dies the covariances are poorly estimated and BIC prefers fewer components.")
frac_b = c2.slider("share of population B", 0.05, 0.6, 0.3, step=0.05,
                   help="True fraction of dies from the second (higher-vth, leakier) population.")
shift = c2.slider("population shift", 0.0, 2.0, 1.0, step=0.1,
                  help="Distance between the two populations relative to the default (25 mV, 0.6 decade). Below about "
                       "0.5 they overlap so much that the mixture is hard to separate.")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Seed of the synthetic dies and of the k-means start. EM finds local maxima: different "
                            "seeds can give different fits when K is large.")
t_rej = c3.slider("reject threshold on P(B | x)", 0.05, 0.95, 0.5, step=0.05,
                  help="A die is flagged as 'probably population B' when its responsibility for the high-vth "
                       "component is at least this. 0.5 = most likely class; lower = catch more B dies at more overkill.")
@st.cache_data(show_spinner=False)
def load(n_, f_, s_, seed_):
    d = bimodal_population(n=n_, frac_b=f_, shift=s_, seed=seed_)
    return d[FEATS].to_numpy(), d["pop"].to_numpy(), d["ft_fail"].to_numpy()
def to_full(cov, ct, k_, d_):
    if ct == "full":
        return cov
    if ct == "tied":
        return np.repeat(cov[None], k_, 0)
    if ct == "diag":
        return np.array([np.diag(c) for c in cov])
    return np.array([c * np.eye(d_) for c in cov])
def log_gauss(X, mu, S):
    L = np.linalg.cholesky(S)
    sol = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (X.shape[1] * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + (sol ** 2).sum(0))
def log_joint(X, w, Sf, M):
    return np.column_stack([np.log(w[k]) + log_gauss(X, M[k], Sf[k]) for k in range(len(w))])
def m_step(X, R, ct):
    d_ = X.shape[1]
    Nk = R.sum(0) + 10 * np.finfo(float).eps
    M = (R.T @ X) / Nk[:, None]
    w = Nk / Nk.sum()
    if ct == "full":
        cov = np.array([((R[:, k] * (X - M[k]).T) @ (X - M[k])) / Nk[k] + REG * np.eye(d_) for k in range(len(Nk))])
    elif ct == "tied":
        cov = (X.T @ X - (Nk * M.T) @ M) / Nk.sum() + REG * np.eye(d_)
    else:
        diag = (R.T @ (X * X)) / Nk[:, None] - 2 * M * (R.T @ X) / Nk[:, None] + M ** 2 + REG
        cov = diag if ct == "diag" else diag.mean(1)
    return w, M, to_full(cov, ct, len(Nk), d_)
@st.cache_data(show_spinner=False)
def run_em(n_, f_, s_, seed_, k_, ct):
    X, _, _ = load(n_, f_, s_, seed_)
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd                                   # EM on z-scores (reg_covar is then meaningful); shown in mV
    lab = KMeans(n_clusters=k_, n_init=1, random_state=int(seed_)).fit_predict(Z)
    w, M, S = m_step(Z, np.eye(k_)[lab], ct)
    Ws, Ms, Ss, LL = [w], [M], [S], []
    for _ in range(MAX_IT):
        lj = log_joint(Z, w, S, M)
        lse = logsumexp(lj, axis=1)
        LL.append(float(lse.mean()))
        w, M, S = m_step(Z, np.exp(lj - lse[:, None]), ct)
        Ws.append(w)
        Ms.append(M)
        Ss.append(S)
    lj = log_joint(Z, w, S, M)
    LL.append(float(logsumexp(lj, axis=1).mean()))
    return mu, sd, Z, np.array(Ws), np.array(Ms), np.array(Ss), np.array(LL)
@st.cache_data(show_spinner=False)
def info_criteria(n_, f_, s_, seed_):
    X, _, _ = load(n_, f_, s_, seed_)
    Z = (X - X.mean(0)) / X.std(0)
    out = {}
    for ct in ["full", "tied", "diag", "spherical"]:
        rows = []
        for kk in range(1, 7):
            g = GaussianMixture(kk, covariance_type=ct, n_init=1, random_state=0, max_iter=200).fit(Z)
            rows.append((kk, g.bic(Z), g.aic(Z)))
        out[ct] = np.array(rows)
    return out
X, pop, fail = load(int(n), float(frac_b), float(shift), int(seed))
mu_s, sd_s, Z, WS, MS, SS, LL = run_em(int(n), float(frac_b), float(shift), int(seed), int(K), cov_type)
w, M, S = WS[it], MS[it], SS[it]
lj = log_joint(Z, w, S, M)
lse = logsumexp(lj, axis=1)
R = np.exp(lj - lse[:, None])
ll_now = float(lse.mean())
d = 2
p_cov = {"full": K * d * (d + 1) / 2, "tied": d * (d + 1) / 2, "diag": K * d, "spherical": K}[cov_type]
n_par = int(p_cov + K * d + K - 1)
bic = -2 * ll_now * len(Z) + n_par * np.log(len(Z))
aic = -2 * ll_now * len(Z) + 2 * n_par
Mraw = M * sd_s + mu_s
Sraw = S * np.outer(sd_s, sd_s)
kB = int(np.argmax(Mraw[:, 0]))
hard = R.argmax(1)
ari = adjusted_rand_score(pop, hard)
pB = R[:, kB]
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("mean log-likelihood", f"{ll_now:.4f}")
m2.metric("free parameters p", f"{n_par}")
m3.metric("BIC (lower is better)", f"{bic:.1f}")
m4.metric("ARI vs true populations", f"{ari:.3f}")
m5.metric("uncertain dies (0.2 < max γ < 0.8)", f"{int((R.max(1) < 0.8).sum())}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        r"- **mean log-likelihood** $\frac1n\sum_i \log p(x_i)$ (on z-scores): how well the mixture explains the dies; "
        "EM never lowers it.\n"
        r"- **p**: number of free parameters ($Kd$ means $+$ covariance entries $+ K-1$ weights).\n"
        r"- **BIC** $= -2\hat\ell + p\log n$; compare across $K$ and covariance types, lower is better. "
        r"AIC $= -2\hat\ell + 2p$ " + f"(now {aic:.1f}).\n"
        "- **ARI**: agreement of the hard labels with the hidden true populations (1 = perfect, 0 = chance).\n"
        "- **uncertain dies**: dies whose largest responsibility is below 0.8; they sit in the overlap.")
if it < MAX_IT and abs(LL[it + 1] - LL[it]) > 1e-4:
    st.info(f"Iteration {it}: the log-likelihood is still rising ({LL[it]:.4f} -> {LL[it + 1]:.4f} next step).")
wmin = float(w.min())
if wmin < 0.02 and K > 1:
    st.warning(f"One component has weight {wmin:.3f} (about {wmin * len(Z):.0f} dies): it is fitting a handful of "
               "dies or noise. Reduce n_components.")
if K > 2:
    st.info(f"K = {K} components for data made of 2 populations: the likelihood is higher, but check the BIC chart "
            "before believing the extra groups.")
elif K == 2 and ari > 0.8:
    st.success(f"Two components recover the two process populations (ARI {ari:.2f}).")
# ---------------------------------------------------------------- probe die
st.markdown("**Live equation: Bayes' rule for one probe die (the E-step responsibility)**")
q1 = q2 = _ctl1
xv = q1.slider("Probe die vth (mV)", 410.0, 530.0, 465.0, step=0.5,
               help="Threshold voltage of a hypothetical die. Its responsibilities are computed with the parameters "
                    "of the current EM iteration.")
xl = q2.slider("Probe die log10 leakage", -1.8, 0.8, -0.7, step=0.01,
               help="Base-10 log of the leakage in nA (-1 = 0.1 nA, 0 = 1 nA).")
zp = (np.array([[xv, xl]]) - mu_s) / sd_s
ljp = log_joint(zp, w, S, M)[0]
gp = np.exp(ljp - logsumexp(ljp))
show = list(range(min(K, 4)))
num_sym = " + ".join(rf"{sym(f'n{j}', rf'\pi_{j + 1}\mathcal N_{j + 1}', j)}" for j in show) + (r" + \dots" if K > 4 else "")
num_val = " + ".join(rf"{val(np.exp(ljp[j]), '.3g', j)}" for j in show) + (r" + \dots" if K > 4 else "")
jb = kB
live_equation(
    symbolic=(rf"\gamma_k(x) = \frac{{\pi_k\,\mathcal N(x \mid \mu_k, \Sigma_k)}}{{\sum_j \pi_j\,\mathcal N(x \mid \mu_j, \Sigma_j)}},\qquad "
              rf"\gamma_{{B}}(x) = \frac{{{sym('nb', rf'\pi_{jb + 1}\mathcal N_{jb + 1}', jb)}}}{{{num_sym}}}"),
    substituted=(rf"\gamma_{{B}}(x) = \frac{{{val(np.exp(ljp[jb]), '.3g', jb)}}}{{{num_val}}}\quad"
                 r"\text{(densities on z-scores)}"),
    result=(rf"P(B \mid x) = \gamma_{{{jb + 1}}}(x) = {gp[jb]:.3f},\qquad "
            + ",\\ ".join(rf"\gamma_{{{j + 1}}} = {val(gp[j], '.3f', j)}" for j in range(K))),
    title=f"Probe die (vth {xv:.1f} mV, log10 ileak {xl:.2f}) at EM iteration {it}; B = component {jb + 1} (highest vth)",
)
param_legend([(rf"\pi_{j + 1},\ \gamma_{j + 1}",
               f"weight of component {j + 1} and the probe's responsibility for it (ellipse and bar of the same colour)",
               f"{w[j]:.3f},\\ {gp[j]:.3f}", j) for j in range(K)])
if gp.max() < 0.8:
    st.warning(f"The probe's largest responsibility is {gp.max():.2f}: it sits in the overlap. A hard label would hide "
               "this doubt; in a screen, such dies are retest candidates.")
elif gp[jb] >= t_rej:
    st.info(f"P(B | x) = {gp[jb]:.2f} >= {t_rej:.2f}: this die would be flagged as population B.")
else:
    st.success(f"P(B | x) = {gp[jb]:.2f} < {t_rej:.2f}: the die is kept as population A.")
# ---------------------------------------------------------------- main chart
use_style()
st.markdown("*In test terms: each dot is one die at its WS vth and leakage reading, coloured by the population EM "
            "thinks most likely made it (pale = doubtful); each ellipse encloses the typical 1 and 2 sd range of one "
            "population; the star is your probe die.*")
fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), gridspec_kw={"width_ratios": [1.7, 1, 0.8]})
ax = axes[0]
cols = np.array([PARAM_COLORS[j % 8] for j in hard])
ax.scatter(X[:, 0], X[:, 1], s=6, c=cols, alpha=np.clip(R.max(1) ** 3, 0.08, 0.8))
for j in range(K):
    vals_, vecs = np.linalg.eigh(Sraw[j])
    vals_ = np.maximum(vals_, 1e-12)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for ns, ls in [(1, "-"), (2, "--")]:
        ax.add_patch(Ellipse(Mraw[j], 2 * ns * np.sqrt(vals_[1]), 2 * ns * np.sqrt(vals_[0]), angle=ang, fill=False,
                             color=PARAM_COLORS[j % 8], lw=2.2, ls=ls))
    ax.plot(*Mraw[j], "X", color=PARAM_COLORS[j % 8], mec="k", ms=13)
ax.plot(xv, xl, "*", color="gold", mec="k", ms=20, zorder=5, label="probe die")
ax.set(xlabel="WS vth (mV)", ylabel="log10 leakage (nA)", xlim=(X[:, 0].min() - 5, X[:, 0].max() + 5),
       ylim=(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1),
       title=f"K = {K}, {cov_type}, iteration {it}: ellipses = 1 sd (solid) and 2 sd (dashed)")
ax.legend(loc="lower right", fontsize=8)
ax2 = axes[1]
ax2.plot(range(MAX_IT + 1), LL, "-", color="k", lw=1.2)
ax2.plot([it], [LL[it]], "o", color=PARAM_COLORS[1], ms=11, mec="k", label=f"iteration {it}: {LL[it]:.4f}")
ax2.set(xlabel="EM iteration", ylabel="mean log-likelihood", title="log-likelihood never decreases")
ax2.legend(fontsize=8)
ax3 = axes[2]
ax3.bar([f"{j + 1}" for j in range(K)], gp, color=[PARAM_COLORS[j % 8] for j in range(K)], edgecolor="k")
ax3.axhline(t_rej, color="grey", ls=":", label=f"reject threshold {t_rej:.2f}")
ax3.set(ylim=(0, 1.05), xlabel="component", ylabel=r"responsibility $\gamma_k$(probe)", title="probe die")
ax3.legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: x = WS vth (mV), y = log10 leakage; dot colour = most likely "
           "component, dot opacity = how sure (pale = responsibility near 0.5); ellipses = the 1 sd (solid) and 2 sd "
           "(dashed) contours of each fitted Gaussian, crosses = their means. Good: one ellipse hugging each cloud, "
           "with its tilt. Bad: circles cutting across a tilted cloud (spherical / diag), or tiny ellipses around a "
           "few dies (too many components). **Middle**: mean log-likelihood against EM iteration; the dot is the "
           "current step; it can only rise and flattens at convergence. **Right**: the probe die's responsibility "
           "for each component; the bars sum to 1.")
rej = pB >= t_rej
if K > 1:
    cap = float(rej[fail == 1].mean()) if fail.sum() else float("nan")
    st.info(f"Screen on this lot (for learning; tune it on another lot in practice): flag P(B|x) >= {t_rej:.2f} -> "
            f"{int(rej.sum())} dies flagged, capture {cap:.2f} of {int(fail.sum())} FT fails, "
            f"overkill {int((rej & (fail == 0)).sum())}, escapes {int((~rej & (fail == 1)).sum())}.")
# ---------------------------------------------------------------- BIC / AIC
st.subheader("How many components? BIC and AIC")
IC = info_criteria(int(n), float(frac_b), float(shift), int(seed))
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 3.8))
for j, (ct, arr) in enumerate(IC.items()):
    lw = 2.6 if ct == cov_type else 1.0
    axes2[0].plot(arr[:, 0], arr[:, 1], "o-", lw=lw, color=PARAM_COLORS[(j + 4) % 8], label=ct)
    axes2[1].plot(arr[:, 0], arr[:, 2], "s-", lw=lw, color=PARAM_COLORS[(j + 4) % 8], label=ct)
axes2[0].plot([K], [IC[cov_type][K - 1, 1]], "o", color=PARAM_COLORS[1], ms=12, mec="k", label="your K")
axes2[1].plot([K], [IC[cov_type][K - 1, 2]], "o", color=PARAM_COLORS[1], ms=12, mec="k", label="your K")
axes2[0].set(xlabel="n_components K", ylabel="BIC", title="BIC (lower is better)")
axes2[1].set(xlabel="n_components K", ylabel="AIC", title="AIC (lower is better)")
axes2[0].legend(fontsize=8)
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read these charts: one line per covariance type (yours is thicker); x = number of components, "
           "y = BIC (left) or AIC (right) of the sklearn fit on z-scores. The lowest point is the preferred model. "
           "BIC penalises parameters by log(n) and so prefers fewer components than AIC. Good: a clear minimum at "
           "a K that matches a physical factor. Bad: a flat curve (the data cannot tell).")
best_ct = min(IC, key=lambda c: IC[c][:, 1].min())
best_k = int(IC[best_ct][np.argmin(IC[best_ct][:, 1]), 0])
st.info(f"BIC prefers covariance_type = {best_ct} with K = {best_k}. A difference of 10 in BIC is strong evidence "
        rf"(Bayes factor about $e^{{5}} \approx 150$; {CITE_NIST}).")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m19 Gaussian mixtures & EM", [
        {"concept": r"Mixture density $p(x) = \sum_k \pi_k \mathcal N(x \mid \mu_k, \Sigma_k)$",
         "formula": r"p(x) = \sum_k \pi_k\,\mathcal N(x \mid \mu_k, \Sigma_k)",
         "ds_role": "Density estimation",
         "ds_detail": "A flexible likelihood for any reading; the same density gives anomaly scores (m25), "
                      "synthetic data (`sample`) and the class densities of m12 QDA when labels are known.",
         "elec": "Model a bimodal parametric distribution",
         "elec_detail": "Data: one WS/FT parametric pair per die. Decision: one or two populations, and their "
                        "means / spreads in mV. Pitfall: a skewed (log-normal) leakage needs a log transform, "
                        "otherwise the GMM invents extra components."},
        {"concept": r"Responsibility $\gamma_{ik}$ (E-step, Bayes' rule)",
         "formula": r"\gamma_{ik} = \frac{\pi_k \mathcal N(x_i \mid \mu_k, \Sigma_k)}{\sum_j \pi_j \mathcal N(x_i \mid \mu_j, \Sigma_j)}",
         "ds_role": "Soft clustering / posterior probability",
         "ds_detail": "Gives each record a probability of membership instead of a hard label; the same posterior "
                      "drives HMM state estimates (m30) and the latent codes of a VAE (m36).",
         "elec": "Probability-of-membership screening",
         "elec_detail": "Data: WS readings of a lot mixing two process populations. Decision: reject or retest dies "
                        "with P(bad population | x) above a cost-based threshold. Pitfall: tuning the threshold on the "
                        "lot you report."},
        {"concept": r"EM = coordinate ascent on the ELBO",
         "formula": r"\log p(x) = \mathcal L(q, \theta) + \mathrm{KL}(q \Vert p(z \mid x))",
         "ds_role": "Latent-variable model fitting",
         "ds_detail": "The general recipe for missing labels or missing data; reused by HMM Baum-Welch (m30), "
                      "factor analysis and variational inference (m36 VAE).",
         "elec": "Separate a tester-site offset from silicon variation",
         "elec_detail": "Data: FT readings where the site id was lost or mislogged. Decision: estimate the offset "
                        "and the share of dies per site. Pitfall: label switching: name components by their means."},
        {"concept": r"BIC $= -2\hat\ell + p\log n$",
         "formula": r"\mathrm{BIC} = -2\hat\ell + p\log n",
         "ds_role": "Model selection by an information criterion",
         "ds_detail": "Trades fit against the number of parameters; also used for ARIMA orders (m28) and in m45.",
         "elec": "Is a second process population really there?",
         "elec_detail": "Data: one lot's parametrics. Decision: report a second population only if BIC drops clearly "
                        "and the component matches the split table. Pitfall: wafer-to-wafer correlation makes BIC "
                        "over-reward components."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet, take 1-5 parametric columns that look bimodal; log-transform leakage-type tests; "
        "drop gross outliers and NaN; standardise.\n"
        "2. Loop `GaussianMixture(K, covariance_type=ct, n_init=5, random_state=0)` over K = 1-6 and the four "
        "covariance types; pick the lowest BIC.\n"
        "3. Name components by their means; cross-tabulate the hard labels against lot, wafer, site and split.\n"
        "4. For screening, set the threshold on $P(B \\mid x)$ from costs on one lot and report capture, overkill and "
        "escapes on another.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- The populations are not elliptical (rings, bananas, long tails): use DBSCAN (m21) or transform first.\n"
        "- Many tests and few dies: full covariances are not estimable; use diag / tied or PCA first (m22).\n"
        "- You already know the population labels: fit QDA / LDA (m12) directly.\n"
        "- You only need a hard grouping of round clusters: k-means (m18) is faster.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Speech recognition**: GMMs of acoustic features per phoneme (before deep learning).\n"
        "- **Astronomy**: separating star populations in colour-magnitude diagrams.\n"
        "- **Finance**: regime models of returns (a calm and a volatile component, PSDS p.331).")
st.subheader("Key takeaways")
st.markdown(
    r"- A GMM models the dies as $K$ hidden Gaussian populations with weights, means and covariances.\n"
    r"- EM: E-step responsibilities by Bayes' rule, M-step weighted means / covariances and $\pi_k = N_k/n$; "
    "it is coordinate ascent on the ELBO, so the log-likelihood never decreases (local maximum only).\n"
    r"- k-means is the limit with equal spherical variances $\sigma^2 \to 0$.\n"
    "- Choose K and covariance_type by BIC (lower is better); name components by their means.\n"
    "- The responsibilities are a probability-of-membership screening score.")
st.markdown("**Key formula**")
st.latex(r"\gamma_{ik} = \frac{\pi_k\,\mathcal N(x_i \mid \mu_k, \Sigma_k)}{\sum_j \pi_j\,\mathcal N(x_i \mid \mu_j, \Sigma_j)},"
         r"\quad \mu_k = \frac{\sum_i \gamma_{ik} x_i}{N_k},\quad \Sigma_k = \frac{\sum_i \gamma_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top}{N_k},"
         r"\quad \pi_k = \frac{N_k}{n},\quad \mathrm{BIC} = -2\hat\ell + p\log n")
st.markdown(
    r"- $\gamma_{ik}$: probability that die $i$ came from component $k$; $N_k = \sum_i \gamma_{ik}$: effective dies "
    r"in component $k$; $\pi_k$, $\mu_k$, $\Sigma_k$: weight, mean, covariance.\n"
    r"- $\hat\ell$: maximised log-likelihood; $p$: number of free parameters; $n$: number of dies.")
st.caption(f"References: {CITE_MIX}; {CITE_BIC}; {CITE_NIST}.")
st.markdown("**Go deeper:** `modules/b3_unsupervised/m19_gmm_em/lesson.ipynb`")
module_nav("m19_gmm_em")
