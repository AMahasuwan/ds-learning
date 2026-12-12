"""m24 t-SNE / UMAP: perplexity / learning-rate / iteration sliders on cached embeddings, live neighbour affinities of a probe die."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import die_param_population  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import assignment_panel, demo_block, module_nav  # noqa: E402
use_style()
GROUP_NAMES = {0: "main", 1: "site offset", 2: "process skew", 3: "excursion"}
GROUP_COLORS = [PARAM_COLORS[7], PARAM_COLORS[0], PARAM_COLORS[2], PARAM_COLORS[1]]
st.title("m24 t-SNE / UMAP explorer")
assignment_panel("m24_tsne_umap")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**t-SNE** draws a 2-D map of dies so that dies that are **neighbours in the space of all their WS tests** "
        "(here 12 tests) stay neighbours on the map. For every die it turns distances into neighbour probabilities "
        r"$p_{j\mid i}$ with a Gaussian whose width $\sigma_i$ is tuned so that each die 'listens to' about "
        r"**perplexity** neighbours; on the map it uses a heavy-tailed Student-t similarity $q_{ij}$; it moves the map "
        r"points by gradient descent until the two agree, i.e. it minimises the KL divergence $\mathrm{KL}(P\Vert Q)$ "
        "(m06). **UMAP** does the same with a fuzzy k-nearest-neighbour graph and is faster.\n\n"
        "**Analogy:** a wedding seating plan. Friends sit at the same table, families at neighbouring tables, but the "
        "plan says nothing about how far apart two tables are in real life, and a table of close friends takes as "
        "much room as a table of acquaintances. **Island sizes and gaps on the map are not meaningful; neighbours are.**\n\n"
        "**The data here.** `die_param_population`: 250 dies, 12 standardised WS tests, with four hidden "
        "sub-populations (main, a tester-site offset, a process skew, a small excursion). The map never sees the "
        "group label; colour by it to check what the map found.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Start at the defaults (perplexity 30, learning rate 200, 750 iterations) -> four islands, coloured by the "
        "hidden group -> t-SNE has found the sub-populations from the 12 tests alone.\n"
        "2. Set perplexity to 5 -> the main population breaks into many small clumps -> each die now listens to only "
        "5 neighbours, so noise in small neighbourhoods becomes 'structure'. The warning box explains it.\n"
        "3. Set perplexity to 50 -> fewer, rounder islands, more global layout; the probe die's neighbour list in "
        "the bar chart becomes flatter (more neighbours share the probability).\n"
        "4. Set the learning rate to 10 and the iterations to 250 -> the map is a compressed ball and the KL curve is "
        "still falling -> not converged. Set the learning rate to 1000 -> it still converges here (small n), but "
        "watch the KL curve for jumps.\n"
        "5. Move the **probe die** slider -> the live equation shows its $\\sigma_i$, its entropy and perplexity, and "
        "the $p_{j\\mid i}$ of its nearest neighbour; the neighbours are circled on the map with size proportional to "
        "$p_{j\\mid i}$. Pick a die of the small excursion group and compare its $\\sigma_i$ with a main-group die.\n"
        "6. Change the **seed** -> a different picture (rotated, islands moved) but the same trustworthiness and the "
        "same islands -> judge maps by seed-stable structure, never by one picture.\n"
        "7. Tick **Show UMAP** (first run about 10 s) and vary n_neighbors and min_dist.")
_chart1, _ctl1, _notes1 = demo_block("24_tsne_umap_1")
c1 = c2 = c3 = _ctl1
perp = c1.slider("perplexity (effective number of neighbours)", 5, 50, 30, step=5,
                 help="How many neighbours each die 'listens to' when its Gaussian width sigma_i is set. Small (5) = "
                      "very local, can invent clumps from noise; large (50) = more global structure, rounder islands. "
                      "30 is the usual default; always try two or three values.")
lr = c1.select_slider("learning rate $\\eta$", options=[10, 25, 50, 100, 200, 400, 700, 1000], value=200,
                      help="Step size of the gradient descent on the map points. Too small: the map stays a "
                           "compressed ball within the iteration budget. Too large: points overshoot. sklearn's "
                           "'auto' = max(n/48, 50); 200 is a safe value for a few hundred dies.")
n_iter = c2.select_slider("iterations", options=[250, 500, 750, 1000, 1500], value=750,
                          help="Number of optimisation steps; the first 250 use early exaggeration (attraction x12). "
                               "Check that the KL curve has flattened; 1000 is sklearn's default.")
seed = c2.slider("seed (random start)", 0, 4, 0,
                 help="The starting positions of the map points. t-SNE is non-convex: each seed gives a different "
                      "picture. Real structure appears with every seed.")
colour_by = c3.selectbox("colour the map by", ["hidden group (truth)", "lot", "vref_mv", "vth_mv", "thd_dbc"],
                         help="t-SNE never sees these columns. Colouring afterwards tests which explanation fits the "
                              "islands: here the hidden group does, the lot does not.")
n = 250
probe = c3.slider("probe die (index)", 0, n - 1, 3,
                  help="The die whose neighbour probabilities p_{j|i} are shown live: its Gaussian width sigma_i, its "
                       "entropy and perplexity, and its nearest neighbours on the map.")
@st.cache_data(show_spinner=False)
def load(n_: int):
    df_ = die_param_population(n_, seed=1)
    X_ = StandardScaler().fit_transform(df_[df_.attrs["tests"]])
    return df_, X_
@st.cache_data(show_spinner=False)
def affinities(n_: int, perplexity: float):
    _, X_ = load(n_)
    D2 = squareform(pdist(X_, "sqeuclidean"))
    Pc = np.zeros_like(D2)
    beta = np.ones(len(D2))
    target = np.log(perplexity)
    for i in range(len(D2)):
        d = np.delete(D2[i], i)
        lo, hi, b = -np.inf, np.inf, 1.0
        for _ in range(100):
            wv = np.exp(-(d - d.min()) * b)
            p = wv / wv.sum()
            H = -(p * np.log(np.maximum(p, 1e-300))).sum()
            if abs(H - target) < 1e-5:
                break
            if H > target:
                lo = b
                b = b * 2 if hi == np.inf else 0.5 * (b + hi)
            else:
                hi = b
                b = b / 2 if lo == -np.inf else 0.5 * (b + lo)
        Pc[i, np.arange(len(D2)) != i] = p
        beta[i] = b
    return D2, Pc, (Pc + Pc.T) / (2 * len(D2)), beta
def kl_grad(Y, P):
    W = 1.0 / (1.0 + squareform(pdist(Y, "sqeuclidean")))
    np.fill_diagonal(W, 0.0)
    Q = W / W.sum()
    M = (P - Q) * W
    return 4.0 * (np.diag(M.sum(1)) - M) @ Y, Q, W
@st.cache_data(show_spinner=False)
def run_tsne(n_: int, perplexity: float, lr_: float, iters: int, seed_: int):
    _, _, P, _ = affinities(n_, perplexity)
    Y = np.random.default_rng(seed_).normal(0, 1e-4, (n_, 2))
    upd, gains, hist = np.zeros_like(Y), np.ones_like(Y), []
    for it in range(iters):
        early = it < 250
        G, Q, _ = kl_grad(Y, P * 12.0 if early else P)
        gains = np.where(upd * G > 0, gains * 0.8, gains + 0.2).clip(0.01)
        upd = (0.5 if early else 0.8) * upd - lr_ * gains * G
        Y = Y + upd
        if it % 25 == 0 or it == iters - 1:
            _, Qn, _ = kl_grad(Y, P)
            off = P > 0
            hist.append((it, float(np.sum(P[off] * np.log(P[off] / np.maximum(Qn[off], 1e-300))))))
    return Y, np.array(hist)
@st.cache_data(show_spinner=False)
def run_umap(n_: int, nn_: int, md_: float, seed_: int):
    import umap
    _, X_ = load(n_)
    return umap.UMAP(n_neighbors=nn_, min_dist=md_, random_state=seed_).fit_transform(X_)
df, X = load(n)
grp = df["group"].to_numpy()
D2, Pc, P, beta = affinities(n, float(perp))
Y, hist = run_tsne(n, float(perp), float(lr), int(n_iter), int(seed))
_, Q, W = kl_grad(Y, P)
kl_final = float(hist[-1, 1])
tw = trustworthiness(X, Y, n_neighbors=10)
tw_pca = trustworthiness(X, PCA(2).fit_transform(X), n_neighbors=10)
nn_map = np.argsort(squareform(pdist(Y)), axis=1)[:, 1:11]
share = float((grp[nn_map] == grp[:, None]).mean())
spread = float(np.sqrt(((Y - Y.mean(0)) ** 2).sum(1)).mean())
m1, m2, m3, m4 = st.columns(4)
m1.metric("final KL(P||Q)", f"{kl_final:.3f}")
m2.metric("trustworthiness (k=10)", f"{tw:.3f}", delta=f"{tw - tw_pca:+.3f} vs PCA")
m3.metric("map neighbours from own hidden group", f"{share:.2f}")
m4.metric("map spread (mean radius)", f"{spread:.1f}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        r"- **KL(P||Q)**: the objective after the last iteration (nats). Compare it only between runs with the **same** "
        "perplexity; a different perplexity is a different $P$.\n"
        "- **trustworthiness**: share of each die's 10 map neighbours that are true neighbours in the 12-test space "
        "(1 = no false neighbours); the delta compares with a 2-D PCA projection.\n"
        "- **own-group share**: of each die's 10 map neighbours, the share from its own hidden group (the ceiling in "
        "12-D is about 0.86).\n"
        "- **map spread**: average distance of the map points from their centre. Below about 2 the map is still a "
        "compressed ball (not converged).")
if perp <= 10:
    st.warning(f"Perplexity {perp}: each die listens to only about {perp} neighbours, so small random clumps of the "
               "main population look like islands. Rerun with perplexity 30 and another seed before trusting any "
               "small island.")
if spread < 2.0 or (len(hist) > 3 and hist[-3, 1] - hist[-1, 1] > 0.02):
    st.warning(f"Not converged: the map spread is {spread:.1f} and the KL is still falling at the last iterations. "
               "Raise the learning rate or the number of iterations.")
elif tw > tw_pca + 0.05:
    st.success(f"Trustworthiness {tw:.3f} vs {tw_pca:.3f} for PCA: the map keeps the neighbourhoods much better than a "
               "linear projection. Now colour it by candidate explanations and confirm each island in real units.")
else:
    st.info(f"Trustworthiness {tw:.3f} is close to PCA's {tw_pca:.3f}: the map adds little over a linear projection here.")
# ---------------------------------------------------------------- live equation for the probe die
i = int(probe)
row = Pc[i]
order = np.argsort(-row)
j1 = int(order[0])
sig_i = float(np.sqrt(1 / (2 * beta[i])))
p_nz = row[row > 0]
H_bits = float(-(p_nz * np.log2(p_nz)).sum())
qrow = W[i] / W[i].sum()
st.markdown(r"**Live equation: the neighbour probabilities of the probe die**")
live_equation(
    rf"p_{{j\mid i}} = \frac{{\exp(-{sym('d', 'd_{ij}^2', 0)}\,/\,2{sym('s', r'\sigma_i', 1)}^2)}}{{\sum_{{k\neq i}}\exp(-d_{{ik}}^2/2\sigma_i^2)}},"
    rf"\qquad \mathrm{{Perp}}_i = 2^{{{sym('H', 'H_i', 2)}}},\ {sym('H', 'H_i', 2)} = -\sum_j p_{{j\mid i}}\log_2 p_{{j\mid i}}",
    rf"p_{{{j1}\mid {i}}} = \frac{{\exp(-{val(D2[i, j1], '.3f', 0)}\,/\,2\cdot{val(sig_i, '.3f', 1)}^2)}}{{\sum_k \cdots}}"
    rf" = {val(row[j1], '.4f', 3)},\qquad \mathrm{{Perp}}_{{{i}}} = 2^{{{val(H_bits, '.3f', 2)}}} = {2 ** H_bits:.2f}",
    result=rf"\text{{target perplexity}} = {perp}\ \checkmark,\qquad q_{{{j1}\mid {i}}}\ \text{{on the map}} = {val(qrow[j1], '.4f', 4)}",
    title=f"Probe die {i} (hidden group: {GROUP_NAMES[int(grp[i])]}), nearest neighbour die {j1}")
param_legend([
    ("d_{ij}^2", "squared distance in the 12 standardised tests, probe -> its nearest neighbour", f"{D2[i, j1]:.3f}", 0),
    (r"\sigma_i", "Gaussian width found by the binary search so that the perplexity hits the target", f"{sig_i:.3f}", 1),
    ("H_i", "entropy of the probe's neighbour distribution (bits)", f"{H_bits:.3f}", 2),
    (r"p_{j\mid i}", "probability that the probe picks this die as its neighbour (12-D)", f"{row[j1]:.4f}", 3),
    (r"q_{j\mid i}", "the same on the map, Student-t kernel normalised over the probe's row", f"{qrow[j1]:.4f}", 4),
])
st.info(f"Die {i} has sigma_i = {sig_i:.3f} (median over all dies {np.median(np.sqrt(1 / (2 * beta))):.3f}). "
        + ("A larger sigma means it sits in a sparser region: t-SNE widens its Gaussian to still find "
           f"about {perp} neighbours, which is why sparse groups do not look sparse on the map."
           if sig_i > np.median(np.sqrt(1 / (2 * beta))) else
           "A smaller sigma means a dense region: the Gaussian is narrowed to keep only about "
           f"{perp} effective neighbours."))
# ---------------------------------------------------------------- main charts
st.markdown("*In test terms: each dot is one die placed so that dies with similar readings on all 12 WS tests sit "
            "together; the gold star is the probe die and the circles are its strongest 12-D neighbours (bigger = "
            "larger $p_{j\\mid i}$). An island is a candidate sub-population; its size and its distance to other "
            "islands are not measurements.*")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
if colour_by == "hidden group (truth)":
    for k in range(4):
        m = grp == k
        ax.scatter(Y[m, 0], Y[m, 1], s=14, color=GROUP_COLORS[k], label=f"{GROUP_NAMES[k]} ({int(m.sum())})")
    ax.legend(fontsize=8, loc="best")
elif colour_by == "lot":
    for k, lot in enumerate("ABC"):
        m = (df["lot"] == lot).to_numpy()
        ax.scatter(Y[m, 0], Y[m, 1], s=14, color=PARAM_COLORS[k], label=f"lot {lot}")
    ax.legend(fontsize=8)
else:
    sc = ax.scatter(Y[:, 0], Y[:, 1], s=14, c=df[colour_by], cmap="viridis")
    plt.colorbar(sc, ax=ax, label=colour_by)
top = order[:10]
ax.scatter(Y[top, 0], Y[top, 1], s=40 + 2500 * row[top], facecolors="none", edgecolors=PARAM_COLORS[3], lw=1.6,
           label=r"top-10 $p_{j|i}$")
ax.scatter(Y[i, 0], Y[i, 1], marker="*", s=320, color=PARAM_COLORS[6], edgecolors="k", zorder=5)
ax.set(title=f"t-SNE map (perplexity {perp}, lr {lr}, {n_iter} it., seed {seed})", xticks=[], yticks=[])
ax = axes[1]
k_show = 15
jj = order[:k_show]
xpos = np.arange(k_show)
ax.bar(xpos - 0.2, row[jj], width=0.4, color=PARAM_COLORS[3], label=r"$p_{j\mid i}$ (12-D Gaussian)")
ax.bar(xpos + 0.2, qrow[jj], width=0.4, color=PARAM_COLORS[4], label=r"$q_{j\mid i}$ (map, Student-t)")
ax.set_xticks(xpos, [str(int(j)) for j in jj], rotation=90, fontsize=7)
ax.set(title=f"Probe die {i}: its 15 strongest 12-D neighbours", xlabel="neighbour die index (sorted by p)",
       ylabel="probability")
ax.legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: the t-SNE map. Axes have no units (they are not tests). Colours are "
           "the column chosen above; the gold star is the probe die, the vermillion-purple circles its 10 strongest "
           r"neighbours in 12-D, circle size $\propto p_{j\mid i}$. Good: the circles sit next to the star (the map kept "
           "its neighbourhood). Bad: circles scattered across the map (false neighbours, low trustworthiness). "
           r"**Right**: for the 15 dies with the largest $p_{j\mid i}$, the purple bar is the 12-D probability and the "
           r"orange bar the map probability $q_{j\mid i}$. When the optimisation has converged the orange bars follow "
           "the purple ones; where orange is much lower, the map has pushed a true neighbour away (KL penalises this "
           "most).")
fig2, ax2 = plt.subplots(figsize=(7, 3))
ax2.plot(hist[:, 0], hist[:, 1], color=PARAM_COLORS[0])
ax2.axvline(250, ls="--", color="grey")
ax2.text(255, hist[:, 1].max() * 0.95, "end of early exaggeration", fontsize=8)
ax2.set(title="KL(P||Q) during the optimisation", xlabel="iteration", ylabel="KL (nats)")
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read this chart: the objective measured with the true P every 25 iterations. During early "
           "exaggeration (left of the dashed line) the map is shaped by boosted attraction, so KL may rise; after it "
           "KL should fall and flatten. Still falling at the end = add iterations or a larger learning rate.")
# ---------------------------------------------------------------- confirm in real units
st.subheader("Confirm the islands in real units (never on the map)")
tests = df.attrs["tests"]
med = df.groupby("group")[tests].median().T
med.columns = [GROUP_NAMES[k] for k in med.columns]
st.dataframe(med.round(2), width="stretch")
st.caption("How to read this table: the median of every WS test (original units) per hidden group. In a real lot "
           "you would use the islands you marked on the map instead of the hidden group. A sub-population is "
           "confirmed when its dies differ in some tests by a physically meaningful amount (e.g. +2 mV vref on one "
           "tester site), not because its island looks far away.")
# ---------------------------------------------------------------- UMAP
st.subheader("UMAP (optional)")
try:
    import importlib.util
    have_umap = importlib.util.find_spec("umap") is not None
except Exception:
    have_umap = False
_chart2, _ctl2, _notes2 = demo_block("24_tsne_umap_2")
show_umap = _ctl2.checkbox("Show UMAP (first run about 10 s, then cached)", value=False, disabled=not have_umap,
                        help="UMAP builds a fuzzy k-nearest-neighbour graph and lays it out; requires the package "
                             "umap-learn. The first call compiles its code (numba), later calls are cached.")
if not have_umap:
    st.info("umap-learn is not installed in this environment (pip install umap-learn); the t-SNE part works without it.")
if show_umap:
    u1, u2 = st.columns(2)
    nn_u = u1.slider("n_neighbors (k)", 5, 50, 15, step=5,
                     help="Size of each die's neighbourhood in the graph (the analogue of perplexity). Small = local "
                          "detail, can split a population; large = global layout. 15 is the default.")
    md_u = u2.slider("min_dist", 0.0, 1.0, 0.1, step=0.05,
                     help="How tightly dies may be packed on the map. 0 = dense clumps (useful before clustering); "
                          "0.5-1 = even spread (useful to see gradients). Default 0.1.")
    Zu = run_umap(n, int(nn_u), float(md_u), int(seed))
    from scipy.optimize import curve_fit
    rr = np.linspace(0, 3, 300)
    tgt = np.where(rr < md_u, 1.0, np.exp(-(rr - md_u)))
    (a_u, b_u), _ = curve_fit(lambda r, a, b: 1.0 / (1.0 + a * r ** (2 * b)), rr, tgt, p0=(1.5, 0.9), maxfev=5000)
    live_equation(
        rf"w_{{ij}} = \left(1 + {sym('a', 'a', 0)}\,\lVert y_i - y_j\rVert^{{2{sym('b', 'b', 1)}}}\right)^{{-1}}",
        rf"w_{{ij}} = \left(1 + {val(a_u, '.3f', 0)}\,\lVert y_i - y_j\rVert^{{2\cdot{val(b_u, '.3f', 1)}}}\right)^{{-1}}",
        result=rf"\text{{fitted from min\_dist}} = {md_u:.2f}",
        title="UMAP low-dimensional membership curve")
    fig3, ax3 = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in range(4):
        m = grp == k
        ax3[0].scatter(Zu[m, 0], Zu[m, 1], s=12, color=GROUP_COLORS[k], label=GROUP_NAMES[k])
    ax3[0].set(title=f"UMAP (n_neighbors {nn_u}, min_dist {md_u:.2f})", xticks=[], yticks=[])
    ax3[0].legend(fontsize=8)
    ax3[1].plot(rr, tgt, color="grey", ls="--", label="target: 1 up to min_dist, then exp decay")
    ax3[1].plot(rr, 1 / (1 + a_u * rr ** (2 * b_u)), color=PARAM_COLORS[0], label="fitted $(1 + a r^{2b})^{-1}$")
    ax3[1].set(title="low-D membership vs map distance", xlabel="map distance r", ylabel="membership w")
    ax3[1].legend(fontsize=8)
    plt.tight_layout()
    _chart2.pyplot(fig3)
    plt.close(fig3)
    _notes2.caption("How to read these charts. **Left**: the UMAP map coloured by the hidden group; compare it with the "
               "t-SNE map: the same islands should appear. **Right**: how strongly two map points are 'connected' as a "
               "function of their map distance; min_dist sets the flat top, so larger min_dist spreads the dies out.")
    st.info(f"UMAP trustworthiness (k=10): {trustworthiness(X, Zu, n_neighbors=10):.3f} vs t-SNE {tw:.3f}.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m24 t-SNE / UMAP", [
        {"concept": r"Gaussian affinities $p_{j|i}$ with perplexity",
         "formula": r"\mathrm{Perp}_i = 2^{-\sum_j p_{j|i}\log_2 p_{j|i}}",
         "ds_role": "Exploratory data analysis in many dimensions",
         "ds_detail": "Looks at the neighbourhood structure of all features at once before any model is fitted; the "
                      "same neighbour idea as kNN (m13), with a density-adaptive width.",
         "elec": "Spot hidden sub-populations in a lot",
         "elec_detail": "Data: one row per die, 10-50 standardised WS parametrics. Decision: is the lot one "
                        "population or a mix (tester site, probe card, process skew)? Pitfall: perplexity too small "
                        "invents islands from noise."},
        {"concept": r"KL objective and its gradient",
         "formula": r"\frac{\partial C}{\partial y_i} = 4\sum_j (p_{ij}-q_{ij})(1+\lVert y_i-y_j\rVert^2)^{-1}(y_i-y_j)",
         "ds_role": "Model fitting (optimisation)",
         "ds_detail": "KL divergence (m06) minimised by gradient descent with momentum (m05); the same pattern as "
                      "every neural network of Block 5.",
         "elec": "Check that the map has converged",
         "elec_detail": "Data: the KL curve and the map spread. Decision: accept the map or add iterations. "
                        "Pitfall: comparing KL values across perplexities."},
        {"concept": "Neighbours kept, distances not kept",
         "formula": r"T(k) = 1 - \frac{2}{nk(2n-3k-1)}\sum_i\sum_{j\in U_k(i)}(r(i,j)-k)",
         "ds_role": "Dimensionality reduction for visualisation",
         "ds_detail": "Trustworthiness measures false neighbours; complements PCA (m22) which keeps large distances.",
         "elec": "Before formal clustering",
         "elec_detail": "Data: the map plus the original tests. Decision: which candidate groups to test with "
                        "k-means / GMM / DBSCAN (m18-m21) in the test space. Pitfall: clustering the map coordinates "
                        "or reading island sizes and gaps."},
        {"concept": "UMAP fuzzy graph and transform",
         "formula": r"v_{j|i} = \exp\!\left(-\frac{\max(0, d_{ij}-\rho_i)}{\sigma_i}\right)",
         "ds_role": "Representation for monitoring",
         "ds_detail": "UMAP can place new points on an existing map (transform), so it can be used as a fixed "
                      "low-dimensional view; t-SNE cannot.",
         "elec": "Watch new lots against a reference map",
         "elec_detail": "Data: a reference lot embedding and new lots. Decision: does a new lot land in a region "
                        "not seen before (a new population)? Pitfall: the transform is approximate; confirm in real "
                        "units."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet (one row per die) take the WS parametric columns of one lot; drop hard fails and "
        "tests with many NaN; log10 the leakage/current tests; standardise (or robust-scale) every test.\n"
        "2. Optional: PCA to 30-50 components if you have hundreds of tests.\n"
        "3. `TSNE(perplexity=30, init='pca', random_state=0).fit_transform(X)`; repeat with perplexity 5 and 50 and "
        "with two seeds. With umap-learn: `umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0)`.\n"
        "4. Colour the map by lot, wafer, site, probe card, x/y radius, FT bin and single tests; islands that are "
        "stable over seeds and explained by one of those columns are real.\n"
        "5. Confirm each island with medians in real units and with a formal clustering (m18-m21).")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- To measure how different two groups are, or how big a group is: use the original units (or Mahalanobis, m25).\n"
        "- To screen new dies with a rule: t-SNE has no transform; build the rule in the test space.\n"
        "- As input to clustering: cluster in the test space instead.\n"
        "- With only 2-3 tests: just plot them (scatter matrix); PCA (m22) for a linear view.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Single-cell biology**: t-SNE / UMAP of gene-expression profiles to find cell types (the field that made "
        "them popular).\n"
        "- **Natural language processing**: maps of word or document embeddings.\n"
        "- **Industrial monitoring**: maps of multi-sensor machine states to spot operating regimes.")
st.subheader("Key takeaways")
st.markdown(
    r"- t-SNE: Gaussian $p_{j\mid i}$ with $\sigma_i$ from perplexity, symmetric $p_{ij}$, Student-t $q_{ij}$, minimise "
    r"$\mathrm{KL}(P\Vert Q)$.\n"
    "- Perplexity = effective number of neighbours; try several values and seeds.\n"
    "- Neighbours are preserved; island sizes, gaps and densities are not.\n"
    "- No out-of-sample transform for t-SNE (UMAP has one); standardise tests first.\n"
    "- Use the map to find candidate sub-populations, then confirm them in real units and with formal clustering.")
st.markdown("**Key formula**")
st.latex(r"p_{j\mid i} = \frac{e^{-d_{ij}^2/2\sigma_i^2}}{\sum_{k\ne i}e^{-d_{ik}^2/2\sigma_i^2}},\quad "
         r"q_{ij} = \frac{(1+\lVert y_i-y_j\rVert^2)^{-1}}{\sum_{k\ne l}(1+\lVert y_k-y_l\rVert^2)^{-1}},\quad "
         r"C = \sum_{i\ne j}p_{ij}\log\frac{p_{ij}}{q_{ij}}")
st.markdown(
    r"- $d_{ij}$: distance between dies $i$ and $j$ in the standardised tests; $\sigma_i$: Gaussian width of die $i$, "
    r"set so that $2^{H_i}$ equals the perplexity.\n"
    r"- $p_{ij} = (p_{j\mid i} + p_{i\mid j})/2n$: symmetric neighbour probability; $y_i$: map position of die $i$; "
    r"$q_{ij}$: map neighbour probability.\n"
    r"- $C$: the KL divergence minimised by gradient descent.")
module_nav("m24_tsne_umap")
