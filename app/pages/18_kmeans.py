"""m18 k-means: k / init / iteration-stepper sliders, Voronoi cells, centroid movement, live SSE and probe-die silhouette."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.metrics import adjusted_rand_score, silhouette_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import site_clusters  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
CITE_KM = "PSDS › Ch. 7 Unsupervised Learning › K-Means Clustering › p.312; › K-Means Algorithm › p.316"
CITE_K = "PSDS › Ch. 7 › Model-Based Clustering / Selecting the Number of Clusters › p.333-334"
FEATS = ["vos_uv", "idd_ma"]
MAX_STEP = 20
page_header("m18_kmeans", "m18 k-means explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        r"**k-means** splits dies into $k$ groups **without any label**. It keeps $k$ centre points (centroids "
        r"$\mu_1, \dots, \mu_k$) and repeats two steps: **assign** every die to its nearest centroid, then **update** "
        r"every centroid to the mean of its dies. Each step can only lower the within-cluster sum of squares "
        r"$J = \sum_i \lVert x_i - \mu_{c(i)}\rVert^2$, so the centroids settle after a few iterations. The region "
        r"closer to $\mu_j$ than to any other centroid is the **Voronoi cell** of cluster $j$; its borders are straight "
        "lines.\n\n"
        "**Analogy:** $k$ canteens on a factory campus. Every worker eats at the nearest canteen; then each canteen "
        "moves to the middle of its regular customers; repeat until nobody changes canteen. The canteens end up at "
        "the centres of the natural groups of buildings.\n\n"
        "**The data here.** `site_clusters`: FT offset voltage `vos` (µV) and supply current `idd` (mA) of dies "
        "tested on a multi-site tester; each site adds a small offset to both readings. k-means does not see the "
        "site; the page only uses it to judge the result (adjusted Rand index, ARI).")
    st.caption(f"Reference: {CITE_KM}.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Start at the defaults ($k$ = 4, k-means++, final iteration) -> four coloured Voronoi cells, one per "
        "tester site, ARI near 1 -> because the four site offsets form four round, equal-size clouds.\n"
        "2. Set the **iteration** slider to 0 and step it up one by one -> the black crosses (centroids) walk along "
        "their trails and the SSE curve falls at every step -> the assign / update steps never raise $J$.\n"
        "3. Switch **init** to *random* and try a few seeds at iteration 0 -> sometimes two centroids start in the "
        "same cloud; with some seeds the final SSE is higher (a local minimum) -> why k-means++ and `n_init` exist.\n"
        "4. Untick **standardise** -> the cells become thin vertical strips -> vos in µV has a variance about "
        "100 000 times that of idd in mA, so distance only sees vos.\n"
        "5. Move the **probe die** sliders -> the live equation lists its squared distance to each centroid and its "
        r"silhouette $s = (b-a)/\max(a, b)$ -> near a border $s$ drops toward 0.\n"
        "6. Lower **site separation** to 0.3 -> the elbow disappears and the best silhouette falls below 0.3 -> the "
        "honest answer is then 'no clear groups'.")
_chart1, _ctl1, _notes1 = demo_block("18_kmeans_1")
c1 = c2 = c3 = _ctl1
k = c1.slider("number of clusters $k$ (n_clusters)", 1, 8, 4,
              help="How many groups k-means must make. It always makes exactly k, even if the data has fewer real "
                   "groups. Choose it from the elbow / silhouette chart below and from physics (number of tester sites).")
init = c1.radio("init (starting centroids)", ["k-means++", "random"], horizontal=True,
                help="k-means++ picks spread-out dies as starts (D-squared sampling); random picks k dies at random. "
                     "k-means++ is recommended: fewer bad local minima.")
step = c1.slider("iteration (assign + update steps)", 0, MAX_STEP, MAX_STEP,
                 help="0 = the starting centroids; t = after t update steps. The page runs at most 20 iterations; if "
                      "the labels stop changing earlier, later steps show the converged result.")
n = c2.slider("number of dies", 300, 3000, 1200, step=100,
              help="Total dies, spread evenly over the tester sites. More dies = smoother clouds.")
n_sites = c2.slider("true number of tester sites", 1, 6, 4,
                    help="How many groups the data really has (hidden from k-means). Compare it with your k.")
sep = c2.slider("site separation (offset size)", 0.0, 1.5, 1.0, step=0.1,
                help="Size of the site-to-site offsets relative to the default (60 µV, 0.15 mA). Below about 0.4 the "
                     "sites overlap and clustering becomes unreliable.")
scale = c3.checkbox("standardise the readings (z-scores)", value=True,
                    help="Divide each column by its standard deviation before clustering. Without it, the column with "
                         "the largest numbers (vos in µV) decides alone. Recommended: on.")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Seed of the synthetic dies and of the starting centroids. Change it to see different "
                            "starts and local minima.")
@st.cache_data(show_spinner=False)
def load(n_, sites_, sep_, seed_):
    d = site_clusters(n=n_, n_sites=sites_, sep=sep_, seed=seed_)
    return d[FEATS].to_numpy(), d["site"].to_numpy()
@st.cache_data(show_spinner=False)
def run_lloyd(n_, sites_, sep_, seed_, k_, init_, scale_):
    Xr, _ = load(n_, sites_, sep_, seed_)
    mu, sd = Xr.mean(0), (Xr.std(0) if scale_ else np.ones(2))
    Z = (Xr - mu) / sd
    if init_ == "k-means++":
        C, _ = kmeans_plusplus(Z, k_, random_state=int(seed_))
    else:
        C = Z[np.random.default_rng(int(seed_)).choice(len(Z), k_, replace=False)]
    hist_C, hist_lab, hist_J = [], [], []
    conv = None
    for t in range(MAX_STEP + 1):
        d2 = ((Z[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d2.argmin(1)
        hist_C.append(C.copy())
        hist_lab.append(lab)
        hist_J.append(float(d2[np.arange(len(Z)), lab].sum()))
        if t > 0 and conv is None and np.array_equal(lab, hist_lab[-2]):
            conv = t
        newC = np.array([Z[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k_)])
        C = newC
    return Z, mu, sd, np.array(hist_C), np.array(hist_lab), np.array(hist_J), conv
@st.cache_data(show_spinner=False)
def choose_k(n_, sites_, sep_, seed_, scale_):
    Xr, _ = load(n_, sites_, sep_, seed_)
    Z = (Xr - Xr.mean(0)) / (Xr.std(0) if scale_ else 1.0)
    rows = []
    for kk in range(1, 9):
        m = KMeans(n_clusters=kk, n_init=4, random_state=0).fit(Z)
        s = silhouette_score(Z, m.labels_, sample_size=min(1500, len(Z)), random_state=0) if kk > 1 else np.nan
        rows.append((kk, m.inertia_, s))
    return np.array(rows)
Xr, site = load(int(n), int(n_sites), float(sep), int(seed))
Z, mu_c, sd_c, HC, HL, HJ, conv = run_lloyd(int(n), int(n_sites), float(sep), int(seed), int(k), init, bool(scale))
C = HC[step]
lab = HL[step]
J = HJ[step]
sizes = np.bincount(lab, minlength=k)
ari = adjusted_rand_score(site, lab)
sil_all = silhouette_score(Z, lab, sample_size=min(1500, len(Z)), random_state=0) if 1 < len(np.unique(lab)) < len(Z) else np.nan
m1, m2, m3, m4 = st.columns(4)
m1.metric("SSE J at this iteration", f"{J:.1f}")
m2.metric("mean silhouette", "n/a" if np.isnan(sil_all) else f"{sil_all:.3f}")
m3.metric("ARI vs true sites", f"{ari:.3f}")
m4.metric("converged at iteration", "not yet (> 20)" if conv is None else f"{conv}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        r"- **SSE $J$**: sum of squared distances from every die to its centroid (in the clustering units). Lower = "
        "tighter clusters; it always falls when $k$ grows, so it cannot choose $k$ by itself.\n"
        r"- **mean silhouette**: average over dies of $s = (b-a)/\max(a,b)$; above 0.5 = clear groups, below 0.25 = "
        r"no real structure; undefined for $k = 1$.\n"
        "- **ARI vs true sites**: agreement with the hidden site labels (1 = the same grouping up to renaming, "
        "0 = chance). Only available because the data is synthetic; on real data you cross-tabulate against site.\n"
        "- **converged at iteration**: the first iteration at which no die changed cluster.")
if conv is not None and step < conv:
    st.info(f"Iteration {step} of {conv}: the centroids are still moving. Step the slider up to watch the SSE fall.")
if not scale:
    st.warning("Readings are not standardised: vos (µV, variance about 2000) swamps idd (mA, variance about 0.01), "
               "so the cells are vertical strips that ignore idd. Tick 'standardise'.")
if k != n_sites and sep >= 0.5:
    st.info(f"You asked for k = {k} but the data has {n_sites} sites: k-means still returns {k} groups, merging "
            "or splitting real sites. Check the elbow / silhouette chart.")
if 1 < k and not np.isnan(sil_all) and sil_all < 0.25:
    st.warning(f"Mean silhouette {sil_all:.2f} < 0.25: these clusters are not well separated; do not report them as "
               "real populations.")
elif not np.isnan(sil_all) and sil_all > 0.5 and ari > 0.9:
    st.success(f"Mean silhouette {sil_all:.2f} and ARI {ari:.2f}: k-means has recovered the tester sites.")
# ---------------------------------------------------------------- probe die (live equation)
st.markdown("**Live equation: where does one probe die go, and how sure is that? (assign step + silhouette)**")
p1 = p2 = _ctl1
pv = p1.slider("Probe die vos (µV)", -100.0, 100.0, 40.0, step=1.0,
               help="Offset voltage of a hypothetical new die. The page computes its squared distance to every "
                    "centroid (in the clustering units) and its silhouette against the current clusters.")
pi_ = p2.slider("Probe die idd (mA)", 4.75, 5.25, 5.10, step=0.005, format="%.3f",
                help="Supply current of the probe die.")
zp = (np.array([pv, pi_]) - mu_c) / sd_c
d2p = ((C - zp) ** 2).sum(1)
jp = int(np.argmin(d2p))
dist = np.sqrt(((Z - zp) ** 2).sum(1))
own = lab == jp
a_p = float(dist[own].mean()) if own.any() else np.nan
others = [float(dist[lab == j].mean()) for j in range(k) if j != jp and np.any(lab == j)]
b_p = min(others) if others else np.nan
j_b = [j for j in range(k) if j != jp and np.any(lab == j)][int(np.argmin(others))] if others else None
s_p = (b_p - a_p) / max(a_p, b_p) if others and max(a_p, b_p) > 0 else np.nan
show = list(range(min(k, 4)))
d_sym = ",\\ ".join(rf"{sym(f'd{j}', f'd_{j + 1}^2', j)}" for j in show) + (r",\dots" if k > 4 else "")
d_val = ",\\ ".join(rf"{val(d2p[j], '.3f', j)}" for j in show) + (r",\dots" if k > 4 else "")
live_equation(
    symbolic=(rf"d_j^2 = \lVert x - \mu_j\rVert^2:\ {d_sym},\qquad c(x) = \arg\min_j d_j^2,\qquad "
              rf"s = \frac{{{sym('b', 'b', 6)} - {sym('a', 'a', 7)}}}{{\max({sym('a', 'a', 7)}, {sym('b', 'b', 6)})}}"),
    substituted=(rf"{d_val}\ \Rightarrow\ c(x) = {sym('c', str(jp + 1), jp)},\qquad "
                 + (rf"s = \frac{{{val(b_p, '.3f', 6)} - {val(a_p, '.3f', 7)}}}{{\max({val(a_p, '.3f', 7)}, {val(b_p, '.3f', 6)})}}"
                    if not np.isnan(s_p) else r"s\ \text{undefined (only one cluster)}")),
    result=(rf"\text{{probe die}} \to \text{{cluster }} {jp + 1},\quad s = {val(s_p, '.3f', None)},\qquad "
            rf"J = \sum_i \lVert x_i - \mu_{{c(i)}}\rVert^2 = {J:.1f}"),
    title=f"Probe die (vos {pv:.0f} µV, idd {pi_:.3f} mA) at iteration {step}, k = {k}",
)
param_legend([(f"d_{j + 1}^2", f"squared distance from the probe to centroid {j + 1} (cross of the same colour)",
               f"{d2p[j]:.3f}", j) for j in show] + [
    ("a", "mean distance from the probe to the dies of its own cluster (grey dashed circle)",
     "n/a" if np.isnan(a_p) else f"{a_p:.3f}", 7),
    ("b", "mean distance to the dies of the nearest other cluster (gold)", "n/a" if np.isnan(b_p) else f"{b_p:.3f}", 6),
])
if np.isnan(s_p):
    st.info(r"With $k = 1$ there is no other cluster, so $b$ and the silhouette are undefined.")
elif s_p < 0:
    st.warning(f"s = {s_p:.2f} < 0: the probe is on average closer to cluster {j_b + 1} than to its own cluster "
               f"{jp + 1}. Its assignment is not trustworthy (it sits between two populations).")
elif s_p < 0.25:
    st.info(f"s = {s_p:.2f}: the probe sits near a border; a small offset change would move it to cluster {j_b + 1}.")
else:
    st.success(f"s = {s_p:.2f}: the probe sits well inside cluster {jp + 1}.")
# ---------------------------------------------------------------- main chart
use_style()
st.markdown("*In test terms: each dot is one die at its FT vos and idd reading, coloured by the group k-means puts it "
            "in; the shaded cells are the 'nearest centroid' regions, the black crosses are the group centres "
            "(the site's typical reading) and their trails show how they moved; the star is your probe die.*")
lx = np.linspace(Xr[:, 0].min() - 5, Xr[:, 0].max() + 5, 260)
ly = np.linspace(Xr[:, 1].min() - 0.02, Xr[:, 1].max() + 0.02, 260)
gx, gy = np.meshgrid(lx, ly)
G = (np.c_[gx.ravel(), gy.ravel()] - mu_c) / sd_c
cellg = ((G[:, None, :] - C[None]) ** 2).sum(-1).argmin(1).reshape(gx.shape)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
cmap_k = ListedColormap(PARAM_COLORS[:k] if k > 1 else PARAM_COLORS[:1])
ax.contourf(gx, gy, cellg, levels=np.arange(-0.5, k + 0.5), cmap=cmap_k, alpha=0.18)
ax.scatter(Xr[:, 0], Xr[:, 1], s=6, c=[PARAM_COLORS[j % 8] for j in lab], alpha=0.6)
Craw = HC[: step + 1] * sd_c + mu_c
for j in range(k):
    ax.plot(Craw[:, j, 0], Craw[:, j, 1], "-", color="k", lw=1, alpha=0.6)
    ax.plot(Craw[0, j, 0], Craw[0, j, 1], "o", mfc="white", mec="k", ms=7)
    ax.plot(Craw[-1, j, 0], Craw[-1, j, 1], "X", color=PARAM_COLORS[j % 8], mec="k", ms=15, mew=1.5)
    ax.annotate(f"{j + 1}", (Craw[-1, j, 0], Craw[-1, j, 1]), xytext=(8, 8), textcoords="offset points", weight="bold")
ax.plot(pv, pi_, "*", color="gold", mec="k", ms=20, zorder=5, label="probe die")
ax.plot([pv, Craw[-1, jp, 0]], [pi_, Craw[-1, jp, 1]], "--", color=PARAM_COLORS[jp % 8], lw=2)
ax.set(xlabel="FT vos (µV)", ylabel="FT idd (mA)", xlim=(lx[0], lx[-1]), ylim=(ly[0], ly[-1]),
       title=f"k = {k}, iteration {step}: Voronoi cells, centroids (X) and their trails (start = open circle)")
ax.legend(loc="lower left", fontsize=8)
ax2 = axes[1]
ax2.plot(range(MAX_STEP + 1), HJ, "o-", color="k", ms=4, lw=1)
ax2.plot([step], [J], "o", color=PARAM_COLORS[1], ms=12, mec="k", label=f"iteration {step}: J = {J:.1f}")
if conv is not None:
    ax2.axvline(conv, color="grey", ls=":", label=f"converged at {conv}")
ax2.set(xlabel="iteration t", ylabel="within-cluster SSE J", title="SSE never increases")
ax2.legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: x = FT vos (µV), y = FT idd (mA). Shaded regions are the Voronoi "
           "cells (every point in a cell is closest to that cell's centroid); dot colour = the cluster of each die; "
           "black lines = the path of each centroid from its start (open circle) to the current iteration (coloured "
           "cross, numbered); the dashed line joins the probe star to its nearest centroid. Good: one compact cloud "
           "per cell, crosses in the middle of their clouds. Bad: thin strips (no scaling), two crosses in one cloud "
           "(bad start). **Right**: SSE $J$ against iteration; the vermillion dot is the current step. It can only "
           "go down; when it is flat the algorithm has converged (perhaps to a local minimum).")
if np.any(sizes == 0):
    st.warning("One cluster is empty at this iteration (its centroid kept its place). sklearn would relocate it "
               "to a far-away die.")
# ---------------------------------------------------------------- choosing k
st.subheader("Choosing k: elbow and silhouette")
CK = choose_k(int(n), int(n_sites), float(sep), int(seed), bool(scale))
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 3.8))
axes2[0].plot(CK[:, 0], CK[:, 1], "o-", color=PARAM_COLORS[0])
axes2[0].plot([k], [CK[k - 1, 1]], "o", color=PARAM_COLORS[1], ms=12, mec="k", label=f"your k = {k}")
axes2[0].set(xlabel="k", ylabel="SSE (inertia), best of 4 starts", title="elbow: SSE vs k")
axes2[0].legend(fontsize=8)
axes2[1].plot(CK[:, 0], CK[:, 2], "s-", color=PARAM_COLORS[2])
if k > 1:
    axes2[1].plot([k], [CK[k - 1, 2]], "o", color=PARAM_COLORS[1], ms=12, mec="k", label=f"your k = {k}")
axes2[1].axhline(0.25, color="grey", ls=":", label="0.25: weak structure")
axes2[1].set(xlabel="k", ylabel="mean silhouette", title="silhouette vs k (higher is better)")
axes2[1].legend(fontsize=8)
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read these charts: **left**, the SSE of the best k-means fit for each k; it always falls, look "
           "for the bend (elbow) after which extra clusters buy little. **Right**, the mean silhouette for each k "
           "(undefined at k = 1); the peak is the best-separated grouping. Good: both point to the same k and the "
           "silhouette peak is above 0.5. Bad: no bend and a silhouette below 0.25 everywhere: there may be no groups.")
k_s = int(CK[1:, 0][np.nanargmax(CK[1:, 2])])
st.info(f"On this data the silhouette peaks at k = {k_s} (mean s = {np.nanmax(CK[1:, 2]):.2f}); the true number of "
        f"sites is {n_sites}. The gap statistic in the lesson can also answer 'k = 1, no groups'.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m18 k-means", [
        {"concept": r"Within-cluster SSE $J$ and Lloyd's assign / update steps",
         "formula": r"J = \sum_i \lVert x_i - \mu_{c(i)}\rVert^2,\quad \mu_j = \frac{1}{n_j}\sum_{i \in C_j} x_i",
         "ds_role": "Clustering / segmentation",
         "ds_detail": "Groups unlabelled records into compact segments; the same alternating optimisation reappears "
                      "as EM for Gaussian mixtures (m19), and k-means is used to initialise GMMs and RBF networks.",
         "elec": "Find hidden tester-site or handler-lane offsets",
         "elec_detail": "Data: FT parametrics per die from one program run, scaled. Decision: whether the groups "
                        "line up with site / lane, and the offset size in µV / mA vs the guardband. Pitfall: "
                        "unscaled columns, so the widest test decides alone."},
        {"concept": r"Choosing $k$: elbow, silhouette $s = (b-a)/\max(a,b)$, gap statistic",
         "formula": r"s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}",
         "ds_role": "Model selection by an internal score",
         "ds_detail": "Without labels, model size is chosen from cohesion vs separation; the same role is played by "
                      "BIC for mixtures (m19) and the dendrogram cut in hierarchical clustering (m20).",
         "elec": "Is it one die population or several?",
         "elec_detail": "Data: a parametric pair or wafer-signature features. Decision: report k groups only if the "
                        "silhouette and gap agree with a physical factor. Pitfall: k-means always returns k groups, "
                        "even from one Gaussian blob."},
        {"concept": r"Nearest-centroid assignment (Voronoi cells)",
         "formula": r"c(x) = \arg\min_j \lVert x - \mu_j\rVert^2",
         "ds_role": "Vector quantisation / prototype features",
         "ds_detail": "Replaces each record by its nearest prototype; the distances to the centroids "
                      "(`transform`) become compact features for later models (m09, m16).",
         "elec": "Classify wafer-map signatures into a library of patterns",
         "elec_detail": "Data: one row per wafer, e.g. yield by radial zone and quadrant. Decision: assign each new "
                        "wafer to the nearest known signature (edge ring, centre spot, scratch). Pitfall: a new "
                        "signature is still forced into an old class: check its distance to the centroid."},
        {"concept": r"Distance needs comparable units (standardisation)",
         "formula": r"z_{ij} = \frac{x_{ij} - \bar x_j}{s_j}",
         "ds_role": "Feature scaling",
         "ds_detail": "Every distance-based method (m13 kNN, m14 SVM, m21 DBSCAN, m22 PCA) depends on it.",
         "elec": "Mix tests in µV, mA and µA in one analysis",
         "elec_detail": "Data: parametrics in different units. Decision: z-scores, robust z-scores or "
                        "fraction-of-spec-window scaling. Pitfall: scaling with statistics from a lot full of outliers."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet (one row per die), take 2-10 FT parametric columns you suspect, drop or clip contact "
        "fails, impute or drop NaN.\n"
        "2. Standardise (`StandardScaler`, or `RobustScaler` with outliers).\n"
        "3. Run `KMeans(n_clusters=k, n_init=10, random_state=0)` for k = 1-8; read the elbow, the silhouette and the "
        "gap statistic (lesson Part 4).\n"
        "4. Cross-tabulate the clusters against site, handler lane, probe card, lot and wafer; inverse-transform the "
        "centroids to engineering units and compare the offsets with the guardband.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Elongated, correlated or very unequal-size populations: use a Gaussian mixture (m19).\n"
        "- Clusters of arbitrary shape or lots of isolated outliers: use DBSCAN (m21).\n"
        "- You want a probability of membership, not a hard label: use m19.\n"
        "- You already have the factor (site, lot): compare groups directly (m04 tests, ANOVA) instead of clustering.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Marketing**: customer segmentation from purchase behaviour.\n"
        "- **Image compression**: colour quantisation (each pixel replaced by the nearest of k palette colours).\n"
        "- **Logistics**: placing k depots so the total squared travel distance is small.")
st.subheader("Key takeaways")
st.markdown(
    r"- k-means minimises the within-cluster SSE by alternating **assign** (nearest centroid) and **update** (mean); "
    "neither step can raise it, so it converges, but only to a local minimum.\n"
    "- Use k-means++ starts and `n_init` >= 10; always scale the columns first.\n"
    "- $k$ is your choice: elbow, silhouette, gap statistic, and physics.\n"
    "- It assumes round clusters of similar width; the clusters are convex Voronoi cells.\n"
    "- Read the clusters against known factors and the centroids in engineering units.")
st.markdown("**Key formula**")
st.latex(r"J = \sum_{i=1}^{n}\lVert x_i - \mu_{c(i)}\rVert^2,\qquad c(i) \leftarrow \arg\min_j \lVert x_i - \mu_j\rVert^2,"
         r"\qquad \mu_j \leftarrow \frac{1}{n_j}\sum_{i \in C_j} x_i,\qquad s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}")
st.markdown(
    r"- $x_i$: readings of die $i$ (scaled); $\mu_j$: centroid of cluster $j$; $c(i)$: cluster of die $i$; "
    r"$C_j$, $n_j$: the dies of cluster $j$ and their number.\n"
    r"- $a(i)$: mean distance to the other dies of its cluster; $b(i)$: mean distance to the dies of the nearest "
    "other cluster.")
st.caption(f"References: {CITE_KM}; {CITE_K}.")
st.markdown("**Go deeper:** `modules/b3_unsupervised/m18_kmeans/lesson.ipynb`")
module_nav("m18_kmeans")
