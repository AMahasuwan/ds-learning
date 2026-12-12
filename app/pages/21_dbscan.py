"""m21 DBSCAN: eps / min_samples sliders, core / border / noise wafer map with an eps circle around a probe die, k-distance plot."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Circle
from scipy import stats
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import wafer_defect_map  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m21_dbscan", "m21 DBSCAN explorer: density-based clustering of wafer defects")
with st.expander("What is this?", expanded=True):
    st.markdown(
        r"**DBSCAN** draws a circle of radius $\varepsilon$ (eps) around every point and counts the points inside, "
        r"**including the point itself**: $\lvert N_\varepsilon(\mathbf p)\rvert = \sum_{\mathbf q} "
        r"\mathbf 1[d(\mathbf p,\mathbf q)\le\varepsilon]$. A point with at least `min_samples` neighbours is a "
        "**core** point (inside a crowd); a point with fewer, but inside the circle of a core point, is a **border** "
        "point (edge of a crowd); everything else is **noise** (isolated). Clusters grow from core point to core point, "
        "so they can have any shape: a line, a ring, a spot. You never choose the number of clusters, and DBSCAN is "
        "allowed to say 'this point belongs to no cluster'.\n\n"
        "**Analogy:** people at a fab open day. A group is people standing within arm's length of several others; "
        "someone at the edge belongs to the group; someone alone at the coffee machine belongs to none.\n\n"
        "**The data here.** `wafer_defect_map`: one round wafer, one square per die. The failing dies come from three "
        "hidden sources: random point defects (particles), a contamination **blob**, and a **scratch**. DBSCAN sees only "
        "the (x, y) position of the failing dies; the true source is used only to score it. A second dataset (two moons "
        "plus noise) shows arbitrary shapes away from the wafer.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Start at the defaults ($\varepsilon = 1.5$ = the 3 x 3 block of dies, `min_samples` = 4) -> the scratch "
        "and the blob are two clusters and most random defects are black crosses (noise).\n"
        "2. Move the **probe die** slider -> the vermillion circle moves; the live equation counts the dies inside and "
        "compares the count with `min_samples` -> core, border or noise.\n"
        r"3. Raise $\varepsilon$ to 3 -> scratch, blob and nearby random defects merge (bridging); lower it to 1 -> the "
        "clusters break up into pieces.\n"
        "4. Lower `min_samples` to 2 -> random pairs of defects become 'clusters' (false alarms); the Poisson box shows "
        "why.\n"
        r"5. Look at the **k-distance plot**: the knee of the curve is a good $\varepsilon$; the share of points below "
        r"your $\varepsilon$ line is the share of core points.\n"
        "6. Tick **compare with HDBSCAN**, or switch to the two-moons dataset to see shapes no k-means could find.")
_chart1, _ctl1, _notes1 = demo_block("21_dbscan_1")
c1 = c2 = c3 = _ctl1
dataset = c1.radio("dataset", ["Wafer defect map", "Two moons + noise"], horizontal=True,
                   help="Wafer: failing dies of one wafer with random, blob and scratch defects (die pitch 1). Two moons: "
                        "a classic non-convex shape demo with scattered noise points.")
seed = c1.number_input("Seed", value=11, step=1,
                       help="Random-number seed of the synthetic data. Seed 11 gives a scratch and a blob that do not "
                            "touch; other seeds show merged or split patterns.")
if dataset == "Wafer defect map":
    eps = c2.slider(r"eps $\varepsilon$ (radius, in dies)", 0.5, 5.0, 1.5, step=0.1,
                    help="Neighbourhood radius. 1.0 = the 4 dies sharing an edge; 1.5 = the 3 x 3 block (8 neighbours, "
                         "recommended on a die grid); 2.0 adds the dies two steps away in line. Larger = clusters "
                         "merge and swallow random defects.")
    n_random = c3.slider("random defects (particles)", 0, 150, 40, step=5,
                         help="Number of isolated random failing dies. More = denser background, so random defects "
                              "start to look like clusters unless min_samples is raised.")
    n_blobs = c3.slider("contamination blobs", 0, 4, 2,
                        help="Number of round systematic defect spots (about 25 dies each; overlapping blobs merge).")
    scratch = c3.checkbox("scratch", value=True, help="Add one straight scratch about 24 dies long.")
else:
    eps = c2.slider(r"eps $\varepsilon$ (radius)", 0.02, 0.5, 0.15, step=0.01,
                    help="Neighbourhood radius in the units of the moons (each moon is about 2 wide). 0.1-0.2 works.")
    n_random = c3.slider("noise points", 0, 150, 30, step=5, help="Uniformly scattered points that belong to no moon.")
    n_blobs, scratch = 0, False
min_samples = c2.slider("min_samples (points in the circle, self included, to be core)", 1, 15, 4,
                        help="A point is core when at least this many points (itself included) are within eps. "
                             "Larger = only dense crowds count, more noise. On a 2-D map 4 is the usual start; set it "
                             "from the random-defect Poisson null below.")
show_hdb = c2.checkbox("compare with HDBSCAN (no eps needed)", value=False,
                       help="HDBSCAN builds single linkage on the mutual reachability distance and keeps clusters that "
                            "persist across densities. min_cluster_size is set to 8 here.")
@st.cache_data
def get_data(ds, sd, nr, nb, scr):
    if ds == "Wafer defect map":
        w = wafer_defect_map(seed=int(sd), n_random=int(nr), n_blobs=int(nb), scratch=bool(scr))
        return w, w.loc[w.defect, ["x", "y"]].to_numpy(), w.loc[w.defect, "source"].to_numpy()
    Xm, ym = make_moons(300, noise=0.06, random_state=int(sd))
    r = np.random.default_rng(int(sd))
    Xn = r.uniform([-1.5, -1.0], [2.5, 1.5], (int(nr), 2))
    return None, np.r_[Xm, Xn], np.r_[np.where(ym == 0, "moon A", "moon B"), np.array(["noise"] * int(nr))]
wd, P, src = get_data(dataset, seed, n_random, n_blobs, scratch)
n = len(P)
if n < 2:
    st.warning("Fewer than 2 points: add defects.")
    st.stop()
@st.cache_data
def dist_matrix(Pa):
    return squareform(pdist(Pa))
D = dist_matrix(P)
db = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit(P)
labels = db.labels_
is_core = np.zeros(n, bool)
is_core[db.core_sample_indices_] = True
is_border = (labels >= 0) & ~is_core
is_noise = labels == -1
k_cl = int(labels.max() + 1)
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("clusters", f"{k_cl}")
m2.metric("core points", f"{is_core.sum()}")
m3.metric("border points", f"{is_border.sum()}")
m4.metric("noise points", f"{is_noise.sum()}")
if dataset == "Wafer defect map":
    sysm = src != "random"
    sys_in = float((labels[sysm] >= 0).mean()) if sysm.any() else float("nan")
    rnd_noise = float((labels[~sysm] == -1).mean()) if (~sysm).any() else float("nan")
    m5.metric("systematic in cluster / random as noise", f"{sys_in:.2f} / {rnd_noise:.2f}")
else:
    m5.metric("ARI vs true moons (non-noise)", f"{adjusted_rand_score(src[src != 'noise'], labels[src != 'noise']):.3f}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        "- **core / border / noise**: the three point types (see 'What is this?').\n"
        "- **systematic in cluster**: share of blob + scratch dies that DBSCAN put in a cluster (want near 1). "
        "**random as noise**: share of the random defects labelled noise (want near 1). Both use the hidden truth, "
        "available only on synthetic data.\n"
        "- **ARI**: agreement with the true moons, 1 = perfect.")
if k_cl == 0:
    st.warning(r"No core point at all: every point is noise. Raise $\varepsilon$ or lower min_samples.")
elif dataset == "Wafer defect map" and n_random and rnd_noise < 0.7:
    st.warning(f"Only {rnd_noise:.0%} of the random defects are noise: random dies are being swallowed into clusters "
               r"(eps too large or min_samples too small for this defect density).")
elif dataset == "Wafer defect map" and sysm.any() and sys_in < 0.8:
    st.warning(f"Only {sys_in:.0%} of the systematic dies are in a cluster: the scratch / blob is broken into noise "
               r"(eps too small or min_samples too large).")
else:
    st.success(f"{k_cl} clusters, {is_noise.sum()} noise points.")
# ---------------------------------------------------------------- Poisson null
if dataset == "Wafer defect map":
    lam = n / len(wd)
    g = int(((np.arange(-6, 7)[:, None] ** 2 + np.arange(-6, 7)[None, :] ** 2) <= eps ** 2).sum() - 1)
    p_core_rand = float(stats.poisson.sf(int(min_samples) - 2, lam * g)) if min_samples >= 2 else 1.0
    st.info(rf"Random-defect null: defect density $\lambda = {lam:.3f}$ per die and $g = {g}$ grid dies within "
            rf"$\varepsilon$, so a purely random defect is core with probability "
            rf"$P(\mathrm{{Poisson}}(\lambda g) \ge m-1) = {p_core_rand:.3f}$. Keep this below about 0.05 by raising "
            "min_samples when the wafer has many failing dies.")
# ---------------------------------------------------------------- probe die (live neighbour count)
st.markdown(r"**Live equation: neighbour count of one probe point and its type**")
probe = _ctl1.slider("Probe point (index among the plotted points)", 0, n - 1, min(5, n - 1),
                  help="Pick any failing die (or point). The page draws its eps circle, counts the points inside "
                       "(itself included) and compares the count with min_samples.")
cnt = int((D[probe] <= eps).sum())
near_core = bool((D[probe, is_core] <= eps).any())
ptype = "core" if is_core[probe] else ("border" if labels[probe] >= 0 else "noise")
reason = {"core": rf"{cnt} \ge {int(min_samples)}\ \Rightarrow\ \text{{core}}",
          "border": rf"{cnt} < {int(min_samples)}\text{{, but within }}\varepsilon\text{{ of a core point}}\ \Rightarrow\ \text{{border}}",
          "noise": rf"{cnt} < {int(min_samples)}\text{{ and no core point within }}\varepsilon\ \Rightarrow\ \text{{noise}}"}[ptype]
kd_all = np.sort(D, axis=1)[:, min(int(min_samples), n) - 1]
live_equation(
    symbolic=(rf"\lvert N_{{{sym('e', r'\varepsilon', 1)}}}(\mathbf p)\rvert = \sum_{{\mathbf q}} "
              rf"\mathbf 1\big[d(\mathbf p,\mathbf q) \le {sym('e', r'\varepsilon', 1)}\big]\ \ "
              rf"\text{{vs}}\ \ {sym('m', 'm', 2)},\qquad \mathbf p\text{{ core}} \iff {sym('dk', r'd_m(\mathbf p)', 3)} \le "
              rf"{sym('e', r'\varepsilon', 1)}"),
    substituted=(rf"\lvert N_{{{val(eps, '.2f', 1)}}}(\mathbf p_{{{probe}}})\rvert = {val(cnt, '.0f', 0)}\ \ \text{{vs}}\ \ "
                 rf"{val(min_samples, '.0f', 2)},\qquad d_{{{int(min_samples)}}}(\mathbf p) = {val(kd_all[probe], '.3f', 3)}"),
    result=rf"{reason}\quad(\text{{cluster label }} {int(labels[probe])})",
    title=f"Probe point {probe} at ({P[probe, 0]:.2f}, {P[probe, 1]:.2f})",
)
param_legend([
    (r"\varepsilon", "radius of the circle (vermillion circle on the map, red line on the k-distance plot)", f"{eps:.2f}", 1),
    (r"\lvert N_\varepsilon\rvert", "points inside the circle, the probe itself included (blue rings)", f"{cnt}", 0),
    ("m", "min_samples: the count needed to be core", f"{int(min_samples)}", 2),
    (r"d_m(\mathbf p)", "distance to the m-th nearest point, self = 1st (purple marker on the k-distance plot)", f"{kd_all[probe]:.3f}", 3),
])
if ptype == "border":
    st.info("Border point: not dense itself, but it sits in the circle of a core point, so it joins that cluster "
            "without passing the cluster on.")
elif ptype == "noise":
    st.info("Noise point: isolated. On a wafer this is a random defect, still a failing die.")
# ---------------------------------------------------------------- charts
use_style()
if dataset == "Wafer defect map":
    st.markdown("*In test terms: every grey square is a die that passes; every coloured square is a failing die in a "
                "dense defect group (filled = core, hollow = border); black crosses are isolated failing dies "
                "(random defects); orange squares are good dies next to a cluster core (good die, bad neighbourhood).*")
else:
    st.markdown("*In test terms: think of each dot as a die in a 2-parameter space; dense curved groups are "
                "populations of any shape, crosses are points DBSCAN refuses to assign.*")
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
cmap = plt.get_cmap("tab10")
if dataset == "Wafer defect map":
    xy_all = wd[["x", "y"]].to_numpy()
    good = ~wd["defect"].to_numpy()
    ax.scatter(xy_all[good, 0], xy_all[good, 1], s=16, c="#e5e5e5", marker="s")
    if is_core.any():
        gd = cdist(xy_all[good], P[is_core]).min(1) <= eps
        ax.scatter(xy_all[good][gd, 0], xy_all[good][gd, 1], s=16, c="#E69F00", marker="s",
                   label=f"GDBN candidate ({gd.sum()} good dies)")
    mk, sz = "s", 30
else:
    mk, sz = "o", 22
for c in range(k_cl):
    col = cmap(c % 10)
    sc_ = (labels == c) & is_core
    sb_ = (labels == c) & is_border
    ax.scatter(P[sc_, 0], P[sc_, 1], s=sz, color=col, marker=mk, label=f"cluster {c} ({(labels == c).sum()})" if k_cl <= 8 else None)
    ax.scatter(P[sb_, 0], P[sb_, 1], s=sz, facecolors="none", edgecolors=[col], marker=mk, lw=1.5)
ax.scatter(P[is_noise, 0], P[is_noise, 1], s=34, c="k", marker="x", label=f"noise ({is_noise.sum()})")
inside = D[probe] <= eps
ax.scatter(P[inside, 0], P[inside, 1], s=120, facecolors="none", edgecolors=PARAM_COLORS[0], lw=1.8,
           label=rf"inside $\varepsilon$: {cnt}")
ax.add_patch(Circle((P[probe, 0], P[probe, 1]), eps, fill=False, ec=PARAM_COLORS[1], lw=2.5))
ax.plot(*P[probe], "*", color=PARAM_COLORS[1], ms=16, mec="k", label=f"probe ({ptype})")
ax.set_aspect("equal")
ax.set(title=rf"DBSCAN: $\varepsilon$ = {eps:.2f}, min_samples = {int(min_samples)} (filled = core, hollow = border)",
       xlabel="x (die column)" if dataset == "Wafer defect map" else "x1", ylabel="y (die row)" if dataset == "Wafer defect map" else "x2")
ax.legend(fontsize=7, loc="upper right")
ax2 = axes[1]
kd_sorted = np.sort(kd_all)
idx = np.arange(n)
ax2.plot(idx, kd_sorted, ".-", color="#333333", label=f"k-distance, k = min_samples = {int(min_samples)}")
if n > 2 and kd_sorted[-1] > kd_sorted[0]:
    chord = kd_sorted[0] + (kd_sorted[-1] - kd_sorted[0]) * idx / (n - 1)
    knee = int(np.argmax(chord - kd_sorted))
    ax2.plot(knee, kd_sorted[knee], "k*", ms=14, label=f"knee = {kd_sorted[knee]:.2f}")
else:
    knee = 0
ax2.axhline(eps, color=PARAM_COLORS[1], lw=2, ls="--", label=rf"your $\varepsilon$ = {eps:.2f}")
rank = int(np.searchsorted(kd_sorted, kd_all[probe]))
ax2.plot(rank, kd_all[probe], "o", color=PARAM_COLORS[3], ms=11, mec="k", label="probe point")
ax2.set(xlabel="points sorted by k-distance", ylabel=f"distance to the {int(min_samples)}-th nearest point (self = 1st)",
        title=f"k-distance plot: {np.mean(kd_all <= eps):.0%} of points are core at this eps")
ax2.legend(fontsize=8)
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: the map. Each cluster has its own colour; filled markers are core "
           "points, hollow ones border points, black crosses noise. The vermillion circle is the eps neighbourhood of "
           "the probe (star); blue rings mark the points counted in it. Good: each physical pattern (scratch, blob) is "
           "one colour and isolated dies are crosses. Bad: one colour spanning several patterns (eps too large) or a "
           "pattern shattered into crosses (eps too small). **Right**: every point's distance to its min_samples-th "
           "nearest point, sorted. Points left of where the curve crosses the red line are core. The flat low part is "
           "the dense patterns, the steep right part the isolated points; the star marks the knee, a natural eps. On a "
           "die grid the curve is a staircase (only 1, 1.41, 2, 2.24, ... exist).")
if eps < 0.5 * kd_sorted[knee] or eps > 2 * kd_sorted[knee]:
    st.info(f"Your eps ({eps:.2f}) is far from the knee of the k-distance curve ({kd_sorted[knee]:.2f}).")
if dataset == "Wafer defect map":
    st.dataframe(pd.crosstab(pd.Series(src, name="true source"), pd.Series(labels, name="DBSCAN label (-1 = noise)")),
                 width="stretch")
    st.caption("How to read this table: rows = the hidden true source, columns = DBSCAN clusters. Ideally each "
               "systematic source fills one column and the random row sits in column -1.")
if show_hdb:
    hl = HDBSCAN(min_cluster_size=8, copy=True).fit_predict(P)
    st.markdown(f"**HDBSCAN (min_cluster_size = 8):** {hl.max() + 1} clusters, {(hl == -1).sum()} noise points; "
                f"agreement with DBSCAN (ARI) = {adjusted_rand_score(labels, hl):.3f}.")
    st.dataframe(pd.crosstab(pd.Series(src, name="true source"), pd.Series(hl, name="HDBSCAN label")), width="stretch")
    st.caption("How to read this table: as above, for HDBSCAN. HDBSCAN needs no eps: it keeps the clusters that survive "
               "over the widest range of densities, so it copes with patterns of different density.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m21 DBSCAN", [
        {"concept": r"Core points: $\lvert N_\varepsilon(\mathbf p)\rvert \ge m$",
         "formula": r"N_\varepsilon(\mathbf p) = \{\mathbf q : d(\mathbf p,\mathbf q) \le \varepsilon\}",
         "ds_role": "Density estimation / clustering of arbitrary shape",
         "ds_detail": "Groups points by local density instead of distance to a centre, so clusters can be lines or "
                      "rings; the same neighbourhood idea as kNN (m13) and LOF (m25).",
         "elec": "Spatial defect clusters on wafer maps",
         "elec_detail": "Data: (x, y) of the failing dies of one wafer, die pitch 1. Decision: which fails form "
                        "patterns (scratch, spot, edge) to send to failure analysis. Pitfall: mixing die units and mm."},
        {"concept": r"Noise label $-1$ under a random-defect null",
         "formula": r"P(\text{core}\mid\text{random}) = P\big(\mathrm{Poisson}(\lambda g) \ge m-1\big)",
         "ds_role": "Outlier / anomaly separation",
         "ds_detail": "Points in no dense group are explicitly flagged; the Poisson null sets min_samples like a "
                      "false-alarm rate, the same logic as anomaly thresholds in m25.",
         "elec": "Random vs systematic yield loss",
         "elec_detail": "Data: fail maps of many wafers. Decision: split the yield loss into a random part (D0, "
                        "Poisson yield) and a systematic part with a cause. Pitfall: at high fail density random "
                        "defects look clustered; re-derive min_samples."},
        {"concept": r"Border points and the $\varepsilon$-neighbourhood of a cluster",
         "formula": r"\mathbf g \text{ flagged} \iff \min_{\mathbf c\ \text{core}} d(\mathbf g,\mathbf c) \le \varepsilon",
         "ds_role": "Neighbourhood features for screening",
         "ds_detail": "Turns a clustering into a feature (distance to the nearest dense defect region) usable by a "
                      "supervised screen (m15-m17).",
         "elec": "Good die in bad neighbourhood (GDBN) screen",
         "elec_detail": "Data: WS map + FT / reliability outcome. Decision: ink or downgrade good dies inside "
                        "defect clusters. Pitfall: judge it by capture, overkill and escapes per lot, not by the map "
                        "looking convincing."},
        {"concept": r"Mutual reachability and HDBSCAN",
         "formula": r"d_{\text{mreach}}(\mathbf p,\mathbf q) = \max\{c_k(\mathbf p), c_k(\mathbf q), d(\mathbf p,\mathbf q)\}",
         "ds_role": "Hierarchical density clustering",
         "ds_detail": "Single linkage (m20) on a density-corrected distance: DBSCAN for every eps at once.",
         "elec": "Patterns of different density on one wafer",
         "elec_detail": "Data: maps with a dense spot and a diffuse edge ring. Decision: find both without tuning "
                        "eps. Pitfall: min_cluster_size below the smallest real pattern size creates spurious clusters."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the WS STDF (PRR records) take X_COORD, Y_COORD and the hard bin of each die of one wafer; keep the "
        "failing dies (or one bin of interest).\n"
        r"2. `DBSCAN(eps=1.5, min_samples=m).fit(xy)` with $m$ from the Poisson null "
        r"($\lambda$ = fail share of the wafer, $g = 8$).\n"
        "3. Per cluster: size and linearity $1-\\ell_2/\\ell_1$ (scratch vs spot); per wafer: share of fails in "
        "clusters (systematic share).\n"
        "4. Flag good dies within eps of a core point and check them against FT results lot by lot before proposing an "
        "ink rule.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Clusters of very different density on one map: one eps cannot fit; use HDBSCAN.\n"
        "- High-dimensional parametric data (dozens of tests): distances concentrate and the k-distance has no knee; "
        "reduce with PCA (m22) first.\n"
        "- You need a probability of membership or labels for new points: DBSCAN has no `predict`; use GMM (m19).\n"
        "- Compact, round, similar-size groups with no noise: k-means (m18) is simpler and faster.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Geography / epidemiology**: hot-spot detection of disease cases or crimes on a map.\n"
        "- **Astronomy**: finding galaxy clusters in sky surveys.\n"
        "- **Traffic and GPS**: stop-point detection in vehicle trajectories.")
st.subheader("Key takeaways")
st.markdown(
    r"- Core point: at least `min_samples` points (self included) within $\varepsilon$; clusters = chains of core points "
    "plus their border points; the rest is noise.\n"
    r"- Core clusters = single linkage on the core points cut at $\varepsilon$; core $\iff$ k-distance $\le \varepsilon$.\n"
    r"- Pick $\varepsilon$ from the k-distance knee or the die geometry (1.5 = 3 x 3 block), and `min_samples` from the "
    "random-defect Poisson null.\n"
    "- Any shape, explicit noise, no number of clusters; one global density (HDBSCAN when densities differ).")
st.markdown("**Key formula**")
st.latex(r"\mathbf p\ \text{core} \iff \lvert N_\varepsilon(\mathbf p)\rvert = \sum_{\mathbf q}\mathbf 1[d(\mathbf p,\mathbf q)"
         r"\le\varepsilon] \ge m \iff d_m(\mathbf p)\le\varepsilon,\qquad "
         r"P(\text{core}\mid\text{random}) = P\big(\mathrm{Poisson}(\lambda g)\ge m-1\big)")
st.markdown(
    r"- $\varepsilon$: radius; $m$: `min_samples`; $d_m(\mathbf p)$: distance to the $m$-th nearest point with the point "
    r"itself as the 1st; $\lambda$: failing dies per die; $g$: grid dies within $\varepsilon$ (8 for 1.5).")
st.markdown("**Go deeper:** `modules/b3_unsupervised/m21_dbscan/lesson.ipynb`")
module_nav("m21_dbscan")
