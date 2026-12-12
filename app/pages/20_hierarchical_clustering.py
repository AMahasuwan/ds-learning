"""m20 hierarchical clustering: linkage / metric / cut-height sliders, dendrogram + cluster scatter, live linkage distance of a probe merge."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, leaves_list, linkage
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data import lot_fingerprints, ws_ft_wide  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m20_hierarchical_clustering", "m20 Hierarchical clustering explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**Hierarchical (agglomerative) clustering** starts with every lot as its own group, then repeatedly merges "
        "the two **closest** groups and records the distance at which they merged, until one group is left. The "
        "record is a tree, the **dendrogram**: leaves at the bottom are the lots, every horizontal bar is a merge, "
        "and its height is how different the two groups were. You get clusters by **cutting** the tree with a "
        "horizontal line at height $h$: each branch the line crosses is one cluster. No labels (no FT bin) are used.\n\n"
        "Two choices define the result: the **distance** between two lots (Euclidean on z-scores, raw units, "
        r"Mahalanobis $\sqrt{(\mathbf x-\mathbf y)^\top\mathbf S^{-1}(\mathbf x-\mathbf y)}$, Manhattan) and the "
        "**linkage**, the distance between two groups: single (closest pair), complete (farthest pair), average (mean "
        r"of all pairs) or Ward (the increase in within-group sum of squares, "
        r"$\Delta\mathrm{SSE} = \frac{n_An_B}{n_A+n_B}\lVert\mathbf c_A-\mathbf c_B\rVert^2$).\n\n"
        "**Analogy:** a family tree read backwards. Siblings join first, then cousins, then the whole family. In the fab: "
        "lots from one tool set join first, then lots from one fab line.\n\n"
        "**The data here.** `lot_fingerprints`: one point per lot = the median WS vref (mV) and the median WS leakage "
        "(nA) of the lot. The lots come from hidden process families (unknown to the algorithm; used only to score "
        "the result). A second section clusters the **tests** themselves to find redundant ones.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        "1. Start at the defaults (Ward, Euclidean on z-scores, cut at 45 % of the top merge) -> the dendrogram has "
        "three tall branches and the scatter shows three coloured groups -> ARI vs the hidden family is near 1.\n"
        "2. Switch the linkage to **single** -> one giant cluster plus a few single lots -> because single linkage "
        "joins groups through chains of close lots (chaining).\n"
        "3. Switch the metric to **Euclidean (raw units)** -> the clusters become horizontal bands -> because vref "
        "(sd about 1 mV) outweighs leakage (sd about 0.2 nA) in raw units; z-scoring gives each test equal weight.\n"
        r"4. Move the **probe merge** slider -> the live equation recomputes the linkage distance $D(A,B)$ of that "
        "merge from the member distances, and the blue / green rings on the scatter show the two groups A and B; "
        "the result equals the bar height on the dendrogram (orange marker).\n"
        "5. Move the **cut height** -> the purple line moves on the dendrogram and the number of clusters changes "
        "at every merge height you cross.\n"
        "6. Lower **family separation** to 0 -> there are no families, yet the tree still exists and can still be "
        "cut: the silhouette drops and the ARI falls to about 0 (a dendrogram is not evidence of structure).")
_chart1, _ctl1, _notes1 = demo_block("20_hierarchical_clustering_1")
c1 = c2 = c3 = _ctl1
method = c1.selectbox("linkage (distance between two groups)", ["ward", "average", "complete", "single"], index=0,
                      help="ward = smallest increase in within-group scatter (compact, similar-size groups; needs a "
                           "Euclidean distance; recommended for z-scored numeric data). average = mean of all member "
                           "pairs (works with any distance). complete = farthest pair (tight groups). single = closest "
                           "pair (follows chains; use only to find connected structures).")
metric = c1.selectbox("distance between two lots", ["Euclidean (z-scored)", "Euclidean (raw units)", "Mahalanobis",
                                                    "Manhattan (z-scored)"], index=0,
                      help="z-scored Euclidean: every test counts in units of its own spread (recommended). Raw units: "
                           "the test with the largest spread dominates. Mahalanobis: Euclidean after whitening with "
                           "the covariance matrix (also removes correlation between the tests). Manhattan: sum of "
                           "absolute differences (not allowed with Ward).")
cut_frac = c2.slider("cut height (fraction of the top merge height)", 0.01, 1.0, 0.45, step=0.01,
                     help="The horizontal cut line, as a fraction of the highest merge. Every branch crossing the line "
                          "is one cluster. Look for a cut inside a big vertical gap between two merge heights.")
n_lots = c2.slider("number of lots", 12, 60, 36, step=3,
                   help="Lots to cluster. Hierarchical clustering needs all n(n-1)/2 pairwise distances, so it is "
                        "meant for tens to thousands of records (lots, wafers, tests), not millions of dies.")
n_fam = c3.slider("hidden process families", 1, 4, 3,
                  help="How many process families generated the lots (truth, unknown to the algorithm). 1 = no "
                       "structure at all.")
sep = c3.slider("family separation (sd units)", 0.0, 2.5, 1.0, step=0.1,
                help="How far apart the family fingerprints are, in units of the lot-to-lot spread. 0 = families "
                     "identical (no real clusters).")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Random-number seed for the synthetic lots. Change it to see how stable the tree is.")
FEATS = ["vref_mv", "ileak_na"]
@st.cache_data
def get_lots(n, f, s, sd):
    return lot_fingerprints(int(n), n_families=int(f), sep=float(s), seed=int(sd))
df = get_lots(n_lots, n_fam, sep, seed)
X = df[FEATS].to_numpy()
Xz = (X - X.mean(0)) / X.std(0, ddof=1)
if metric == "Euclidean (z-scored)":
    S_space, dist_name = Xz, "euclidean"
elif metric == "Euclidean (raw units)":
    S_space, dist_name = X, "euclidean"
elif metric == "Mahalanobis":
    S_space, dist_name = np.linalg.solve(np.linalg.cholesky(np.cov(Xz.T)), Xz.T).T, "euclidean"
else:
    S_space, dist_name = Xz, "cityblock"
eff_method = method
if method == "ward" and dist_name != "euclidean":
    eff_method = "average"
    st.warning("Ward needs a Euclidean distance (centroids and squared norms have no meaning for Manhattan). The page "
               "uses **average** linkage instead.")
@st.cache_data
def fit_tree(S, dname, meth):
    yv = pdist(S, dname)
    Z = linkage(yv, meth)
    return Z, float(cophenet(Z, yv)[0])
Z, r_coph = fit_tree(S_space, dist_name, eff_method)
n = len(X)
h_top = float(Z[-1, 2])
h_cut = cut_frac * h_top
lab = fcluster(Z, h_cut, "distance")
k = int(lab.max())
ari = adjusted_rand_score(df["family"], lab) if n_fam > 1 else float("nan")
sil = float(silhouette_score(S_space, lab, metric=dist_name)) if 1 < k < n else float("nan")
m1, m2, m3, m4 = st.columns(4)
m1.metric("clusters at the cut", f"{k}")
m2.metric("ARI vs hidden family", "n/a" if np.isnan(ari) else f"{ari:.3f}")
m3.metric("cophenetic correlation", f"{r_coph:.3f}")
m4.metric("silhouette", "n/a" if np.isnan(sil) else f"{sil:.3f}")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        r"- **clusters at the cut**: branches crossed by the line at $h$ = "
        f"{h_cut:.3f}.\n"
        "- **ARI** (adjusted Rand index): agreement with the hidden family, 1 = identical grouping, 0 = no better than "
        "chance. Only available on synthetic data; in real life you do not know the truth.\n"
        r"- **cophenetic correlation** $r_c$: correlation between the original distances and the tree distances (the "
        "height at which two lots first join). Above about 0.75 the tree is a faithful summary.\n"
        "- **silhouette**: for each lot, (distance to the nearest other cluster - distance to its own) / max of the two, "
        "averaged. Near 1 = well separated, near 0 = overlapping, below about 0.25 = weak structure.")
sizes = np.bincount(lab)[1:]
if k == 1:
    st.warning("The cut is above every merge: one cluster. Lower the cut height.")
elif k == n:
    st.warning("The cut is below every merge: every lot is its own cluster. Raise the cut height.")
elif sizes.max() >= 0.8 * n and k > 2:
    st.warning(f"One cluster holds {sizes.max()} of {n} lots and the rest are tiny: this is **chaining**, typical of "
               "single linkage. Try average or Ward.")
elif not np.isnan(sil) and sil < 0.25:
    st.warning(f"Silhouette {sil:.2f}: weak structure. A dendrogram always exists and can always be cut; these groups "
               "may be an artefact. Check them against a permutation null (lesson Part 4).")
else:
    st.success(f"{k} clusters of sizes {sizes.tolist()}; silhouette {sil:.2f}.")
# ---------------------------------------------------------------- probe merge (live linkage distance)
st.markdown("**Live equation: the linkage distance of one merge, recomputed from the lots it joins**")
step = _ctl1.slider("Probe merge (step number in the merge order; the last step joins everything)", 1, n - 1, max(1, n - 2),
                 help="Each step merges two groups A and B. The page lists their members, recomputes D(A, B) from the "
                      "member distances with the chosen linkage, and checks it against the bar height in the "
                      "dendrogram.")
members = {i: [i] for i in range(n)}
for s_ in range(step - 1):
    members[n + s_] = members.pop(int(Z[s_, 0])) + members.pop(int(Z[s_, 1]))
A, B = members[int(Z[step - 1, 0])], members[int(Z[step - 1, 1])]
nA, nB = len(A), len(B)
Dab = cdist(S_space[A], S_space[B], dist_name)
h_probe = float(Z[step - 1, 2])
if eff_method == "single":
    ia, ib = np.unravel_index(np.argmin(Dab), Dab.shape)
    D_calc = float(Dab.min())
    symb = rf"D(A,B) = \min_{{a\in A,\,b\in B}} {sym('d', 'd(a,b)', 1)}"
    subst = rf"D(A,B) = \min\{{{nA}\times{nB}\ \text{{pair distances}}\}} = {val(D_calc, '.4f', 1)}"
elif eff_method == "complete":
    ia, ib = np.unravel_index(np.argmax(Dab), Dab.shape)
    D_calc = float(Dab.max())
    symb = rf"D(A,B) = \max_{{a\in A,\,b\in B}} {sym('d', 'd(a,b)', 1)}"
    subst = rf"D(A,B) = \max\{{{nA}\times{nB}\ \text{{pair distances}}\}} = {val(D_calc, '.4f', 1)}"
elif eff_method == "average":
    ia, ib = np.unravel_index(np.argmin(np.abs(Dab - Dab.mean())), Dab.shape)
    D_calc = float(Dab.mean())
    symb = (rf"D(A,B) = \frac{{1}}{{{sym('nA', 'n_A', 0)}\,{sym('nB', 'n_B', 2)}}}\sum_{{a\in A}}\sum_{{b\in B}} "
            rf"{sym('d', 'd(a,b)', 1)}")
    subst = (rf"D(A,B) = \frac{{1}}{{{val(nA, '.0f', 0)}\cdot{val(nB, '.0f', 2)}}}\,{val(Dab.sum(), '.4f', 1)}"
             rf" = {val(D_calc, '.4f', 1)}")
else:
    ia = ib = None
    cA, cB = S_space[A].mean(0), S_space[B].mean(0)
    dc2 = float(np.sum((cA - cB) ** 2))
    dsse = nA * nB / (nA + nB) * dc2
    D_calc = float(np.sqrt(2 * dsse))
    symb = (rf"D(A,B) = \sqrt{{2\,\Delta\mathrm{{SSE}}}},\quad \Delta\mathrm{{SSE}} = "
            rf"\frac{{{sym('nA', 'n_A', 0)}\,{sym('nB', 'n_B', 2)}}}{{{sym('nA', 'n_A', 0)}+{sym('nB', 'n_B', 2)}}}"
            rf"\,{sym('dc', r'\lVert\mathbf c_A-\mathbf c_B\rVert^2', 1)}")
    subst = (rf"\Delta\mathrm{{SSE}} = \frac{{{val(nA, '.0f', 0)}\cdot{val(nB, '.0f', 2)}}}"
             rf"{{{val(nA, '.0f', 0)}+{val(nB, '.0f', 2)}}}\cdot{val(dc2, '.4f', 1)} = {dsse:.4f},\quad "
             rf"D = \sqrt{{2\cdot{dsse:.4f}}}")
live_equation(symbolic=symb, substituted=subst,
              result=rf"D(A,B) = {val(D_calc, '.4f', 4)}\quad\text{{(dendrogram bar height: {h_probe:.4f})}}",
              title=f"Merge step {step} of {n - 1}: {eff_method} linkage, {metric}")
legend_rows = [("A", f"group A ({nA} lots: blue rings on the scatter)", ", ".join(df['lot'].iloc[A][:6]) + (" ..." if nA > 6 else ""), 0),
               ("B", f"group B ({nB} lots: green rings)", ", ".join(df['lot'].iloc[B][:6]) + (" ..." if nB > 6 else ""), 2)]
legend_rows = [(a, b, rf"\text{{{c}}}", d) for a, b, c, d in legend_rows]
if eff_method == "ward":
    legend_rows.append((r"\lVert\mathbf c_A-\mathbf c_B\rVert^2", "squared distance between the two centroids (vermillion line)", f"{dc2:.4f}", 1))
else:
    legend_rows.append(("d(a,b)", "member pair shown as the vermillion line (the min / max / typical pair)", f"{Dab[ia, ib]:.4f}", 1))
legend_rows += [("D(A,B)", "linkage distance = merge height (orange marker on the dendrogram)", f"{D_calc:.4f}", 4),
                ("h", "your cut height (purple line on the dendrogram)", f"{h_cut:.4f}", 3)]
param_legend(legend_rows)
if abs(D_calc - h_probe) < 1e-8 * max(1.0, h_probe):
    st.success("The value recomputed from the member distances equals the merge height scipy recorded.")
else:
    st.error(f"Mismatch: recomputed {D_calc:.6f} vs tree {h_probe:.6f}.")
st.info(f"This merge happens {'below' if h_probe <= h_cut else 'above'} your cut: groups A and B are "
        f"{'in the same cluster' if h_probe <= h_cut else 'in different clusters'} at h = {h_cut:.3f}.")
# ---------------------------------------------------------------- charts
use_style()
st.markdown("*In test terms: each dot is one lot at its median WS vref and median WS leakage; lots that end up in "
            "the same colour share a process fingerprint, and the dendrogram shows at what distance each group of "
            "lots joined the others.*")
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
dn = dendrogram(Z, ax=ax, labels=df["lot"].to_list(), color_threshold=h_cut, above_threshold_color="#999999",
                leaf_font_size=7 if n <= 40 else 5)
ax.axhline(h_cut, color=PARAM_COLORS[3], lw=2.2, ls="--", label=f"cut h = {h_cut:.3f} -> {k} clusters")
xs, ys = np.array(dn["icoord"]), np.array(dn["dcoord"])
jb = int(np.argmin(np.abs(ys[:, 1] - h_probe)))
ax.plot(xs[jb, 1:3].mean(), h_probe, "o", color=PARAM_COLORS[4], ms=12, mec="k", zorder=5,
        label=f"probe merge {step}: D = {h_probe:.3f}")
ax.set(title=f"Dendrogram ({eff_method} linkage, {metric})", ylabel="merge height D(A, B)")
ax.legend(fontsize=8, loc="upper left")
ax2 = axes[1]
cmap = plt.get_cmap("tab10")
for c in range(1, k + 1):
    sel = lab == c
    ax2.scatter(X[sel, 0], X[sel, 1], s=45, color=cmap((c - 1) % 10), label=f"cluster {c} ({sel.sum()})" if k <= 10 else None)
ax2.scatter(X[A, 0], X[A, 1], s=170, facecolors="none", edgecolors=PARAM_COLORS[0], lw=2.2, label="probe group A")
ax2.scatter(X[B, 0], X[B, 1], s=170, facecolors="none", edgecolors=PARAM_COLORS[2], lw=2.2, label="probe group B")
if eff_method == "ward":
    ca_raw, cb_raw = X[A].mean(0), X[B].mean(0)
    ax2.plot([ca_raw[0], cb_raw[0]], [ca_raw[1], cb_raw[1]], "-", color=PARAM_COLORS[1], lw=2.5)
    ax2.plot(*ca_raw, "P", color=PARAM_COLORS[0], ms=14, mec="k", label=r"centroid $c_A$")
    ax2.plot(*cb_raw, "P", color=PARAM_COLORS[2], ms=14, mec="k", label=r"centroid $c_B$")
else:
    a_, b_ = A[ia], B[ib]
    ax2.plot([X[a_, 0], X[b_, 0]], [X[a_, 1], X[b_, 1]], "-", color=PARAM_COLORS[1], lw=2.5, label="pair d(a, b)")
for i in range(n):
    ax2.annotate(df["lot"].iloc[i], (X[i, 0], X[i, 1]), xytext=(3, 3), textcoords="offset points", fontsize=6, color="#555555")
ax2.set(xlabel="lot median WS vref (mV)", ylabel="lot median WS leakage (nA)", title=f"Lots coloured by cluster at h = {h_cut:.3f}")
ax2.legend(fontsize=7, loc="best")
plt.tight_layout()
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read these charts. **Left**: each leaf at the bottom is a lot; each upside-down U is a merge, drawn at "
           "the height D(A, B) where the two groups joined. Coloured branches are the clusters below the purple cut "
           "line; grey branches are above it. A big empty vertical gap under the cut line = well-separated clusters; "
           "many merges just under and over the line = an arbitrary cut. The orange dot is the probe merge. **Right**: "
           "the same lots in test units, coloured by cluster; blue and green rings are the two groups joined at the probe "
           "merge; the vermillion line is the pair (or, for Ward, the two centroids) that sets the linkage distance. "
           "Good: compact colour groups that match visible clumps. Bad: one colour snaking across the plot (chaining) "
           "or groups cut along one axis only (scale domination).")
if n_fam > 1:
    st.dataframe(pd.crosstab(pd.Series(lab, name="cluster"), df["family"]), width="stretch")
    st.caption("How to read this table: rows = clusters found, columns = hidden families. A perfect result has exactly "
               "one non-zero cell per row and column.")
# ---------------------------------------------------------------- redundant tests
st.subheader("Application: which tests are redundant? (cluster the columns)")
st.markdown(r"Distance between two tests: $d = 1 - |r|$. With average linkage, cutting at $h$ means: two groups of tests "
            r"join only if the mean $|r|$ between their members is above $1-h$. One test per group can stay in the program.")
_chart2, _ctl2, _notes2 = demo_block("20_hierarchical_clustering_2")
t1 = t2 = _ctl2
within_r = t1.slider("within-block correlation r of the synthetic tests", 0.3, 0.99, 0.92, step=0.01,
                     help="The 30 WS tests are 6 circuit blocks x 5 conditions; readings of one block correlate with "
                          "about this r. Lower = less redundant.")
h_t = t2.slider("cut height on 1 - |r|", 0.05, 1.0, 0.5, step=0.05,
                help="0.5 = keep tests in one group when their mean |r| is above 0.5. Smaller = stricter (more groups, "
                     "fewer tests removed).")
@st.cache_data
def test_tree(r_, sd):
    w = ws_ft_wide(240, within_r=float(r_), seed=int(sd))
    cols_ = [c for c in w.columns if c not in ("lot", "ft_gain_err_ppm")]
    R_ = w[cols_].corr().to_numpy()
    D_ = 1 - np.abs(R_)
    np.fill_diagonal(D_, 0)
    return cols_, R_, linkage(squareform(D_, checks=False), "average")
cols, R, Zt = test_tree(within_r, seed)
grp = fcluster(Zt, h_t, "distance")
reps = []
for g in range(1, grp.max() + 1):
    idx = np.flatnonzero(grp == g)
    subm = np.abs(R[np.ix_(idx, idx)])
    reps.append(cols[idx[int(np.argmax((subm.sum(1) - 1) / max(len(idx) - 1, 1)))]])
st.markdown("*In test terms: each row / column of the heat map is one WS test; bright squares on the diagonal are "
            "groups of tests that measure the same thing.*")
fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(14, 5))
dendrogram(Zt, ax=bx1, labels=cols, color_threshold=h_t, orientation="left", leaf_font_size=6)
bx1.axvline(h_t, color=PARAM_COLORS[3], lw=2, ls="--")
bx1.set(xlabel="1 - |r|", title=f"Tests (average linkage): {grp.max()} groups at h = {h_t:.2f}")
o = leaves_list(Zt)
im = bx2.imshow(np.abs(R)[np.ix_(o, o)], cmap="viridis", vmin=0, vmax=1)
bx2.set_xticks(range(len(cols)), np.array(cols)[o], rotation=90, fontsize=5)
bx2.set_yticks(range(len(cols)), np.array(cols)[o], fontsize=5)
bx2.set_title("|r| between tests, ordered by the dendrogram")
fig2.colorbar(im, ax=bx2)
plt.tight_layout()
_chart2.pyplot(fig2)
plt.close(fig2)
_notes2.caption("How to read these charts. **Left**: the test tree; tests joined left of the purple line are one group. "
           "**Right**: |r| between every pair of tests (yellow = 1), in dendrogram order; each bright square on the "
           "diagonal is one group. Good: a few clean squares with dark space between them. Bad: a smeared map (no "
           "redundancy to remove).")
st.info(f"{grp.max()} groups: keep {len(reps)} tests ({', '.join(reps)}) and review {len(cols) - len(reps)} as removal "
        "candidates. This is a shortlist only: check that each kept test still catches the failing dies of the removed "
        "ones and that the correlation holds on new lots before changing the program.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m20 Hierarchical clustering", [
        {"concept": r"Agglomerative merging and the dendrogram cut at height $h$",
         "formula": r"\text{merge } \arg\min_{A,B} D(A,B),\ \text{repeat } n-1 \text{ times; cut at } h",
         "ds_role": "Unsupervised grouping (clustering)",
         "ds_detail": "Finds groups without labels and shows them at every level of detail; the same role as "
                      "k-means (m18) and GMM (m19), with the tree as an extra diagnostic.",
         "elec": "Lot families by parametric fingerprint",
         "elec_detail": "Data: one row per lot (median of each WS test, z-scored). Decision: which lots share a "
                        "signature, then join the cluster label to the lot history (tool, line, recipe). Pitfall: "
                        "raw units let one large-spread test define the clusters."},
        {"concept": r"Correlation distance $1-|r|$ between tests",
         "formula": r"d(\mathbf x,\mathbf y) = 1 - |r_{xy}|,\qquad \lVert\mathbf z_x-\mathbf z_y\rVert^2 = 2p(1-r_{xy})",
         "ds_role": "Feature redundancy / dimension reduction",
         "ds_detail": "Groups collinear features so one per group can represent it; complements PCA (m22) and "
                      "the ridge / lasso view of collinearity (m08).",
         "elec": "Test-time reduction: redundant WS tests",
         "elec_detail": "Data: die-level table, one column per test. Decision: a shortlist of tests that carry the "
                        "same information. Pitfall: tests redundant on good dies can be the only ones that catch a "
                        "rare defect; verify on the fail population."},
        {"concept": r"Ward's criterion $\Delta\mathrm{SSE}$",
         "formula": r"\Delta\mathrm{SSE} = \frac{n_An_B}{n_A+n_B}\lVert\mathbf c_A-\mathbf c_B\rVert^2",
         "ds_role": "Within-cluster variance objective",
         "ds_detail": "The k-means objective (m18) applied greedily; the same sum of squares as ANOVA (m04).",
         "elec": "Compact groups of wafers or lots for SPC baselines",
         "elec_detail": "Data: wafer-level means of key parametrics. Decision: define a few homogeneous baseline "
                        "groups for control limits. Pitfall: Ward on a non-Euclidean distance has no meaning."},
        {"concept": r"Cophenetic correlation $r_c$",
         "formula": r"r_c = \mathrm{corr}\big(d(i,j),\ c(i,j)\big)_{i<j}",
         "ds_role": "Model diagnostics / goodness of fit",
         "ds_detail": "Checks whether the tree summary is faithful to the distances, as residual checks do for "
                      "regression (m07).",
         "elec": "Is the lot hierarchy real?",
         "elec_detail": "Data: the lot distance matrix. Decision: trust the dendrogram (r_c above about 0.75 and a "
                        "height gap beyond the permutation null) before reporting families. Pitfall: a tree exists "
                        "for pure noise too."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. **Lots:** from the STDF parquet compute the median of each key WS test per lot (or per wafer); z-score each "
        "column (use the median and IQR if outliers).\n"
        r"2. `Z = linkage(Xz, 'ward')`; plot `dendrogram(Z, labels=lot_ids)`; look for a large gap in merge heights; "
        r"`fcluster(Z, k, 'maxclust')`.\n"
        "3. Check: `cophenet(Z, pdist(Xz))`, the silhouette, and a column-permutation null; then join the labels to the "
        "lot history.\n"
        r"4. **Tests:** `R = df[test_cols].corr()`, `D = 1 - R.abs()`, `linkage(squareform(D, checks=False), 'average')`, "
        "cut at 0.5 (or stricter); treat the groups as a shortlist for a guard-banded correlation study.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Millions of records (all dies of a product): $O(n^2)$ memory; use k-means (m18), DBSCAN (m21) or cluster "
        "lot / wafer summaries.\n"
        "- You need a probability of membership or a model for new data: use GMM (m19). A dendrogram has no `predict`.\n"
        "- Clusters of arbitrary shape with noise points (wafer-map defects): DBSCAN (m21).\n"
        "- You need a statistical test of 'two groups differ': use a hypothesis test (m04); clustering then testing "
        "the same data is circular.")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Biology**: phylogenetic trees and gene-expression heat maps ordered by a dendrogram (clustermap).\n"
        "- **Finance**: clustering stocks by return correlation (Practical Statistics, Ch. 7, Hierarchical Clustering).\n"
        "- **Marketing**: customer segmentation at several levels of detail.")
st.subheader("Key takeaways")
st.markdown(
    "- Merge the two closest groups $n-1$ times; the dendrogram records each merge height; cut it at $h$ (or into $k$ "
    "groups).\n"
    "- The distance defines 'similar' (z-score first; Mahalanobis = Euclidean after whitening; $1-|r|$ for tests); "
    "the linkage defines how groups compare (single chains, complete is tight, average works for any distance, Ward "
    "is compact).\n"
    "- A tree always exists: check the cophenetic correlation, the silhouette and a permutation null before believing "
    "the clusters.\n"
    "- $O(n^2)$ memory: lots, wafers and tests, not millions of dies.")
st.markdown("**Key formula**")
st.latex(r"\Delta\mathrm{SSE}(A,B) = \frac{n_An_B}{n_A+n_B}\,\lVert\mathbf c_A-\mathbf c_B\rVert^2,\qquad "
         r"D_{\text{single}} = \min_{a,b} d(a,b),\quad D_{\text{complete}} = \max_{a,b} d(a,b),\quad "
         r"D_{\text{avg}} = \frac{1}{n_An_B}\sum_{a,b} d(a,b)")
st.markdown(
    r"- $A, B$: two groups of lots; $n_A, n_B$: their sizes; $\mathbf c_A, \mathbf c_B$: their centroids (mean "
    "fingerprint).\n"
    r"- $d(a,b)$: distance between two lots; $D(A,B)$: linkage distance = the merge height in the dendrogram; scipy "
    r"reports Ward heights as $\sqrt{2\,\Delta\mathrm{SSE}}$.")
st.markdown("**Go deeper:** `modules/b3_unsupervised/m20_hierarchical_clustering/lesson.ipynb`")
module_nav("m20_hierarchical_clustering")
