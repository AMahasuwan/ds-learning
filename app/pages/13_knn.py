"""m13 kNN: k slider, decision regions, scaling on/off, curse-of-dimensionality demo."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import new_figure, use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import module_nav, page_header  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402

page_header("m13_knn", "m13 k-nearest neighbours explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "**k-nearest neighbours (kNN)** has no formula and learns no coefficients. It simply stores every "
        r"training device. To classify a new device, it finds the $k$ stored devices whose test readings are "
        "*closest* (straight-line distance) and lets them vote: the majority class wins, and the share of votes "
        r"is its probability. Small $k$ follows every local detail (and every noisy point); large $k$ averages over "
        "a wide area and gives smooth regions. Because everything depends on **distance**, the units matter: a "
        r"test recorded in $\mu$A instead of mA is 1000 times larger and drowns out the others unless you "
        r"**standardise** (rescale each test to mean 0 and standard deviation 1: $z_j = (x_j - \bar x_j)/s_j$). Irrelevant tests also add noise "
        "to every distance (the **curse of dimensionality**).\n\n"
        "**Analogy:** judging a new die by looking at the k dies that sat nearest to it on a scatter plot of its "
        "parametrics: 'it looks like its neighbours, so it probably behaves like them'.\n\n"
        "**The data here.** Two interleaving arcs (a curved, non-linear two-class problem) on test 1 and test 2. "
        "70 % of the points train the model, 30 % test it.")
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m13 k-nearest neighbours (kNN)", [
        {"concept": r"Majority vote over the $k$ nearest neighbours $N_k(x)$",
         "formula": r"\hat P(y = 1 \mid x) = \frac{1}{k}\sum_{i \in N_k(x)} \mathbf{1}[y_i = 1]",
         "ds_role": "Non-parametric (local) classifier",
         "ds_detail": "Curved boundaries with no fitted formula; a baseline to compare against m09 logistic "
                      "regression, m14 SVM kernels and m15-m17 trees / boosting.",
         "elec": "FT-fail risk with curved boundaries",
         "elec_detail": "Data: one row per die, a few informative standardised WS tests, FT label. Decision: a "
                        "local fail-risk score per die (e.g. a fail band in the middle of a range). Pitfall: all "
                        "300 WS columns make every distance alike; select tests first."},
        {"concept": r"Distance on standardised tests $z_j = (x_j - \bar x_j)/s_j$",
         "formula": r"d(x, x_i) = \sqrt{\textstyle\sum_j (z_j - z_{ij})^2}",
         "ds_role": "Similarity search (nearest-neighbour retrieval)",
         "ds_detail": "The same distance drives m18 k-means, m20 hierarchical and m21 DBSCAN clustering, m25 anomaly detection (LOF) and embedding "
                      "search after m22 PCA / m24 t-SNE-UMAP.",
         "elec": "Look-alike dies for failure analysis",
         "elec_detail": "Data: WS/FT parametrics of all dies; query = a returned or failing unit. Decision: the "
                        "$k$ most similar dies, their bins and wafer locations, to see if the failure is "
                        "systematic. Pitfall: unstandardised units (mA vs $\\mu$A) let one test dominate."},
        {"concept": r"Neighbour average of a measured column",
         "formula": r"\hat x_{j} = \frac{1}{k}\sum_{i \in N_k(x)} x_{ij}",
         "ds_role": "Missing-value imputation",
         "ds_detail": "A data-preparation step used before any later model (m07 onward) that cannot accept gaps.",
         "elec": "Fill stop-on-fail holes in datalogs",
         "elec_detail": "Data: die-level STDF table with skipped tests or lost retests. Decision: a complete "
                        "matrix for modelling. Pitfall: stop-on-fail holes are not random (they belong to "
                        "failing dies), so imputed values can hide the failure."},
        {"concept": r"1-nearest-neighbour label ($k = 1$) on a feature vector",
         "formula": r"\hat y(x) = y_{i^*},\quad i^* = \arg\min_i d(x, x_i)",
         "ds_role": "Template / pattern matching",
         "ds_detail": "Classifying by the closest labelled example; the same rule is used for look-ups on embeddings from later "
                      "models (e.g. m36 autoencoders).",
         "elec": "Wafer-map signatures and trim lookup",
         "elec_detail": "Data: bin map as fail density per zone, or pre-trim readings per part. Decision: likely "
                        "root cause (edge ring, scratch, reticle repeat) or a predicted trim code. Pitfall: align "
                        "rotation/notch first; kNN cannot extrapolate beyond past parts."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the STDF parquet (one row per die), choose 2-10 informative WS columns (e.g. top features from a "
        "tree model) and the FT label; drop or median-impute missing values using training lots only.\n"
        r"2. **Standardise** every column ($z_j = (x_j - \bar x_j)/s_j$, fitted on the training lots) so units do "
        "not dominate; a robust scaler (median / IQR) is safer with tester outliers.\n"
        "3. Split **by lot** so neighbours from the same lot are never in both train and test (otherwise the vote "
        "simply recognises the lot).\n"
        r"4. Fit `KNeighborsClassifier` in a pipeline with the scaler, choose $k$ by cross-validation grouped by "
        "lot, and compare test-lot accuracy and fail capture with logistic regression.")
    st.markdown("#### When NOT to use it")
    st.markdown(
        "- Hundreds of WS columns: distances lose meaning; reduce first (m22 PCA) or use trees / boosting (m15, m17).\n"
        "- Millions of dies at production test speed: every prediction searches the training set; use a compact "
        "model (m09 Logistic regression, m15 Decision trees) for an inline screen.\n"
        "- Need an explainable screen limit or extrapolation to new conditions: use a parametric model (m09, m12 "
        "LDA / QDA) or a tree rule (m15).")
with st.expander("Other fields using the same DS role", expanded=False):
    st.markdown(
        "- **Recommendation systems**: 'customers similar to you bought...'.\n"
        "- **Medicine**: finding similar past patients to estimate a prognosis.\n"
        "- **Fraud / security**: flagging transactions far from all their nearest normal neighbours.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Set $k = 1$ -> the **train accuracy** metric is 1.000 and the regions in the chart are ragged islands -> "
        "because every training point is its own nearest neighbour, so kNN memorises the noise.\n"
        r"2. Set $k = 150$ -> the regions become a smooth, almost straight split and test accuracy falls -> because "
        r"the vote now averages over a large part of both arcs (underfitting). Values around $k = 10$ to $30$ work best here.\n"
        r"3. Set $k = 15$, the scale factor to 1000 and **untick standardise** -> the regions turn into horizontal "
        "bands and accuracy drops -> because test 2 is now 1000 times larger, so only test 2 counts in the "
        "distance. Tick standardise again and the arcs come back.\n"
        "4. Set extra noise features to 50 -> 'test accuracy (all features)' falls toward 0.5 while the "
        "'2 informative only' metric stays high -> because 50 random tests swamp the 2 useful ones in every "
        "distance. See the right chart at the bottom.\n"
        r"5. Tick distance weights with $k = 5$ -> train accuracy becomes 1.000 -> because each training point gets "
        "infinite weight at distance 0 (closer neighbours count more).")

_chart1, _ctl1, _notes1 = demo_block("13_knn_1")
c1 = c2 = c3 = _ctl1
k = c1.slider("$k$ (number of neighbours)", 1, 150, 15,
              help="How many nearest training points vote. Low k = flexible, ragged regions that chase noise "
                   "(overfitting, train accuracy near 1). High k = smooth regions that can miss the curved shape "
                   "(underfitting). Capped at the number of training points.")
n = c1.slider("number of points", 60, 1500, 400, step=20,
              help="Total number of points (70 % train, 30 % test). More points = denser neighbourhoods, so kNN "
                   "can follow the arcs better and the test accuracy is measured more precisely.")
noise = c1.slider("label noise (arc jitter)", 0.05, 0.6, 0.25, step=0.05,
                  help="Standard deviation of the random jitter added to each point. Higher = the two arcs overlap "
                       "more, so the best possible accuracy falls and a small k overfits more.")
scale = c2.select_slider(r"unit scale factor of test 2, $x_2 \to c\,x_2$", options=[0.01, 0.1, 1, 10, 100, 1000], value=1,
                         help="Multiplies test 2 by this factor, as if it were logged in a different unit (for "
                              r"example mA vs $\mu$A). Without standardising, a large factor makes test 2 dominate the "
                              "distance and a small one makes test 1 dominate. With standardising it has no effect.")
standardise = c2.checkbox("standardise features (StandardScaler)", value=True,
                          help=r"Rescale every feature to $z_j = (x_j - \bar x_j)/s_j$ (mean 0, standard deviation 1, from the training data) "
                               "before computing distances, so each test counts equally whatever its unit. Almost "
                               "always on for kNN.")
distance_w = c2.checkbox(r"distance weights $w_i = 1/d_i$", value=False,
                         help=r"Off: each of the $k$ neighbours has one equal vote. On: each vote is weighted by "
                              r"$w_i = 1/d(x, x_i)$, so the closest neighbours count most. Gives sharper regions and a train "
                              "accuracy of 1.0.")
extra = c3.slider("extra irrelevant noise features", 0, 100, 0,
                  help="Adds this many random columns that carry no information about the class (like logging "
                       "unrelated tests). More = every distance gets noisier and test accuracy (all features) falls "
                       "toward 0.5, a coin flip.")
seed = c3.number_input("Seed", value=0, step=1,
                       help="Random-number seed for the data and the train/test split. Change it to see how much "
                            "results vary by chance.")

rng = np.random.default_rng(int(seed))
t = rng.uniform(0, np.pi, int(n))
lab = rng.integers(0, 2, int(n))
X2 = np.column_stack([np.where(lab == 0, np.cos(t), 1 - np.cos(t)), np.where(lab == 0, np.sin(t), 0.5 - np.sin(t))])
X2 = X2 + rng.normal(0, noise, X2.shape)
X2[:, 1] *= scale
Xfull = np.column_stack([X2, rng.normal(0, 0.5, (int(n), int(extra)))]) if extra else X2
idx_tr, idx_te = train_test_split(np.arange(int(n)), test_size=0.3, random_state=int(seed), stratify=lab)
k_eff = int(min(k, idx_tr.size))


def model():
    knn = KNeighborsClassifier(n_neighbors=k_eff, weights="distance" if distance_w else "uniform")
    return make_pipeline(StandardScaler(), knn) if standardise else knn


m_full = model().fit(Xfull[idx_tr], lab[idx_tr])
m_2d = model().fit(X2[idx_tr], lab[idx_tr])
a1, a2, a3, a4 = st.columns(4)
a1.metric("test accuracy (all features)", f"{m_full.score(Xfull[idx_te], lab[idx_te]):.3f}")
a2.metric("test accuracy (2 informative only)", f"{m_2d.score(X2[idx_te], lab[idx_te]):.3f}")
a3.metric("train accuracy (all features)", f"{m_full.score(Xfull[idx_tr], lab[idx_tr]):.3f}")
a4.metric("features used", f"{Xfull.shape[1]}")
if k_eff < k:
    st.warning(rf"$k$ reduced to the number of training points ($k = {k_eff}$).")
with st.expander("What do these numbers mean?", expanded=False):
    st.markdown(
        "- **test accuracy (all features)**: the share of the 30 % test points classified correctly using test 1, "
        "test 2 and all the extra noise features. Higher is better; 0.5 = a coin flip.\n"
        "- **test accuracy (2 informative only)**: the same model fitted on just test 1 and test 2. The gap to the "
        "first metric is the price of the irrelevant features.\n"
        "- **train accuracy**: accuracy on the training points themselves. A value of 1.000 with a lower test "
        r"accuracy is the sign of overfitting ($k = 1$ or distance weights).\n"
        "- **features used**: 2 informative + the number of extra noise features.")
te_full = float(m_full.score(Xfull[idx_te], lab[idx_te]))
te_2d = float(m_2d.score(X2[idx_te], lab[idx_te]))
tr_full = float(m_full.score(Xfull[idx_tr], lab[idx_tr]))
if tr_full - te_full > 0.1:
    st.warning(f"Train accuracy {tr_full:.3f} is {tr_full - te_full:.3f} above test accuracy {te_full:.3f}: the "
               rf"model is memorising the training points ($k = {k_eff}$"
               + (", distance weights on" if distance_w else "") + "). Try a larger k.")
elif k_eff > 0.25 * idx_tr.size:
    st.warning(rf"$k = {k_eff}$ is more than a quarter of the {idx_tr.size} training points: each vote averages over "
               r"a large part of both arcs, so the regions are over-smoothed. Try a smaller $k$.")
else:
    st.success(f"Train {tr_full:.3f} vs test {te_full:.3f}: a reasonable balance between ragged and over-smooth.")
if not standardise and scale != 1:
    st.warning(rf"Standardising is off and test 2 is scaled $\times {scale}$: test "
               f"{'2' if scale > 1 else '1'} dominates every distance. Tick 'standardise features'.")
if te_2d - te_full > 0.03:
    st.info(f"The {int(extra)} irrelevant features cost {te_2d - te_full:.3f} accuracy ({te_2d:.3f} -> "
            f"{te_full:.3f}): drop features with no signal before using kNN.")

st.markdown(r"**Live equation: the $k$-neighbour vote for one probe point**")
pk1 = pk2 = _ctl1
xk1 = pk1.slider("Probe point: test 1 $x_1$", -1.5, 2.5, 0.5, step=0.05,
                 help="Pick one imaginary device. The page finds its k nearest training points, shows the distance "
                      "and the vote in the equation, and draws the neighbour circle on the chart.")
xk2u = pk2.slider("Probe point: test 2 $x_2$ (before the unit scale factor)", -1.5, 1.5, 0.25, step=0.05,
                  help="Second reading of the probe device, in the original unit; it is multiplied by the unit "
                       "scale factor like the data.")
xk2 = xk2u * scale
knn_2d = m_2d[-1] if standardise else m_2d
sc_2d = m_2d[0] if standardise else None
q_raw = np.array([[xk1, xk2]])
q_sp = sc_2d.transform(q_raw) if standardise else q_raw
dist_k, ind_k = knn_2d.kneighbors(q_sp, n_neighbors=k_eff)
dist_k, ind_k = dist_k[0], ind_k[0]
Xtr2 = X2[idx_tr]
ytr2 = lab[idx_tr]
nb_lab = ytr2[ind_k]
if distance_w:
    wts = 1.0 / np.maximum(dist_k, 1e-12)
    p_vote = float(np.sum(wts * (nb_lab == 1)) / np.sum(wts))
else:
    p_vote = float(np.mean(nb_lab == 1))
p_skl = float(m_2d.predict_proba(q_raw)[0, 1])
r_k = float(dist_k[-1])
nn_raw = Xtr2[ind_k[0]]
mu_s = sc_2d.mean_ if standardise else np.zeros(2)
sd_s = sc_2d.scale_ if standardise else np.ones(2)
zq = (q_raw[0] - mu_s) / sd_s
zn = (nn_raw - mu_s) / sd_s
dsub = (rf"\sqrt{{({val(zq[0], '.2f', 3)} - {val(zn[0], '.2f', 2)})^2 + ({val(zq[1], '.2f', 3)} - {val(zn[1], '.2f', 2)})^2}}"
        rf" = {val(dist_k[0], '.3f', 2)}")
zsym = r"z" if standardise else r"x"
live_equation(
    symbolic=rf"d(x, x_i) = \sqrt{{({zsym}_1 - {zsym}_{{i1}})^2 + ({zsym}_2 - {zsym}_{{i2}})^2}}"
             + (r",\ \ z_j = \frac{x_j - \bar x_j}{s_j}" if standardise else r"\ \ (\text{raw units})")
             + (rf",\qquad \hat P(y = 1 \mid x) = \frac{{\sum_{{i \in N_{{{sym('k', 'k', 0)}}}(x)}} w_i\,\mathbf{{1}}[y_i = 1]}}{{\sum w_i}},\ \ w_i = 1/d_i"
                if distance_w else
                rf",\qquad \hat P(y = 1 \mid x) = \frac{{1}}{{{sym('k', 'k', 0)}}}\sum_{{i \in N_{{{sym('k', 'k', 0)}}}(x)}} \mathbf{{1}}[y_i = 1]"),
    substituted=(rf"\text{{nearest: }} d(x, x_{{(1)}}) = {dsub},\qquad \text{{radius of }} N_k:\ "
                 rf"{sym('r', 'r_k', 1)} = {val(r_k, '.3f', 1)},\qquad "
                 + (rf"\hat P = \frac{{{np.sum(wts * (nb_lab == 1)):.3g}}}{{{np.sum(wts):.3g}}}" if distance_w else
                    rf"\hat P = \frac{{{int(np.sum(nb_lab == 1))}}}{{{val(k_eff, '.0f', 0)}}}")),
    result=rf"\hat P(y = 1 \mid x_1 = {xk1:.2f},\ x_2 = {xk2:.3g}) = {p_vote:.3f}\ \ (\text{{sklearn: }}{p_skl:.3f})"
           + (r"\ \Rightarrow\ \text{class 1}" if p_vote > 0.5 else r"\ \Rightarrow\ \text{class 0}"),
    title="kNN on the 2 informative tests: distance to the nearest training point, the radius that holds k "
          "neighbours, and the vote share" + (" (distances in standardised units)" if standardise else " (raw units)"),
)
param_legend([
    ("k", "number of neighbours that vote", f"{k_eff}", 0),
    ("r_k", "distance to the k-th nearest neighbour = radius of the vermillion circle", f"{r_k:.3f}", 1),
    (r"x_{(1)}", "nearest training point (green line)", f"({nn_raw[0]:.2f},\\ {nn_raw[1]:.3g})", 2),
    ("x", "probe point (purple star)", f"({xk1:.2f},\\ {xk2:.3g})", 3),
    (r"\sum \mathbf{1}[y_i = 1]", "neighbours of class 1 (red) inside the circle", f"{int(np.sum(nb_lab == 1))}", 4),
])
st.caption(r"Move $k$ and watch the blue $k$ in the vote fraction change and the vermillion circle of radius "
           r"$r_k$ grow or shrink in the chart; move the probe sliders and watch the purple star, the green "
           r"nearest-neighbour line and the vote $\hat P$ change.")
use_style()
pad_x, pad_y = 0.5, 0.5 * scale
gx, gy = np.meshgrid(np.linspace(X2[:, 0].min() - pad_x, X2[:, 0].max() + pad_x, 200),
                     np.linspace(X2[:, 1].min() - pad_y, X2[:, 1].max() + pad_y, 200))
G = np.column_stack([gx.ravel(), gy.ravel()])
st.markdown("*In test terms: each dot is one die, the x-axis is its test 1 reading and the y-axis its test 2 "
            "reading (in its own unit), red = class 1 (e.g. fails FT) and blue = class 0 (passes); the background "
            "colour is the fail-risk vote of the k most similar dies.*")
fig, ax = new_figure(rf"Decision regions $\hat P(y = 1 \mid x)$ on the 2 informative tests ($k = {k_eff}$, "
                     f"{'standardised' if standardise else 'raw units'})", r"test 1 $x_1$", rf"test 2 $x_2$ ($\times {scale}$)", figsize=(8, 5.5))
ax.contourf(gx, gy, m_2d.predict_proba(G)[:, 1].reshape(gx.shape), levels=20, cmap="RdBu_r", alpha=0.4)
ax.scatter(*X2[idx_tr].T, c=lab[idx_tr], cmap="RdBu_r", s=10, edgecolors="k", linewidths=0.2, label="train")
ax.scatter(*X2[idx_te].T, c=lab[idx_te], cmap="RdBu_r", s=22, marker="s", edgecolors="k", linewidths=0.4, label="test")
tt = np.linspace(0, 2 * np.pi, 300)
ax.plot(mu_s[0] + sd_s[0] * (zq[0] + r_k * np.cos(tt)), mu_s[1] + sd_s[1] * (zq[1] + r_k * np.sin(tt)),
        color=PARAM_COLORS[1], lw=2.2, label=rf"$N_k$: radius $r_k = {r_k:.2f}$")
ax.scatter(*Xtr2[ind_k].T, s=60, facecolors="none", edgecolors=PARAM_COLORS[1], linewidths=1.5, zorder=5)
ax.plot([xk1, nn_raw[0]], [xk2, nn_raw[1]], color=PARAM_COLORS[2], lw=2, zorder=6)
ax.annotate(r"$d(x, x_{(1)})$", nn_raw, xytext=(6, -12), textcoords="offset points", color=PARAM_COLORS[2], fontsize=10)
ax.plot([xk1], [xk2], "*", color=PARAM_COLORS[3], ms=18, mec="k", zorder=7, label="probe $x$")
ax.annotate(rf"$\hat P = {p_vote:.2f}$, $k = {k_eff}$", (xk1, xk2), xytext=(10, 10), textcoords="offset points",
            color=PARAM_COLORS[3], fontsize=10, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
ax.legend(fontsize=8)
_chart1.pyplot(fig)
plt.close(fig)
_notes1.caption("How to read this chart: x = test 1, y = test 2 (in its scaled unit). Background colour = the kNN vote "
           "share for class 1 (red) vs class 0 (blue), from the model fitted on the 2 informative tests only. Round "
           "dots = training points, squares = test points, coloured by their true class. Good: the colour boundary "
           "follows the gap between the two arcs, with most squares on their own colour. Bad: small islands around "
           r"single points ($k$ too small), one big straight split ($k$ too large), or horizontal / vertical bands (one "
           r"test dominating because of units). Purple star = your probe point, vermillion ring = the region "
           r"holding its $k$ nearest training points (circled), green line = distance to the nearest one. The ring is "
           r"a circle in the distance units the model uses, so it looks like an ellipse in raw units.")

st.subheader("Curse of dimensionality")
dims = np.unique(np.r_[1, 2, 3, 5, 10, 20, 50, 100, 2 + int(extra)])
contrast = []
for d in dims:
    U = rng.random((1001, int(d)))
    dd = np.sqrt(((U[1:] - U[0]) ** 2).sum(1))
    contrast.append((dd.max() - dd.min()) / max(dd.min(), 1e-12))
noise_list = sorted({0, 2, 5, 10, 20, 50, 100, int(extra)})
acc = []
for m_noise in noise_list:
    Xn = np.column_stack([X2, np.random.default_rng(int(seed) + 1).normal(0, 0.5, (int(n), m_noise))]) if m_noise else X2
    acc.append(model().fit(Xn[idx_tr], lab[idx_tr]).score(Xn[idx_te], lab[idx_te]))
fig2, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].loglog(dims, contrast, "o-")
axes[0].axvline(2 + int(extra), color="C3", ls=":", label="your dimension")
axes[0].set(title=r"distance contrast $(d_{\max} - d_{\min})/d_{\min}$, uniform points", xlabel=r"dimension $p$", ylabel="contrast")
axes[0].legend()
axes[1].plot(noise_list, acc, "o-")
axes[1].axvline(int(extra), color="C3", ls=":")
axes[1].axhline(0.5, color="k", ls=":")
axes[1].set(title=rf"test accuracy vs irrelevant features ($k = {k_eff}$)", xlabel="extra noise features", ylabel="accuracy")
plt.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
st.caption("How to read these charts. **Left** (log-log): for 1000 random points in a unit cube of the given "
           r"dimension, $(d_{\max} - d_{\min})/d_{\min}$ (farthest minus nearest distance, over the nearest distance). A high contrast means 'near' and 'far' are "
           "very different, so neighbours mean something. As the dimension grows the curve falls: every point is "
           "about equally far away, so the 'nearest' neighbour is barely nearer. The red dotted line is your "
           "current number of features. **Right**: test accuracy of the current kNN settings as irrelevant noise "
           "features are added. The black dotted line at 0.5 is a coin flip. Good: a flat line near the top. Bad: "
           "a line sliding toward 0.5.")
cur = contrast[int(np.where(dims == 2 + int(extra))[0][0])]
if 2 + int(extra) >= 20:
    st.warning(f"With {2 + int(extra)} features the distance contrast is only {cur:.2f}: nearest and farthest "
               "neighbours are nearly the same distance away, so kNN loses its meaning.")
else:
    st.info(f"With {2 + int(extra)} features the distance contrast is {cur:.2f}: neighbours are still clearly "
            "nearer than the rest. Add more noise features to watch this collapse.")

st.info(r"Things to try: $k = 1$ (train accuracy 1.0, ragged regions) vs $k = 150$ (over-smooth); scale factor 1000 with "
        "standardising off (test 2 dominates every distance, the regions become horizontal bands) then on; add 50 "
        "noise features (accuracy drops toward 0.5 even with scaling); distance weights with small k.")

st.subheader("Key takeaways")
st.markdown(
    r"- kNN stores the training data and classifies by a majority vote of the $k$ closest points. There is no "
    "fitting step, so all the work happens at prediction time.\n"
    r"- $k$ controls flexibility: small $k$ overfits (train accuracy 1.0), large $k$ over-smooths. Choose $k$ on held-out "
    "data.\n"
    "- Distances depend on units: **always standardise** tests recorded in different units.\n"
    "- Irrelevant features ruin distances (the curse of dimensionality). Select the informative tests first.\n"
    "- kNN handles curved boundaries naturally, which a straight-line model cannot.")
st.markdown("**Key formula**")
st.latex(r"d(x, x_i) = \sqrt{\sum_{j=1}^{p} (x_j - x_{ij})^2}, \qquad \hat P(y = c \mid x) = \frac{1}{k}\sum_{i \in N_k(x)} \mathbf{1}[y_i = c]")
st.markdown(
    "- $d(x, x_i)$: the Euclidean (straight-line) distance between a new point $x$ and training point $x_i$.\n"
    "- $p$: the number of features (tests); $x_j$ and $x_{ij}$: the value of test $j$ for the new and the training "
    "point.\n"
    "- $N_k(x)$: the set of the $k$ training points with the smallest distance to $x$.\n"
    "- $\\mathbf{1}[y_i = c]$: 1 if neighbour $i$ belongs to class $c$, else 0, so $\\hat P$ is the vote share. "
    "With distance weights, each vote is weighted by $1/d$ instead of counting 1.")
st.markdown("**Go deeper:** `modules/b1_linear/m13_knn/lesson.ipynb`")
module_nav("m13_knn")
