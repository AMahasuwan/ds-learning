"""m39 Graph neural networks: adjacency / Laplacian of a toy netlist, GCN propagation with a live equation,
message passing on a wafer die-neighbour graph (FT-fail prediction vs m13 kNN and m25 NNR), over-smoothing on a netlist.
NumPy + scikit-learn only (no TensorFlow on reruns): the trained TF GCN lives in the m39 lesson."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dslearn.data_m39_m40 import block_adjacency, netlist_graph, norm_adj, wafer_die_graph  # noqa: E402
from dslearn.live_eq import PARAM_COLORS, live_equation, param_legend, sym, val  # noqa: E402
from dslearn.plotting import use_style  # noqa: E402
from dslearn.trace import render_trace  # noqa: E402
from dslearn.ui import callout, key_formula, module_nav, page_header, step_card  # noqa: E402
from dslearn.ui import demo_block  # noqa: E402
page_header("m39_gnn", "m39 Graph neural networks (GNN) explorer")
with st.expander("What is this?", expanded=True):
    st.markdown(
        "A **graph neural network** works on data whose rows are connected: nets that share a device in a netlist, "
        "dies that touch each other on a wafer. Next to the usual feature table $X$ (one row per net or die) it uses "
        r"the **adjacency matrix** $A$ ($A_{ij} = 1$ when $i$ and $j$ are connected). One **GCN layer** lets every "
        "node take a degree-weighted average of its neighbours' features and its own, then applies a learned weight "
        r"matrix shared by all nodes: $H' = \sigma(\hat A H W)$ with $\hat A = \tilde D^{-1/2}(A + I)\tilde D^{-1/2}$. "
        "Two layers let a node see two hops away.\n\n"
        "Why it helps: a single die's WS leakage is a noisy view of a clustered defect; the average over its 8 "
        "neighbours is much less noisy. Why it can hurt: after many rounds every node holds the same average "
        "(**over-smoothing**), and on a graph whose neighbours do not share the label the average only dilutes "
        "the signal.\n\n"
        "**Analogy:** a rumour network. After one round each person knows their friends' average opinion; after "
        "many rounds everyone has the same opinion.\n\n"
        "**The data here.** A 6-net toy netlist; `wafer_die_graph`: 8 wafers x 441 dies, FT fails driven by a hidden "
        "clustered defect field that the WS tests see only through noise; `netlist_graph`: 400 nets in 8 blocks, "
        "nets within 2 hops of 3 defect roots are faulty, each with a weak IDDQ / delay signature.")
with st.expander("How to use this page", expanded=False):
    st.markdown(
        r"1. Step 1: raise the **self-loop weight** $s$ from 1 to 4 -> the diagonal of $\hat A$ grows and the "
        "neighbour weights shrink -> the node trusts its own reading more. Pick net 2 -> the live equation shows its "
        "new value as a weighted sum of nets 0-3.\n"
        "2. Step 2: move **propagation steps K** from 0 to 2 -> the leakage map turns from noise into blobs that "
        "match the FT fails, and the test-wafer AUC rises -> neighbours average away the test noise.\n"
        "3. Keep raising K to 15 -> the blobs spread and fade and the AUC drops -> over-smoothing.\n"
        "4. Step 3: lower the **fault signal** to 0.4 -> the own-feature AUC falls towards 0.5 but the graph "
        "model still finds the faulty nets -> pooling over a connected group adds evidence.\n"
        "5. Step 3: tick **rewire at random** -> the graph no longer matches the labels and propagation makes things "
        "worse (heterophily).\n"
        "6. Step 4: compare the table: graph models vs die-by-die, m13 kNN in test space and the m25 residual.")
use_style()
TOY_EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (3, 5)]
TOY_X = np.array([1.0, 0.9, 1.1, -0.2, 0.1, -0.4])
TOY_POS = np.array([[0, 1], [-0.8, 0.3], [0.6, 0.2], [0.2, -0.8], [-0.6, -1.6], [1.0, -1.6]])
@st.cache_data
def toy_A():
    A = np.zeros((6, 6))
    for i, j in TOY_EDGES:
        A[i, j] = A[j, i] = 1.0
    return A
@st.cache_resource
def wafer_data():
    df = wafer_die_graph(n_wafers=8, seed=0)
    F = df.attrs["features"]
    X = df[F].to_numpy()
    w = df["wafer"].to_numpy()
    tr = w <= 4
    Z = (X - X[tr].mean(0)) / X[tr].std(0)
    A = block_adjacency(df, 8)
    return df, Z, A
@st.cache_data
def wafer_curve(s: float):
    df, Z, A = wafer_data()
    y, w = df["ft_fail"].to_numpy(), df["wafer"].to_numpy()
    tr, te = w <= 4, w >= 6
    Ah = norm_adj(A, s)
    H, aucs, smooth = Z.copy(), [], [Z[:, 2].copy()]
    for K in range(16):
        if K:
            H = Ah @ H
            smooth.append(H[:, 2].copy())
        F = np.c_[Z, H] if K else Z
        m = LogisticRegression(max_iter=2000).fit(F[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(F[te])[:, 1]))
    return np.array(aucs), np.array(smooth)
@st.cache_data
def wafer_baselines():
    df, Z, A = wafer_data()
    y, w = df["ft_fail"].to_numpy(), df["wafer"].to_numpy()
    tr, te = w <= 4, w >= 6
    out = {}
    m = LogisticRegression(max_iter=2000).fit(Z[tr], y[tr])
    out["own tests (logistic, die by die)"] = roc_auc_score(y[te], m.predict_proba(Z[te])[:, 1])
    knn = KNeighborsClassifier(25).fit(Z[tr], y[tr])
    out["m13 kNN in test space (k = 25)"] = roc_auc_score(y[te], knn.predict_proba(Z[te])[:, 1])
    deg = np.asarray(A.sum(1)).ravel()
    nb = (A @ Z) / deg[:, None]
    F = np.c_[Z, nb]
    m = LogisticRegression(max_iter=2000).fit(F[tr], y[tr])
    out["m13 own + 8-neighbour mean"] = roc_auc_score(y[te], m.predict_proba(F[te])[:, 1])
    # m25 NNR: leakage minus the median of the 5x5 neighbourhood, robust z
    res = np.zeros(len(df))
    for _, g in df.groupby("wafer"):
        pos = {(a, b): i for i, a, b in zip(g.index, g["x"], g["y"])}
        v = df["log_ileak"].to_numpy()
        for i, a, b in zip(g.index, g["x"], g["y"]):
            idx = [pos[(a + dx, b + dy)] for dx in range(-2, 3) for dy in range(-2, 3)
                   if (dx or dy) and (a + dx, b + dy) in pos]
            res[i] = v[i] - np.median(v[idx])
    out["m25 NNR leakage residual (score)"] = roc_auc_score(y[te], res[te])
    Ah = norm_adj(A)
    F = np.c_[Z, Ah @ (Ah @ Z)]
    m = LogisticRegression(max_iter=2000).fit(F[tr], y[tr])
    out["SGC: own + A_hat^2 X (logistic)"] = roc_auc_score(y[te], m.predict_proba(F[te])[:, 1])
    out["(ceiling) true defect field"] = roc_auc_score(y[te], df["defect_field"].to_numpy()[te])
    return out
@st.cache_data
def netlist_curve(signal: float, label_rate: float, rewire: bool):
    g = netlist_graph(signal=signal, seed=0)
    A, y = g["A"], g["y"]
    n = len(y)
    if rewire:
        pm = np.random.default_rng(11).permutation(n)
        A = A[np.ix_(pm, pm)]
    X = (g["X"] - g["X"].mean(0)) / g["X"].std(0)
    lab = np.random.default_rng(0).uniform(size=n) < label_rate
    Ah = norm_adj(A)
    Lp = np.eye(n) - Ah
    H, aucs, energy = X.copy(), [], []
    for K in range(21):
        if K:
            H = Ah @ H
        energy.append(float(np.trace(H.T @ Lp @ H) / (H ** 2).sum()))
        m = LogisticRegression(max_iter=2000).fit(H[lab], y[lab])
        aucs.append(roc_auc_score(y[~lab], m.predict_proba(H[~lab])[:, 1]))
    iu, ju = np.nonzero(np.triu(A, 1))
    return np.array(aucs), np.array(energy), float(np.mean(y[iu] == y[ju])), float(y.mean())
# ---------------------------------------------------------------- step 1
with step_card("The propagation matrix of a 6-net netlist", 1):
    st.markdown(
        "Nets 0-2 share devices and all read high; nets 3-5 read low. The GCN propagation matrix $\\hat A$ decides "
        "how much each net listens to every other net. The self-loop weight $s$ sets how much a net keeps of its own "
        "reading; $s = 1$ is the standard GCN.")
    _chart1, _ctl1, _notes1 = demo_block("39_gnn_1")
    c1 = c2 = _ctl1
    s_toy = c1.slider("self-loop weight s", 0.0, 4.0, 1.0, step=0.25,
                      help="How much a net trusts its own reading vs its neighbours. 0 = only the neighbours (the "
                           "node forgets itself), 1 = standard GCN, larger = mostly itself. Recommended: 1; raise "
                           "it when the node's own test is much more precise than its neighbours'.")
    node = c2.selectbox("net to inspect", list(range(6)), index=2,
                        help="The live equation shows this net's value after one round of message passing.")
    A6 = toy_A()
    Ah6 = norm_adj(A6, s_toy) if s_toy > 0 else norm_adj(A6 + 1e-12 * np.eye(6), 0.0)
    out6 = Ah6 @ TOY_X
    nbrs = [j for j in range(6) if A6[node, j] > 0 or j == node]
    d_t = A6.sum(1) + s_toy
    terms_sym = " + ".join(rf"\hat A_{{{node}{j}}}\,x_{{{j}}}" for j in nbrs)
    terms_val = " + ".join(rf"{val(Ah6[node, j], '.3f', 0)}\cdot{val(TOY_X[j], '.2f', 1)}" for j in nbrs)
    live_equation(
        symbolic=rf"h_{{{node}}}' = \sum_{{j\in N({node})\cup\{{{node}\}}}} \frac{{\tilde A_{{{node}j}}}}"
                 rf"{{\sqrt{{\tilde d_{{{node}}}\tilde d_j}}}}\,x_j = {terms_sym},\quad \tilde A = A + {sym('s', 's', 2)}I",
        substituted=rf"h_{{{node}}}' = {terms_val}",
        result=rf"h_{{{node}}}' = {out6[node]:.3f}\quad(\text{{own reading }} x_{{{node}}} = {TOY_X[node]:.2f},\ "
               rf"s = {s_toy:.2f},\ \tilde d_{{{node}}} = {d_t[node]:.2f})",
        title="One GCN propagation step for the selected net (weights W = 1, no activation)")
    param_legend([(r"\hat A_{ij}", "how much net i listens to net j (degree-normalised edge weight)",
                   f"{Ah6[node, nbrs[0]]:.3f}", 0),
                  ("x_j", "IDDQ signature of net j (noise sd about 1)", f"{TOY_X[nbrs[0]]:.2f}", 1),
                  ("s", "self-loop weight (trust in the net's own reading)", f"{s_toy:.2f}", 2)])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, vals, ttl in [(axes[0], TOY_X, "raw signature x"), (axes[1], out6, r"after one round: $\hat A x$")]:
        for i, j in TOY_EDGES:
            ax.plot(*TOY_POS[[i, j]].T, color="grey", lw=1.5, zorder=1)
        ax.scatter(*TOY_POS.T, c=vals, cmap="coolwarm", vmin=-1.2, vmax=1.2, s=700, zorder=2, edgecolors="k")
        for k in range(6):
            ax.text(*TOY_POS[k], f"{k}\n{vals[k]:.2f}", ha="center", va="center", fontsize=8)
        ax.scatter(*TOY_POS[node], s=1100, facecolors="none", edgecolors=PARAM_COLORS[0], lw=2.5, zorder=3)
        ax.set_title(ttl)
        ax.axis("off")
    plt.tight_layout()
    _chart1.pyplot(fig)
    plt.close(fig)
    _notes1.caption("How to read this chart: each circle is a net, its colour and number its value; grey lines are "
               "edges (shared devices). The blue ring marks the selected net. Left: the raw readings. Right: after "
               "one GCN round every net holds a weighted mean of itself and its neighbours: the high group stays "
               "high, net 3 (between the groups) moves towards the middle.")
    ev = np.linalg.eigvalsh(Ah6)
    c3, c4 = st.columns(2)
    c3.dataframe(pd.DataFrame(Ah6, columns=[f"net {j}" for j in range(6)], index=[f"net {i}" for i in range(6)]).round(3),
                 width="stretch")
    c4.markdown(f"Eigenvalues of $\\hat A$: {', '.join(f'{e:.3f}' for e in ev[::-1])}. "
                "The largest is 1 (its eigenvector is proportional to the square root of the degree): repeated "
                "propagation converges to it, which is over-smoothing (Step 2).")
# ---------------------------------------------------------------- step 2
with step_card("Message passing on a wafer: FT-fail prediction on new wafers", 2):
    st.markdown(
        "Every die is connected to its 8 grid neighbours (one graph per wafer, no edges between wafers). We propagate "
        r"the standardised WS tests $K$ times, $H_K = \hat A^K X$, and fit a logistic regression on $[X, H_K]$ "
        "(this is SGC, the GCN without hidden non-linearities). Train wafers 0-4, test wafers 6-7.")
    _chart2, _ctl2, _notes2 = demo_block("39_gnn_2")
    c1 = c2 = c3 = _ctl2
    K = c1.slider("propagation steps K", 0, 15, 2,
                  help="How many hops each die listens to. 0 = die by die. Recommended 2 (a 2-layer GCN): enough to "
                       "average the 8 + 16 nearest dies; much more smooths the defect clusters away.")
    s_w = c2.slider("self-loop weight s (wafer)", 0.5, 4.0, 1.0, step=0.5,
                    help="Trust in the die's own tests vs its neighbours. 1 = standard GCN.")
    w_show = c3.selectbox("test wafer to show", [6, 7], help="Both wafers were never used in training.")
    aucs, smooth = wafer_curve(s_w)
    df, Z, A = wafer_data()
    mk = (df["wafer"] == w_show).to_numpy()
    lam_mix = 1.0 / (1.0 + 8.0 / s_w)
    live_equation(
        symbolic=rf"H_{{{sym('K', 'K', 0)}}} = \hat A^{{{sym('K', 'K', 0)}}} X,\qquad \hat A_{{ii}} = "
                 rf"\frac{{{sym('s', 's', 2)}}}{{d_i + {sym('s', 's', 2)}}}",
        substituted=rf"H_{{{val(K, '.0f', 0)}}} = \hat A^{{{val(K, '.0f', 0)}}} X,\qquad \hat A_{{ii}} = "
                    rf"\frac{{{val(s_w, '.1f', 2)}}}{{8 + {val(s_w, '.1f', 2)}}} = {lam_mix:.3f}\ \text{{(inner die)}}",
        result=rf"\text{{AUC on wafers 6-7}} = {aucs[K]:.3f}\quad(K = 0:\ {aucs[0]:.3f},\ \text{{best }} K = "
               rf"{int(np.argmax(aucs))}:\ {aucs.max():.3f})",
        title="Propagation on the die-neighbour graph")
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1, 1.3]})
    for ax, v, ttl, cm in [(axes[0], df["defect_field"].to_numpy(), "hidden defect field", "viridis"),
                           (axes[1], smooth[K], f"leakage after K = {K}", "viridis"),
                           (axes[2], df["ft_fail"].to_numpy().astype(float), "FT result (red = fail)", "Reds")]:
        ax.scatter(df.loc[mk, "x"], df.loc[mk, "y"], c=v[mk], cmap=cm, s=22, marker="s")
        ax.set(title=ttl, aspect="equal")
        ax.axis("off")
    axes[3].plot(range(16), aucs, "o-", color=PARAM_COLORS[0])
    axes[3].axvline(K, color=PARAM_COLORS[0], ls=":")
    axes[3].set(xlabel="K", ylabel="ROC-AUC, wafers 6-7", title="Smoothing helps, then hurts")
    plt.tight_layout()
    _chart2.pyplot(fig)
    plt.close(fig)
    _notes2.caption("How to read this chart: the first three maps show the selected test wafer, one square per die. "
               "The hidden field (left) is what causes FT fails; the second map is the WS leakage after K rounds of "
               "neighbour averaging (K = 0: raw, noisy); the third map shows the actual FT fails. Good: the second "
               "map looks like the first. The right panel is the test AUC against K: it rises while noise is "
               "averaged away and falls once the clusters themselves are smoothed out (over-smoothing).")
# ---------------------------------------------------------------- step 3
with step_card("Netlist: faulty-net classification and over-smoothing", 3):
    st.markdown(
        "400 nets, only a share of them labelled (confirmed by failure analysis). Faulty nets come in connected "
        r"groups, so propagation pools a weak signature over each group. The normalised Dirichlet energy "
        r"$E_K = \operatorname{tr}(H_K^\top(I - \hat A)H_K)/\|H_K\|^2$ measures how different neighbouring nets "
        "still are: it falls to 0 as everything becomes equal.")
    _chart3, _ctl3, _notes3 = demo_block("39_gnn_3")
    c1 = c2 = c3 = _ctl3
    sig = c1.slider("fault signal (sd units)", 0.2, 2.0, 0.9, step=0.1,
                    help="Strength of the IDDQ signature on a faulty net relative to the test noise (1 sd). Below "
                         "1, a single net is hard to call on its own.")
    lr_ = c2.slider("share of nets labelled", 0.05, 0.6, 0.2, step=0.05,
                    help="Semi-supervised setting: only these nets have a known label; the AUC is judged on the rest.")
    rewire = c3.checkbox("rewire at random (wrong graph)", value=False,
                         help="Keep every net's features and label but connect it to random nets: the graph no "
                              "longer agrees with the labels (heterophily).")
    K3 = _ctl3.slider("propagation steps K (netlist)", 0, 20, 2, help="Hops each net listens to. Recommended 2.")
    a3, e3, h3, pi3 = netlist_curve(sig, lr_, rewire)
    m1, m2, m3 = st.columns(3)
    m1.metric("AUC at this K", f"{a3[K3]:.3f}", f"{a3[K3] - a3[0]:+.3f} vs own features")
    m2.metric("edge homophily", f"{h3:.3f}", f"{h3 - (pi3 ** 2 + (1 - pi3) ** 2):+.3f} vs random labels")
    m3.metric("Dirichlet energy", f"{e3[K3]:.4f}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].plot(range(21), a3, "o-", color=PARAM_COLORS[1])
    axes[0].axvline(K3, color=PARAM_COLORS[1], ls=":")
    axes[0].set(xlabel="K", ylabel="ROC-AUC on unlabelled nets", title="Accuracy vs propagation")
    axes[1].semilogy(range(21), e3, "o-", color=PARAM_COLORS[2])
    axes[1].axvline(K3, color=PARAM_COLORS[2], ls=":")
    axes[1].set(xlabel="K", ylabel="normalised Dirichlet energy", title="Over-smoothing: nets become alike")
    plt.tight_layout()
    _chart3.pyplot(fig)
    plt.close(fig)
    _notes3.caption("How to read this chart: left, the AUC of a logistic regression on the propagated features for each "
               "K (K = 0 = the nets' own signatures). Right, the Dirichlet energy on a log scale: every step makes "
               "neighbouring nets more alike. Good graph: a clear AUC peak at K = 2-3. Wrong graph (rewired): the "
               "curve falls from K = 0 on.")
    if rewire:
        callout("warning", "Rewired graph: homophily is at the random level, so averaging over neighbours only "
                           "dilutes each net's own signal. Check homophily before trusting a GNN.")
# ---------------------------------------------------------------- step 4
with step_card("Comparison with earlier modules (wafers 6-7)", 4):
    res = wafer_baselines()
    tab = pd.Series(res, name="ROC-AUC on wafers 6-7").to_frame()
    st.dataframe(tab.round(3), width="stretch")
    st.caption("How to read this table: higher is better; the ceiling row is the AUC of the hidden defect field "
               "itself (no model can see it). The 2-layer GCN trained with TensorFlow on the GPU in the lesson "
               "reaches about the same AUC as SGC on this data (lesson Part 8).")
    key_formula(r"H^{(l+1)} = \sigma\!\left(\tilde D^{-1/2}(A + I)\tilde D^{-1/2} H^{(l)} W^{(l)}\right)",
                "One GCN layer: a degree-weighted mean of each node and its neighbours, then a weight matrix "
                "shared by all nodes and a non-linearity.")
    st.markdown(
        "- **m13 kNN in test space** looks for dies with similar *readings*, wherever they are on the wafer: the "
        "physical neighbourhood is what carries the clustered defect.\n"
        "- **m13 neighbour mean** and **SGC** use the wafer graph; a GCN learns the same thing with learned weights.\n"
        "- **m25 NNR** subtracts the neighbourhood (a high-pass filter): ideal for a die that disagrees with good "
        "neighbours, poor for a bad neighbourhood. Use it as an extra feature, not instead of the graph model.")
# ---------------------------------------------------------------- trace
with st.expander("Trace: this module → data science → electronics", expanded=True):
    render_trace("m39 Graph neural networks", [
        {"concept": r"Adjacency, degree and Laplacian $L = D - A$",
         "formula": r"x^\top L x = \tfrac12\sum_{ij}A_{ij}(x_i - x_j)^2",
         "ds_role": "Relational / graph feature engineering",
         "ds_detail": "Turns 'who is connected to whom' into matrices: neighbour means, smoothness, connected "
                      "components and spectral clusters become features or checks.",
         "elec": "Netlist connectivity analysis",
         "elec_detail": "Data: nets as nodes, shared devices as edges (from the layout or schematic netlist). "
                        "Decision: which nets form connected logic cones for diagnosis. Pitfall: global nets "
                        "(clock, VDD) connect everything; drop them from the graph."},
        {"concept": r"GCN layer $H' = \sigma(\hat A H W)$",
         "formula": r"\hat A = \tilde D^{-1/2}(A+I)\tilde D^{-1/2}",
         "ds_role": "Node classification on graphs",
         "ds_detail": "Learns a shared transformation of each node's neighbourhood; semi-supervised (few labels) "
                      "and inductive (new graphs) prediction.",
         "elec": "Classify faulty nets from diagnosis signatures",
         "elec_detail": "Data: per-net IDDQ / delay signatures, a few nets confirmed by physical failure analysis. "
                        "Decision: which nets to send to PFA next. Pitfall: check homophily first; a GCN on a wrong "
                        "graph is worse than no graph."},
        {"concept": r"Message passing on a die-neighbour graph",
         "formula": r"h_i' = \sum_{j\in N(i)\cup\{i\}} \hat A_{ij} h_j W",
         "ds_role": "Spatial prediction / spatial smoothing",
         "ds_detail": "Combines a unit's own measurements with its neighbours'; the learned version of m13 "
                      "neighbourhood smoothing, the opposite of the m25 residual.",
         "elec": "Die-level FT-fail prediction from WS + wafer neighbours",
         "elec_detail": "Data: WS parametrics per die with x/y, FT pass/fail matched back by die id. Decision: "
                        "screen or downgrade dies in bad neighbourhoods. Pitfall: split by wafer or lot; a random "
                        "die split leaks labels through the neighbours."},
        {"concept": r"Over-smoothing $\hat A^K X \to u_1u_1^\top X$",
         "formula": r"E_K = \operatorname{tr}(H_K^\top(I-\hat A)H_K)/\|H_K\|^2 \to 0",
         "ds_role": "Model capacity / depth selection",
         "ds_detail": "Deeper is not better on graphs: choose the number of layers like a smoothing bandwidth, "
                      "by validation.",
         "elec": "Choose the neighbourhood radius",
         "elec_detail": "Data: the same wafer graph. Decision: 1-3 hops matches typical defect cluster sizes "
                        "(a few dies). Pitfall: many hops wash out small clusters and edge effects."},
    ])
    st.markdown("#### Try it on your own data")
    st.markdown(
        "1. From the WS STDF parquet take one row per die with x, y, wafer and the parametric tests; match the FT "
        "result back by die id (wafer-map-plot locator tests).\n"
        "2. Check that the FT fails cluster: edge homophily of the 8-neighbour graph above the random level "
        r"$\pi^2 + (1-\pi)^2$, or a permutation test (lesson Part 4).\n"
        "3. Standardise the tests with the training wafers, build `block_adjacency` and `norm_adj`, and start with "
        r"SGC: logistic regression or boosting on $[X, \hat A^2 X]$.\n"
        "4. Only then train a 2-layer GCN (lesson Part 6); validate by wafer or lot, never by random die.\n"
        "5. Add the m25 neighbour residual as a feature to catch the single bad die among good neighbours.")
module_nav("m39_gnn")
