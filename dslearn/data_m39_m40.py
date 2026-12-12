"""Seeded synthetic data for m39 (graph neural networks) and m40 (deep learning for tabular data).
Kept separate from dslearn/data.py so the Block 5 modules can be built in parallel.
Graphs:
    wafer_die_graph   several wafers of dies, FT fails driven by a spatially clustered defect field
    die_adjacency     8- or 4-neighbour adjacency of the dies of one wafer
    netlist_graph     a circuit netlist as a graph of nets (blocks of densely connected nets), faulty nets labelled
    norm_adj          D^-1/2 (A + s I) D^-1/2, the GCN propagation matrix
Tabular:
    ws_ft_categorical WS numeric tests plus categorical tester / probe-card / site columns with FT fail truth
"""
from __future__ import annotations
import numpy as np
__all__ = ["wafer_die_graph", "die_adjacency", "block_adjacency", "netlist_graph", "norm_adj",
           "laplacian", "ws_ft_categorical"]
def _solve_b0(eta: np.ndarray, rate: float) -> float:
    """Intercept b0 such that mean(sigmoid(b0 + eta)) = rate (bisection)."""
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(mid + eta)))) < rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
def wafer_die_graph(radius: int = 12, n_wafers: int = 6, n_blobs: int = 3, blob_strength: float = 3.0,
                    fail_rate: float = 0.10, seed: int = 0):
    """Dies of several wafers whose FT fails cluster in space (m39 die-neighbour graph).
    Every wafer has dies on the integer grid x**2 + y**2 <= radius**2. A hidden defect field
    F = sum of n_blobs Gaussian blobs (centre random, width 2-4 dies) + a weak edge ring (r/R)**4 * 0.6
    drives the FT fail log-odds; the WS tests only see it through noise:
        log_ileak = -1 + 0.25 F + 0.06 z_leak + N(0, 0.15)  (leakage, log10 nA; z_leak = die's own leakage)
        vref_mv   = 1200 + 3 F + N(0, 4.0)               (reference voltage)
        iq_ua     = 50 + 0.5 (vref - 1200) + N(0, 1.5)   (quiescent current, follows vref)
        vos_uv    = N(0, 30)                             (offset, no signal)
        eta       = b0 + blob_strength * F + 0.6 z_leak  (FT fail log-odds)
    So a single die's tests are a noisy view of F, and averaging over its neighbours removes the noise:
    exactly what message passing does. Columns: wafer, x, y, r, vref_mv, iq_ua, log_ileak, vos_uv,
    defect_field (the truth, never a feature), ft_fail. df.attrs["features"] lists the 4 WS tests.
    """
    import pandas as pd
    if radius < 3 or n_wafers < 1 or not 0.0 < fail_rate < 1.0:
        raise ValueError("need radius >= 3, n_wafers >= 1 and 0 < fail_rate < 1")
    rng = np.random.default_rng(seed)
    g = np.arange(-radius, radius + 1)
    gx, gy = np.meshgrid(g, g)
    keep = gx ** 2 + gy ** 2 <= radius ** 2
    xs, ys = gx[keep], gy[keep]
    rr = np.sqrt(xs ** 2 + ys ** 2) / radius
    parts = []
    for w in range(n_wafers):
        F = 0.6 * rr ** 4
        for _ in range(n_blobs):
            ang, rad = rng.uniform(0, 2 * np.pi), radius * 0.75 * np.sqrt(rng.uniform())
            cx, cy = rad * np.cos(ang), rad * np.sin(ang)
            s, amp = rng.uniform(2.0, 4.0), rng.uniform(0.7, 1.3)
            F = F + amp * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * s ** 2))
        n = len(xs)
        z_leak = rng.normal(0.0, 1.0, n)
        vref = 1200.0 + 3.0 * F + rng.normal(0.0, 4.0, n)
        parts.append(pd.DataFrame({
            "wafer": w, "x": xs, "y": ys, "r": rr, "vref_mv": vref,
            "iq_ua": 50.0 + 0.5 * (vref - 1200.0) + rng.normal(0.0, 1.5, n),
            "log_ileak": -1.0 + 0.25 * F + 0.06 * z_leak + rng.normal(0.0, 0.15, n), "vos_uv": rng.normal(0.0, 30.0, n),
            "defect_field": F, "_eta": blob_strength * F + 0.6 * z_leak}))
    df = pd.concat(parts, ignore_index=True)
    b0 = _solve_b0(df["_eta"].to_numpy(), fail_rate)
    p = 1.0 / (1.0 + np.exp(-(b0 + df["_eta"].to_numpy())))
    df["ft_fail"] = (rng.uniform(size=len(df)) < p).astype(int)
    df = df.drop(columns="_eta")
    df.attrs["features"] = ["vref_mv", "iq_ua", "log_ileak", "vos_uv"]
    df.attrs["b0"] = b0
    return df
def die_adjacency(x, y, connectivity: int = 8) -> np.ndarray:
    """Dense 0/1 adjacency of dies on one wafer: neighbours differ by at most 1 in x and y (8) or by 1 in one (4)."""
    x, y = np.asarray(x, int), np.asarray(y, int)
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    dx, dy = np.abs(x[:, None] - x[None, :]), np.abs(y[:, None] - y[None, :])
    if connectivity == 8:
        A = (np.maximum(dx, dy) == 1)
    else:
        A = (dx + dy == 1)
    return A.astype(float)
def block_adjacency(df, connectivity: int = 8):
    """Sparse (scipy CSR) block-diagonal die adjacency over all wafers of ``df`` (no edges between wafers)."""
    from scipy import sparse
    blocks = [sparse.csr_matrix(die_adjacency(g["x"], g["y"], connectivity)) for _, g in df.groupby("wafer", sort=True)]
    return sparse.block_diag(blocks, format="csr")
def norm_adj(A, self_loop: float = 1.0):
    """GCN propagation matrix  D^-1/2 (A + s I) D^-1/2  with D the degree matrix of A + s I. Dense or scipy sparse."""
    from scipy import sparse
    if sparse.issparse(A):
        At = A + self_loop * sparse.identity(A.shape[0], format="csr")
        d = np.asarray(At.sum(1)).ravel()
        dinv = sparse.diags(1.0 / np.sqrt(d))
        return (dinv @ At @ dinv).tocsr()
    At = np.asarray(A, float) + self_loop * np.eye(len(A))
    d = At.sum(1)
    dinv = 1.0 / np.sqrt(d)
    return At * dinv[:, None] * dinv[None, :]
def laplacian(A, normalised: bool = False) -> np.ndarray:
    """L = D - A, or the normalised L_sym = I - D^-1/2 A D^-1/2 (isolated nodes get a 0 row)."""
    A = np.asarray(A, float)
    d = A.sum(1)
    if not normalised:
        return np.diag(d) - A
    dinv = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
    return np.eye(len(A)) * (d > 0) - A * dinv[:, None] * dinv[None, :]
def netlist_graph(n_blocks: int = 8, nets_per_block: int = 50, p_in: float = 0.08, p_out: float = 0.003,
                  n_roots: int = 3, hops: int = 2, signal: float = 0.9, seed: int = 0) -> dict:
    """A circuit netlist as a graph of nets (m39 node classification of faulty nets).
    Nodes = nets; an edge joins two nets that share a device (a gate's input and output net). Nets come in
    n_blocks functional blocks: edges inside a block with probability p_in (plus a ring so every net is
    connected), between blocks with p_out. A defect sits on n_roots root nets; every net within ``hops`` edges
    of a root is "faulty" (its logic cone is disturbed). Node features (per net, standardised later):
        sig_iddq   = signal * faulty + N(0, 1)          (IDDQ / delay signature from diagnosis patterns)
        sig_delay  = 0.6 * signal * faulty + N(0, 1)
        log_fanout = log(1 + degree) + N(0, 0.1)
        cap_ff     = 2 + 0.3 degree + N(0, 0.5)          (routing capacitance, no fault signal)
    A single net's signature is weak (signal < 1 sd); the faulty nets form connected groups, so pooling the
    signature over neighbours makes them visible. Returns dict: A (dense n x n), X (n x 4), y (0/1),
    block, roots, feature_names, hop_dist (BFS distance to the nearest root, large if unreachable).
    """
    if n_blocks < 1 or nets_per_block < 4 or n_roots < 1 or hops < 0:
        raise ValueError("bad netlist settings")
    rng = np.random.default_rng(seed)
    n = n_blocks * nets_per_block
    block = np.repeat(np.arange(n_blocks), nets_per_block)
    same = block[:, None] == block[None, :]
    P = np.where(same, p_in, p_out)
    U = rng.uniform(size=(n, n))
    A = np.triu(U < P, 1)
    for b in range(n_blocks):
        idx = np.arange(b * nets_per_block, (b + 1) * nets_per_block)
        A[idx, np.roll(idx, -1)] = True
    A = np.triu(A | A.T, 1)
    A = (A | A.T).astype(float)
    np.fill_diagonal(A, 0.0)
    roots = rng.choice(n, size=n_roots, replace=False)
    dist = np.full(n, 10 ** 6)
    dist[roots] = 0
    frontier = list(roots)
    while frontier:
        nxt = []
        for i in frontier:
            for j in np.flatnonzero(A[i]):
                if dist[j] > dist[i] + 1:
                    dist[j] = dist[i] + 1
                    nxt.append(j)
        frontier = nxt
    y = (dist <= hops).astype(int)
    deg = A.sum(1)
    X = np.column_stack([signal * y + rng.normal(0, 1, n), 0.6 * signal * y + rng.normal(0, 1, n),
                         np.log1p(deg) + rng.normal(0, 0.1, n), 2.0 + 0.3 * deg + rng.normal(0, 0.5, n)])
    return {"A": A, "X": X, "y": y, "block": block, "roots": roots, "hop_dist": dist,
            "feature_names": ["sig_iddq", "sig_delay", "log_fanout", "cap_ff"]}
def ws_ft_categorical(n: int = 4000, n_cards: int = 24, card_sd: float = 0.9, fail_rate: float = 0.08,
                      seed: int = 0):
    """WS numeric tests + categorical tester / probe card / site columns with an FT fail truth (m40 embeddings).
    Columns: lot (A-F), tester (T1-T4), probe_card (C00..C{n_cards-1}, one card per die drawn at random),
    site (0-3), vref_ws_mv, ileak_ws_na (log-normal), vos_ws_uv, idd_ws_ma, ft_fail.
    Truth (z = standardised input):
        eta = b0 + 0.8 z_vref**2 + 1.2 z_leak [site == 3] + 1.5 [idd > 5.45] + card_effect[card] + 0.3 [tester == T4]
    card_effect ~ N(0, card_sd): some probe cards cause FT fails (bent needles -> damaged pads). df.attrs:
    "card_effect" (list of floats), "rule" (text). Example: df = ws_ft_categorical(4000, seed=0)
    """
    import pandas as pd
    if n < 200 or n_cards < 2 or not 0.0 < fail_rate < 1.0:
        raise ValueError("need n >= 200, n_cards >= 2 and 0 < fail_rate < 1")
    rng = np.random.default_rng(seed)
    card_eff = rng.normal(0.0, card_sd, n_cards)
    lot = rng.choice(np.array(list("ABCDEF")), size=n)
    tester = rng.choice(np.array(["T1", "T2", "T3", "T4"]), size=n)
    card = rng.integers(0, n_cards, n)
    site = rng.integers(0, 4, n)
    z_vref = rng.normal(0, 1, n)
    z_leak = rng.normal(0, 1, n)
    idd = rng.normal(5.0, 0.3, n)
    eta = (0.8 * z_vref ** 2 + 1.2 * z_leak * (site == 3) + 1.5 * (idd > 5.45) + card_eff[card]
           + 0.3 * (tester == "T4"))
    b0 = _solve_b0(eta, fail_rate)
    fail = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(b0 + eta)))).astype(int)
    df = pd.DataFrame({"lot": lot, "tester": tester, "probe_card": [f"C{c:02d}" for c in card], "site": site,
                       "vref_ws_mv": 1250.0 + 4.0 * z_vref, "ileak_ws_na": np.exp(0.6 * z_leak),
                       "vos_ws_uv": rng.normal(0.0, 40.0, n), "idd_ws_ma": idd, "ft_fail": fail})
    df.attrs["card_effect"] = card_eff.tolist()   # a list: numpy arrays in attrs break pandas concat and get_dummies
    df.attrs["rule"] = ("eta = b0 + 0.8 z_vref^2 + 1.2 z_leak [site==3] + 1.5 [idd>5.45] + card_effect[card] "
                        "+ 0.3 [tester==T4]")
    return df
