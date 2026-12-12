"""Deep-learning helpers of the m51 capstone (Keras on GPU) for the shared WS -> FT problem of dslearn/capstone.py.
Contents
    NUM_FEATURES / card_index      the numeric WS inputs and the probe-card id 0..3 for the embedding
    build_mlp / mlp_numpy          tabular MLP: numeric block + probe-card embedding -> Dense-BN-ReLU-Dropout x2 -> sigmoid;
                                   mlp_numpy is the inference forward pass in NumPy with the Keras weights (check)
    weight_ratio / prior_correct   class weights (w1/w0 = r) and the Saerens prior correction p' = p / (p + r (1 - p))
    fit_mlp / mc_dropout           one fit with optional early stopping; T stochastic passes with dropout on
    wafer_tensors / build_cnn      the wafer map as a 21 x 21 image per wafer (19 scaled WS tests + a die mask) and a
                                   small fully-convolutional network that outputs one FT-fail logit per die position
    cnn_rows                       per-die CNN scores back in the row order of the input frame
    lot_bootstrap_ci               hierarchical (lot -> wafer) bootstrap CI of AP and cost at a fixed threshold
Only dslearn/capstone.py is used for data rules; this file never touches the test lots.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dslearn import capstone as C
NUM_FEATURES = list(C.WS_TESTS)          # 19 WS tests; nuisance chuck_temp_c / test_time_ms left out (see the lesson)
N_CARDS = 4
GRID = 2 * C.GRID_R + 1                  # 21 die positions per wafer axis
def card_index(df: pd.DataFrame) -> np.ndarray:
    """probe_card 1..4 -> integer id 0..3 (the embedding row)."""
    return (df["probe_card"].to_numpy().astype(int) - 1).clip(0, N_CARDS - 1)
def weight_ratio(y, mode: str | float = "sqrt") -> float:
    """Class-weight ratio r = w1 / w0. 'balanced' = n0/n1, 'sqrt' = sqrt(n0/n1), 'none' = 1, or a number."""
    y = np.asarray(y).astype(int)
    if not isinstance(mode, str):
        return float(mode)
    bal = (len(y) - y.sum()) / max(y.sum(), 1)
    return {"balanced": float(bal), "sqrt": float(np.sqrt(bal)), "none": 1.0}[mode]
def prior_correct(p, r: float) -> np.ndarray:
    """Undo a class weight w1/w0 = r (m42, Saerens et al. 2002): odds_true = odds_weighted / r."""
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return p / (p + r * (1.0 - p))
def build_mlp(n_num: int, n_cards: int = N_CARDS, emb_dim: int = 2, widths=(64, 32), dropout: float = 0.2,
              l2: float = 1e-4, lr: float = 2e-3, bias0: float = 0.0, use_card: bool = True, jit: bool = True):
    """Keras tabular MLP (m40). Inputs: 'num' (n_num scaled floats) and 'card' (int id). Layers per block:
    Dense(no bias) -> BatchNormalization -> ReLU -> Dropout. Output Dense(1, sigmoid) with bias initialised to
    bias0 (the logit of the weighted fail prior, so training starts at the right base rate)."""
    import keras
    reg = keras.regularizers.l2(l2)
    num = keras.Input((n_num,), name="num")
    card = keras.Input((1,), dtype="int32", name="card")
    parts = [num]
    if use_card:
        e = keras.layers.Embedding(n_cards, emb_dim, embeddings_regularizer=reg, name="card_emb")(card)
        parts.append(keras.layers.Flatten(name="card_flat")(e))
    h = keras.layers.Concatenate(name="concat")(parts) if len(parts) > 1 else num
    for i, w in enumerate(widths):
        h = keras.layers.Dense(w, use_bias=False, kernel_regularizer=reg, name=f"dense{i}")(h)
        h = keras.layers.BatchNormalization(name=f"bn{i}")(h)
        h = keras.layers.ReLU(name=f"relu{i}")(h)
        h = keras.layers.Dropout(dropout, name=f"drop{i}")(h)
    out = keras.layers.Dense(1, activation="sigmoid", name="out",
                             bias_initializer=keras.initializers.Constant(bias0))(h)
    model = keras.Model([num, card], out)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(curve="PR", num_thresholds=1000, name="ap")],
                  steps_per_execution=8, jit_compile=jit)
    return model
def mlp_numpy(model, Xn: np.ndarray, card: np.ndarray) -> np.ndarray:
    """Inference forward pass of build_mlp in NumPy (dropout off, BN with its moving averages)."""
    g = lambda n: [np.asarray(w) for w in model.get_layer(n).get_weights()]  # noqa: E731
    names = [l.name for l in model.layers]
    h = np.asarray(Xn, float)
    if "card_emb" in names:
        h = np.c_[h, g("card_emb")[0][np.asarray(card).ravel()]]
    i = 0
    while f"dense{i}" in names:
        h = h @ g(f"dense{i}")[0]
        gam, bet, mm, mv = g(f"bn{i}")
        eps = model.get_layer(f"bn{i}").epsilon
        h = np.maximum(gam * (h - mm) / np.sqrt(mv + eps) + bet, 0.0)
        i += 1
    W, b = g("out")
    return 1.0 / (1.0 + np.exp(-(h @ W + b)))[:, 0]
def fit_mlp(Xn, card, y, r: float, seed: int = 0, val=None, epochs: int = 60, patience: int = 8,
            batch_size: int = 512, device: str = "/GPU:0", **kw):
    """Fit build_mlp with class weights {0: 1, 1: r}. val = (Xn_v, card_v, y_v) enables early stopping on
    the validation PR-AUC 'val_ap' (mode max, restore best weights). Not on val_loss: with class weights the
    unweighted validation log-loss rises as soon as the model learns the up-weighted fails, so it would stop
    at epoch 1-2. Without val, exactly `epochs` epochs. Returns (model, history dict)."""
    import keras
    import tensorflow as tf
    keras.utils.set_random_seed(seed)
    y = np.asarray(y, "float32")
    pw = r * y.mean() / (r * y.mean() + 1 - y.mean())
    with tf.device(device):
        m = build_mlp(Xn.shape[1], bias0=float(np.log(pw / (1 - pw))), **kw)
        cb, vd = [], None
        if val is not None:
            vd = ({"num": val[0], "card": val[1]}, np.asarray(val[2], "float32"))
            cb = [keras.callbacks.EarlyStopping(monitor="val_ap", mode="max", patience=patience,
                                                restore_best_weights=True)]
        h = m.fit({"num": Xn, "card": card}, y, validation_data=vd, epochs=epochs, batch_size=batch_size,
                  class_weight={0: 1.0, 1: float(r)}, callbacks=cb, verbose=0)
    return m, h.history
def predict(model, Xn, card) -> np.ndarray:
    return model.predict({"num": Xn, "card": card}, batch_size=4096, verbose=0)[:, 0]
def mc_dropout(model, Xn, card, T: int = 30, seed: int = 0) -> np.ndarray:
    """T stochastic forward passes with dropout ON (BN stays in inference mode), shape (T, n) (m44)."""
    import keras
    import tensorflow as tf
    keras.utils.set_random_seed(seed)
    inp = {"num": tf.constant(Xn, tf.float32), "card": tf.constant(card.reshape(-1, 1), tf.int32)}
    # dropout layers in training mode, BN frozen: call the layers one by one
    names = [l.name for l in model.layers]
    h = inp["num"]
    if "card_emb" in names:
        e = model.get_layer("card_flat")(model.get_layer("card_emb")(inp["card"]))
    outs = []
    for _ in range(T):
        a = model.get_layer("concat")([h, e]) if "card_emb" in names else h
        i = 0
        while f"dense{i}" in names:
            a = model.get_layer(f"dense{i}")(a)
            a = model.get_layer(f"bn{i}")(a, training=False)
            a = model.get_layer(f"relu{i}")(a)
            a = model.get_layer(f"drop{i}")(a, training=True)
            i += 1
        outs.append(model.get_layer("out")(a).numpy()[:, 0])
    return np.array(outs)
# ---------------------------------------------------------------- wafer-map CNN
def wafer_tensors(df: pd.DataFrame, Z: np.ndarray):
    """Images of the wafers of df. Z: per-die scaled inputs (n, k) in df row order.
    Returns X (n_w, 21, 21, k + 1; last channel = 1 where a die exists), Y (n_w, 21, 21, 1), M (n_w, 21, 21)
    mask, and (w_of_row, iy, ix) to map image pixels back to rows."""
    wafers = df["wafer"].to_numpy()
    uw, w_of_row = np.unique(wafers, return_inverse=True)
    iy, ix = df["y"].to_numpy() + C.GRID_R, df["x"].to_numpy() + C.GRID_R
    k = Z.shape[1]
    X = np.zeros((len(uw), GRID, GRID, k + 1), "float32")
    X[w_of_row, iy, ix, :k] = Z
    X[w_of_row, iy, ix, k] = 1.0
    M = np.zeros((len(uw), GRID, GRID), "float32")
    M[w_of_row, iy, ix] = 1.0
    Y = np.zeros((len(uw), GRID, GRID, 1), "float32")
    if C.TARGET in df:
        Y[w_of_row, iy, ix, 0] = df[C.TARGET].to_numpy()
    return X, Y, M, (w_of_row, iy, ix)
def build_cnn(n_ch: int, filters: int = 16, dropout: float = 0.2, l2: float = 1e-4, lr: float = 2e-3,
              bias0: float = 0.0, skip: float | None = None):
    """Fully-convolutional wafer-map model (m33): a per-die branch (1x1 convs = an MLP applied to every die) plus
    a neighbourhood branch (two 3x3 convs = what the 8 and 24 surrounding dies look like), concatenated, then a
    1x1 conv to one sigmoid FT-fail probability per die position. 'same' padding keeps the 21 x 21 grid.
    skip: if set, channel 0 is a prior logit / skip (stacking): output logit = skip * channel0 + conv correction,
    so the network starts from the tabular model and only learns the spatial correction (a residual)."""
    import keras
    reg = keras.regularizers.l2(l2)
    inp = keras.Input((GRID, GRID, n_ch), name="wafer")
    a = keras.layers.Conv2D(32, 1, activation="relu", kernel_regularizer=reg, name="die1")(inp)
    a = keras.layers.Dropout(dropout, name="die_drop")(a)
    a = keras.layers.Conv2D(16, 1, activation="relu", kernel_regularizer=reg, name="die2")(a)
    b = keras.layers.Conv2D(filters, 3, padding="same", activation="relu", kernel_regularizer=reg, name="nb1")(inp)
    b = keras.layers.Conv2D(filters, 3, padding="same", activation="relu", kernel_regularizer=reg, name="nb2")(b)
    h = keras.layers.Concatenate(name="cat")([a, b])
    h = keras.layers.Dropout(dropout, name="drop")(h)
    if skip is None:
        out = keras.layers.Conv2D(1, 1, activation="sigmoid", name="out",
                                  bias_initializer=keras.initializers.Constant(bias0))(h)
    else:
        corr = keras.layers.Conv2D(1, 1, name="corr", kernel_initializer="zeros")(h)
        base = keras.layers.Lambda(lambda t: t[..., :1] * skip, name="skip")(inp)
        out = keras.layers.Activation("sigmoid", name="out")(keras.layers.Add(name="logit")([base, corr]))
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy")
    return m
def fit_cnn(X, Y, M, r: float, seed: int = 0, val=None, epochs: int = 120, patience: int = 10, batch_size: int = 8,
            device: str = "/GPU:0", **kw):
    """Fit build_cnn with a per-pixel weight = mask x (1 or r): empty positions count 0, fails count r."""
    import keras
    import tensorflow as tf
    keras.utils.set_random_seed(seed)
    pi = float(Y[..., 0][M > 0].mean())
    pw = r * pi / (r * pi + 1 - pi)
    if kw.get("skip") is not None:
        pw = 0.5                     # bias of the correction starts at 0: the skip logit carries the base rate
    W = M * np.where(Y[..., 0] > 0, r, 1.0).astype("float32")
    with tf.device(device):
        m = build_cnn(X.shape[-1], bias0=float(np.log(pw / (1 - pw))), **kw)
        cb, vd = [], None
        if val is not None:
            Xv, Yv, Mv = val
            vd = (Xv, Yv, Mv * np.where(Yv[..., 0] > 0, r, 1.0).astype("float32"))
            cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
        h = m.fit(X, Y, sample_weight=W, validation_data=vd, epochs=epochs, batch_size=batch_size,
                  callbacks=cb, verbose=0)
    return m, h.history
def cnn_rows(model, X, idx) -> np.ndarray:
    """Per-die probabilities of the CNN in the row order that built X (idx from wafer_tensors)."""
    P = model.predict(X, batch_size=32, verbose=0)[..., 0]
    w, iy, ix = idx
    return P[w, iy, ix]
# ---------------------------------------------------------------- evaluation
def lot_bootstrap_ci(y, s, lots, wafers, threshold: float, n_boot: int = 300, seed: int = 0,
                     alpha: float = 0.10) -> dict:
    """Hierarchical bootstrap: draw lots with replacement, then wafers with replacement inside each drawn lot;
    recompute AP and the cost at the FIXED threshold (cost rescaled to the original set size).
    Returns {ap, ap_lo, ap_hi, cost, cost_lo, cost_hi}: a (1 - alpha) percentile interval."""
    from sklearn.metrics import average_precision_score
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    lots, wafers = np.asarray(lots), np.asarray(wafers)
    rng = np.random.default_rng(seed)
    lot_u = np.unique(lots)
    waf_of = {l: np.unique(wafers[lots == l]) for l in lot_u}
    rows_of = {w: np.flatnonzero(wafers == w) for w in np.unique(wafers)}
    aps, costs = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[w] for l in rng.choice(lot_u, len(lot_u))
                              for w in rng.choice(waf_of[l], len(waf_of[l]))])
        yb, sb = y[idx], s[idx]
        if yb.sum() == 0:
            continue
        aps.append(average_precision_score(yb, sb))
        rej = sb >= threshold
        costs.append((C.COST_ESCAPE * np.sum(~rej & (yb == 1)) + C.COST_OVERKILL * np.sum(rej & (yb == 0)))
                     * len(y) / len(yb))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    m = C.score(y, s, threshold)
    return {"ap": m["ap"], "ap_lo": float(np.percentile(aps, q[0])), "ap_hi": float(np.percentile(aps, q[1])),
            "cost": float(m["cost"]), "cost_lo": float(np.percentile(costs, q[0])),
            "cost_hi": float(np.percentile(costs, q[1]))}
def reliability(y, p, n_bins: int = 8):
    """Quantile-bin reliability table: mean predicted vs observed fail rate per bin (rare fails -> quantile bins)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    t = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size"))
    return t
