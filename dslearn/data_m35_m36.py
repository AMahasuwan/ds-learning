"""Seeded synthetic test data for m35 (attention / transformers) and m36 (autoencoders / VAE).
Kept separate from dslearn/data.py so Block 5 builders can work in parallel.
    from dslearn.data_m35_m36 import test_step_sequences, ws_parametric_ae
"""
from __future__ import annotations
import numpy as np
__all__ = ["STEP_NAMES", "test_step_sequences", "toy_qkv", "ws_parametric_ae"]
STEP_NAMES = ["cont", "short", "iddq", "vref_pre", "trim", "vref_post", "iq", "ileak", "fosc", "vos",
              "psrr", "line", "load", "uvlo", "otp_rd", "final"]
def test_step_sequences(n: int = 4000, seq_len: int = 16, noise_sd: float = 1.0, drift_sd: float = 0.0,
                        seed: int = 0):
    """Final-test step sequences for a sequence classifier (m35).
    Each unit runs ``seq_len`` test steps. Per step two channels are logged:
    channel 0 = the step's standardised reading (N(0, noise_sd^2)),
    channel 1 = a flag that is 1 at exactly one step: the trim step, whose position moves from unit to unit
    (the flow branches, so trim runs at a different step index).
    Label ``y`` = 1 when the reading of the step right AFTER the trim step (the post-trim re-measure) is
    higher than the trim-step reading (the trim overshot: the unit later bins out on drift).
    Two positions decide the label and they move from unit to unit, so a model must (1) look up the
    flagged step from its content and (2) know which step comes next: content-based attention plus
    positional information. Without a positional encoding a transformer cannot tell "the step after" from
    any other step. ``drift_sd`` adds a slow common drift over the steps (a nuisance).
    Returns X (n, seq_len, 2) float32, y (n,) int, pos (n,) int = index of the trim step (0 .. seq_len-2).
    Example: X, y, pos = test_step_sequences(2000, seed=1)
    """
    if seq_len < 4 or n < 1:
        raise ValueError("need seq_len >= 4 and n >= 1")
    rng = np.random.default_rng(seed)
    val = rng.normal(0.0, noise_sd, (n, seq_len))
    if drift_sd > 0:
        val += rng.normal(0.0, drift_sd, (n, 1)) * np.linspace(-1, 1, seq_len)[None, :]
    pos = rng.integers(0, seq_len - 1, n)
    flag = np.zeros((n, seq_len))
    flag[np.arange(n), pos] = 1.0
    y = (val[np.arange(n), pos + 1] > val[np.arange(n), pos]).astype(int)
    X = np.stack([val, flag], axis=-1).astype(np.float32)
    return X, y, pos
def toy_qkv(T: int = 6, d: int = 4, seed: int = 0):
    """Small random query / key / value matrices (T x d each) for hand-checking attention."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(T, d)), rng.normal(size=(T, d)), rng.normal(size=(T, d))
_AE_TESTS = ["vref_mv", "iq_ua", "fosc_khz", "vos_uv", "log_ileak", "rdson_mohm", "vth_mv", "idsat_ma",
             "rsheet_ohm", "bgap_mv", "ibias_ua", "tc_ppm"]
def ws_parametric_ae(n: int = 3000, noise_sd: float = 0.15, curvature: float = 1.0, n_each: int = 12,
                     seed: int = 0):
    """WS parametric table with a curved (non-linear) 2-factor manifold and 3 kinds of planted outliers (m36).
    Two hidden process factors u1, u2 ~ N(0, 1) drive 12 tests through linear terms plus curved terms
    (``curvature`` * u1^2 and sin(u2) style bends), so the good dies live near a curved 2-D surface.
    PCA needs extra components for the bends; a 2-unit autoencoder can follow them.
    Planted outlier types (column ``outlier_type``; ``n_each`` of each, all inside any single-test limit except tail):
    "tail"     one test pushed 6-8 sd out on its own (the curved u1^2 terms give normal dies heavy tails up to
               about 9 sd, so the die is not extreme per test; it breaks the joint pattern of the 12 tests);
    "corr"     two tests from the same factor moved in opposite directions by 2.5 sd (breaks the linear
               correlation: PCA SPE and Mahalanobis catch it);
    "manifold" the bend term is flipped (-u1^2 instead of +u1^2) for a die with |u1| > 1.3: the die stays
               inside the linear span of the good data (its value along the bend direction is still ordinary)
               but off the curved surface: the case where a non-linear autoencoder helps.
    Columns: the 12 tests (raw units), lot (A-D), is_outlier, outlier_type, u1, u2.
    Lots A-C are the training (Phase I) lots, lot D is held out. attrs["tests"] lists the test columns.
    Example: df = ws_parametric_ae(seed=0)
    """
    import pandas as pd
    if n < 200 or n_each < 0:
        raise ValueError("need n >= 200 and n_each >= 0")
    rng = np.random.default_rng(seed)
    u1, u2 = rng.normal(size=n), rng.normal(size=n)
    A = np.array([[1.0, 0.2], [0.9, -0.3], [0.1, 1.0], [-0.2, 0.8], [0.7, 0.6], [-0.8, 0.3],
                  [0.5, -0.9], [0.95, 0.1], [-0.3, -0.7], [0.4, 0.4], [0.6, -0.5], [-0.6, 0.9]])
    bend1 = np.array([0.8, -0.6, 0.5, 0.0, -0.7, 0.6, 0.4, -0.5, 0.7, -0.4, 0.3, 0.5])
    bend2 = np.array([0.0, 0.5, -0.6, 0.7, 0.3, -0.4, 0.6, 0.2, -0.3, 0.6, -0.5, 0.4])
    sq = u1 ** 2 - 1.0
    def surface(a, b, s):
        return a[:, None] * A[:, 0] + b[:, None] * A[:, 1] + curvature * (s[:, None] * bend1
                                                                          + np.sin(1.5 * b)[:, None] * bend2)
    Z = surface(u1, u2, sq) + noise_sd * rng.normal(size=(n, 12))
    otype = np.array(["none"] * n, dtype=object)
    big = np.flatnonzero(np.abs(u1) > 1.3)
    pick_m = rng.choice(big, size=min(n_each, big.size), replace=False)
    rest = np.setdiff1d(np.arange(n), pick_m)
    pick = rng.choice(rest, size=2 * n_each, replace=False)
    pick_t, pick_c = pick[:n_each], pick[n_each:]
    sd = Z.std(0)
    for i in pick_t:
        j = rng.integers(0, 12)
        Z[i, j] += rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 8.0) * sd[j]
    for i in pick_c:
        Z[i, 0] += 2.5 * sd[0]
        Z[i, 7] -= 2.5 * sd[7]
    # flipped bend: -(u1^2 - 1), clipped at the smallest value a good die can have (-1), so the die's value along
    # the bend direction is ordinary, yet it does not match its own large |u1|
    flip = np.maximum(-(u1[pick_m] ** 2 - 1.0), -1.0)
    Z[pick_m] = surface(u1[pick_m], u2[pick_m], flip) + noise_sd * rng.normal(size=(pick_m.size, 12))
    otype[pick_t], otype[pick_c], otype[pick_m] = "tail", "corr", "manifold"
    centre = np.array([1250, 42, 1000, 0, -1.0, 120, 450, 3.2, 85, 1200, 10, 25], float)
    scale = np.array([1.0, 1.2, 6.0, 40, 0.12, 3.0, 8.0, 0.08, 2.5, 1.5, 0.3, 4.0])
    X = centre + scale * Z
    lot = np.array(list("ABCD"))[np.arange(n) % 4]
    df = pd.DataFrame(X, columns=_AE_TESTS)
    df["lot"] = lot
    df["is_outlier"] = (otype != "none").astype(int)
    df["outlier_type"] = otype.astype(str)
    df["u1"], df["u2"] = u1, u2
    df.attrs["tests"] = list(_AE_TESTS)
    return df
