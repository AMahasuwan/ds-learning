"""Seeded synthetic test data for m41 (validation & leakage) and m42 (class imbalance).
Kept separate from dslearn/data.py so the Block 6 modules can be built in parallel.
    ws_ft_lots       die-level WS tests of several lots (time-ordered) and wafers, a rare FT fail, lot-to-lot
                     shift, optional process drift over the lots, an FT-derived leakage column and retest copies
    noise_table      pure-noise features with a random label (feature-selection-outside-CV demo)
    bias_variance_sim  repeated training sets drawn from one known curve (bias-variance decomposition)
"""
from __future__ import annotations
import numpy as np
__all__ = ["ws_ft_lots", "noise_table", "true_curve", "bias_variance_sim", "WS_FEATURES"]
WS_FEATURES = ["vref_ws_mv", "log_ileak_ws", "idd_ws_ma", "vos_ws_uv", "chuck_temp_c"]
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
def ws_ft_lots(n_lots: int = 12, wafers_per_lot: int = 4, dies_per_wafer: int = 120, fail_rate: float = 0.03,
               lot_sd: float = 1.0, drift: float = 0.0, n_noise: int = 4, retest_frac: float = 0.0, seed: int = 0):
    """Die-level WS -> FT table with the structure of real test data (m41, m42).
    Lots are processed in time order (``lot_seq`` 0..n_lots-1, lot names L01, L02, ...); every lot has
    ``wafers_per_lot`` wafers of ``dies_per_wafer`` dies on a round grid. Per lot l:
        vref offset a_l ~ N(0, 4) mV, Idd offset b_l ~ N(0, 0.12) mA, chuck temperature T_l ~ 25 + N(0, 1.5) C
        (a lot fingerprint: constant inside a lot, unrelated to the physics), hidden lot fail effect
        u_l ~ N(0, lot_sd) (log-odds), hidden wafer effect ~ N(0, 0.3).
    Per die (s = lot_seq / (n_lots - 1), from 0 to 1):
        vref_ws_mv   = 1250 + a_l + N(0, 6)
        log_ileak_ws = 0.0 + drift * 0.3 * s + N(0, 0.3)       (log10 nA; the process drifts up when drift > 0)
        idd_ws_ma    = 5.0 + b_l + N(0, 0.2)
        vos_ws_uv    = N(0, 40)                                  (no signal)
        noise_1..n   = N(0, 1)                                   (no signal)
        eta = b0 + 1.6 (1 - 0.6 drift s) z_leak + 1.0 z_idd + 0.5 ((vref - 1250) / 6)^2 / 2 + u_l + wafer effect
    with z_leak = log_ileak_ws / 0.3, z_idd = (idd_ws_ma - 5) / 0.25, b0 solved so the mean fail rate is
    ``fail_rate``. ft_fail ~ Bernoulli(sigmoid(eta)). With drift > 0 the leakage both drifts and loses
    predictive weight over time (concept drift), so later lots are harder for a model fitted on early lots.
    ft_idd_ma = idd_ws_ma + 0.03 + 0.45 ft_fail + N(0, 0.05) is measured AT FINAL TEST: it is partly the
    outcome itself (target leakage) and must never be used as a WS-screen feature.
    retest_frac > 0 appends that share of dies again as retests (same die_id, same ft_fail, every WS reading
    re-measured with 10 % of its noise), flagged retest = 1.
    Columns: lot, lot_seq, wafer, die_id, x, y, the WS features, noise_*, ft_idd_ma, p_true, ft_fail, retest.
    df.attrs: "features" (the WS screen features incl. noise), "lot_effect", "b0".
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    r = 1
    while True:  # smallest round grid with at least dies_per_wafer dies
        gx, gy = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
        inside = gx ** 2 + gy ** 2 <= r ** 2
        if inside.sum() >= dies_per_wafer:
            break
        r += 1
    xs, ys = gx[inside][:dies_per_wafer], gy[inside][:dies_per_wafer]
    a = rng.normal(0, 4, n_lots)
    b = rng.normal(0, 0.12, n_lots)
    temp = 25 + rng.normal(0, 1.5, n_lots)
    u = rng.normal(0, lot_sd, n_lots)
    rows = []
    for li in range(n_lots):
        s = li / max(n_lots - 1, 1)
        for wi in range(wafers_per_lot):
            w_eff = rng.normal(0, 0.3)
            n = dies_per_wafer
            vref = 1250 + a[li] + rng.normal(0, 6, n)
            leak = drift * 0.3 * s + rng.normal(0, 0.3, n)
            idd = 5.0 + b[li] + rng.normal(0, 0.2, n)
            vos = rng.normal(0, 40, n)
            eta = (1.6 * (1 - 0.6 * drift * s) * leak / 0.3 + 1.0 * (idd - 5) / 0.25
                   + 0.25 * ((vref - 1250) / 6) ** 2 + u[li] + w_eff)
            part = {"lot": f"L{li + 1:02d}", "lot_seq": li, "wafer": f"L{li + 1:02d}W{wi + 1}",
                    "x": xs, "y": ys, "vref_ws_mv": vref, "log_ileak_ws": leak, "idd_ws_ma": idd,
                    "vos_ws_uv": vos, "chuck_temp_c": np.full(n, temp[li]) + rng.normal(0, 0.05, n), "_eta": eta}
            for j in range(n_noise):
                part[f"noise_{j + 1}"] = rng.normal(0, 1, n)
            rows.append(pd.DataFrame(part))
    df = pd.concat(rows, ignore_index=True)
    b0 = _solve_b0(df["_eta"].to_numpy(), fail_rate)
    p = 1 / (1 + np.exp(-(b0 + df["_eta"].to_numpy())))
    df = df.drop(columns="_eta")
    df["p_true"] = p
    df["ft_fail"] = (rng.uniform(size=len(df)) < p).astype(int)
    df["ft_idd_ma"] = df["idd_ws_ma"] + 0.03 + 0.45 * df["ft_fail"] + rng.normal(0, 0.05, len(df))
    df.insert(3, "die_id", np.arange(len(df)))
    df["retest"] = 0
    if retest_frac > 0:
        k = int(round(retest_frac * len(df)))
        idx = rng.choice(len(df), k, replace=False)
        rt = df.iloc[idx].copy()
        for c, sd in [("vref_ws_mv", 6), ("log_ileak_ws", 0.3), ("idd_ws_ma", 0.2), ("vos_ws_uv", 40)]:
            rt[c] = rt[c] + rng.normal(0, 0.1 * sd, k)
        for j in range(n_noise):
            rt[f"noise_{j + 1}"] = rt[f"noise_{j + 1}"] + rng.normal(0, 0.1, k)
        rt["retest"] = 1
        df = pd.concat([df, rt], ignore_index=True)
    df.attrs["features"] = WS_FEATURES + [f"noise_{j + 1}" for j in range(n_noise)]
    df.attrs["lot_effect"] = u.tolist()
    df.attrs["b0"] = float(b0)
    return df
def noise_table(n: int = 200, p: int = 2000, seed: int = 0):
    """X ~ N(0, 1) of shape (n, p) and a balanced random label y independent of X (the ESL 7.10.2 trap)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = rng.permutation(np.r_[np.ones(n // 2, int), np.zeros(n - n // 2, int)])
    return X, y
def true_curve(x):
    """Noise-free response used by bias_variance_sim: an INL-like bow plus a ripple."""
    x = np.asarray(x, float)
    return np.sin(2.2 * x) + 0.4 * x
def bias_variance_sim(n: int = 40, noise_sd: float = 0.3, n_sets: int = 200, seed: int = 0):
    """n_sets independent training sets of n points on [-2, 2]: x (n_sets, n), y = true_curve(x) + N(0, noise_sd)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, (n_sets, n))
    y = true_curve(x) + rng.normal(0, noise_sd, (n_sets, n))
    return x, y
