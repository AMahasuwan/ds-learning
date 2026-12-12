"""Seeded synthetic data for m44 (uncertainty) and m45 (model selection), Block 6 (trustworthy models).
Kept separate from dslearn/data.py so the Block 6 modules can be built in parallel.
    ws_ft_lots      die-level WS tests of time-ordered lots and wafers, a rare FT fail (0.5-3 %) with a lot effect,
                    and a continuous FT parameter (ft_vref_mv) for prediction intervals; optional lot shift
    trim_curve      1-D smooth curve with noise (bias-variance and AIC/BIC on polynomial degree)
    screen_cost     capture / overkill / escapes / cost of a reject-above-threshold screen (m17/m19/m40 vocabulary)
"""
from __future__ import annotations
import numpy as np
__all__ = ["ws_ft_lots", "trim_curve", "trim_truth", "screen_cost", "FEATS"]
FEATS = ["vref_ws_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma", "noise_1", "noise_2"]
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
def ws_ft_lots(n_lots: int = 24, wafers_per_lot: int = 4, dies_per_wafer: int = 100, fail_rate: float = 0.015,
               lot_sd: float = 0.5, shift_from: int | None = None, shift_mv: float = 0.0, shift_scale: float = 0.0,
               seed: int = 0):
    """Die-level WS -> FT table of time-ordered lots (lot 0 is the oldest).
    Every lot has wafers_per_lot wafers of dies_per_wafer dies. Hidden per-lot effects: u_lot ~ N(0, lot_sd) on the
    FT fail log-odds and an FT offset off_lot ~ N(0, 0.25) mV on ft_vref_mv. WS tests per die:
        z_vref ~ N(0,1), vref_ws_mv = 1250 + 1.5 z_vref;  z_leak ~ N(0,1), ileak_ws_na = exp(0.6 z_leak)
        vos_ws_uv ~ N(0, 40);  idd_ws_ma ~ N(5.0, 0.3);  noise_1, noise_2 ~ N(0,1) (no signal)
    FT fail (rare): log-odds = b0 + 0.9 z_vref^2 + 1.6 z_leak [vos > 0] + 2 [idd > 5.45] + u_lot,
    b0 solved so that the mean fail probability is fail_rate.
    FT parameter (continuous, heteroscedastic: noise grows with leakage):
        ft_vref_mv = 1250 + 0.9 (vref_ws - 1250) + 2 (idd - 5) + off_lot + N(0, 0.5 (1 + 0.6 |z_leak|))
    Lot shift: lots >= shift_from get + shift_mv on ft_vref_mv and the noise sd times (1 + shift_scale), and
    + shift_mv on the fail log-odds (a process change after a time point; breaks exchangeability).
    Columns: lot (int, time order), lot_id ("L00"..), wafer (global id), die, FEATS..., ft_vref_mv, ft_fail.
    df.attrs: "b0", "rule", "feats". Example: df = ws_ft_lots(seed=1)
    """
    import pandas as pd
    if n_lots < 4 or wafers_per_lot < 1 or dies_per_wafer < 10 or not 0.0 < fail_rate < 0.5:
        raise ValueError("need n_lots >= 4, wafers_per_lot >= 1, dies_per_wafer >= 10 and 0 < fail_rate < 0.5")
    rng = np.random.default_rng(seed)
    n_wafers = n_lots * wafers_per_lot
    n = n_wafers * dies_per_wafer
    lot = np.repeat(np.arange(n_lots), wafers_per_lot * dies_per_wafer)
    wafer = np.repeat(np.arange(n_wafers), dies_per_wafer)
    die = np.tile(np.arange(dies_per_wafer), n_wafers)
    u = rng.normal(0.0, lot_sd, n_lots)
    off = rng.normal(0.0, 0.25, n_lots)
    z_vref = rng.normal(0.0, 1.0, n)
    z_leak = rng.normal(0.0, 1.0, n)
    vos = rng.normal(0.0, 40.0, n)
    idd = rng.normal(5.0, 0.3, n)
    shifted = np.zeros(n, bool) if shift_from is None else lot >= shift_from
    eta = 0.9 * z_vref ** 2 + 1.6 * z_leak * (vos > 0) + 2.0 * (idd > 5.45) + u[lot]
    b0 = _solve_b0(eta[~shifted] if (~shifted).any() else eta, fail_rate)
    eta = eta + shift_mv * shifted
    fail = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(b0 + eta)))).astype(int)
    vref = 1250.0 + 1.5 * z_vref
    sd = 0.5 * (1.0 + 0.6 * np.abs(z_leak)) * (1.0 + shift_scale * shifted)
    ft = 1250.0 + 0.9 * (vref - 1250.0) + 2.0 * (idd - 5.0) + off[lot] + shift_mv * shifted + rng.normal(0.0, 1.0, n) * sd
    df = pd.DataFrame({"lot": lot, "lot_id": [f"L{k:02d}" for k in lot], "wafer": wafer, "die": die,
                       "vref_ws_mv": vref, "ileak_ws_na": np.exp(0.6 * z_leak), "vos_ws_uv": vos, "idd_ws_ma": idd,
                       "noise_1": rng.normal(0.0, 1.0, n), "noise_2": rng.normal(0.0, 1.0, n),
                       "ft_vref_mv": ft, "ft_fail": fail})
    df.attrs["b0"] = b0
    df.attrs["rule"] = "log-odds = b0 + 0.9 z_vref^2 + 1.6 z_leak [vos > 0] + 2 [idd > 5.45 mA] + lot effect"
    df.attrs["feats"] = list(FEATS)
    return df
def trim_truth(x):
    """True smooth trim-error curve (ppm) on x in [-1, 1]."""
    x = np.asarray(x, float)
    return 30.0 * np.sin(2.2 * x) + 12.0 * x ** 2
def trim_curve(n: int = 40, noise_sd: float = 6.0, seed: int = 0):
    """n noisy points of trim_truth on x ~ U(-1, 1) (sorted). Returns (x, y)."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(-1.0, 1.0, n))
    return x, trim_truth(x) + rng.normal(0.0, noise_sd, n)
def screen_cost(p, y, t: float, c_escape: float = 20.0):
    """Reject dies with score p >= t. Returns dict(capture, overkill, escapes, cost = c_escape*escapes + overkill)."""
    p, y = np.asarray(p, float), np.asarray(y).astype(int)
    rej = p >= t
    n_fail = max(int(y.sum()), 1)
    esc = int(np.sum(~rej & (y == 1)))
    ovk = int(np.sum(rej & (y == 0)))
    return {"capture": float(np.sum(rej & (y == 1)) / n_fail), "overkill": ovk, "escapes": esc,
            "cost": float(c_escape * esc + ovk)}
