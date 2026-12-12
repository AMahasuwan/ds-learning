"""Data generator and small Shapley reference helpers for m43 Explainability (SHAP).
The lesson re-derives every helper from scratch; the page imports them to stay short.
Example::
    from dslearn.data_m43 import ws_ft_shap, FEATS_M43, features_m43, true_logit_m43
    df = ws_ft_shap(seed=0); X = features_m43(df)
"""
from __future__ import annotations
import itertools
from math import factorial
import numpy as np
__all__ = ["ws_ft_shap", "FEATS_M43", "features_m43", "true_logit_m43", "all_masks", "shapley_weight",
           "values_interventional", "values_conditional_gauss", "shapley_from_values", "kernel_weight",
           "kernel_shap_from_values"]
FEATS_M43 = ["vth_ws_mv", "idd_ws_ua", "log_ileak", "vos_ws_uv", "rdson_ws_mohm", "noise_1"]
# truth coefficients (log-odds): vth is causal, idd is only a correlated proxy of vth
_B_VTH, _B_LEAK, _B_RDS = 1.3, 1.1, 1.5
def true_logit_m43(vth_ws_mv, log_ileak, vos_ws_uv, rdson_ws_mohm, b0):
    """True FT-fail log-odds as a function of the CAUSAL WS parameters only (idd_ws_ua has no effect).
    eta = b0 + 1.3 z_vth + 1.1 z_leak [vos > 0] + 1.5 [z_rds > 1.5], with z = (x - centre) / sd."""
    z_vth = (np.asarray(vth_ws_mv) - 450.0) / 12.0
    z_leak = (np.asarray(log_ileak) - np.log(2.0)) / 0.7
    z_rds = (np.asarray(rdson_ws_mohm) - 120.0) / 3.0
    return b0 + _B_VTH * z_vth + _B_LEAK * z_leak * (np.asarray(vos_ws_uv) > 0) + _B_RDS * (z_rds > 1.5)
def ws_ft_shap(n_lots: int = 10, wafers_per_lot: int = 4, dies_per_wafer: int = 300, fail_rate: float = 0.02,
               proxy_rho: float = 0.9, shift_lot: int = 7, shift_sd: float = 1.0, lot_sd: float = 0.25,
               seed: int = 0):
    """Die-level WS parameters -> rare FT fail, grouped in time-ordered lots and wafers (m43 SHAP).
    Lots L01..L{n_lots} in test order; each lot has wafers W1..W{wafers_per_lot}. Columns: lot, lot_seq, wafer,
    vth_ws_mv (threshold voltage, CAUSAL), idd_ws_ua (supply current: a correlated PROXY of vth with
    corr(z_idd, z_vth) = proxy_rho, NO causal effect on FT), ileak_ws_na (log-normal, causal through an
    interaction with offset), log_ileak, vos_ws_uv (offset, gates the leakage effect), rdson_ws_mohm (step effect
    above +1.5 sd), noise_1 (no signal), p_true (true fail probability) and ft_fail.
    Lot-to-lot shift: lot means of z_vth ~ N(0, lot_sd); lot number ``shift_lot`` (1-based) gets +shift_sd extra
    (a vth excursion lot, its fail rate rises). Truth: see :func:`true_logit_m43`; b0 is solved so the mean fail
    probability equals fail_rate. df.attrs: "b0", "truth", "causal", "proxy", "shift_lot".
    """
    import pandas as pd
    if n_lots < 3 or wafers_per_lot < 1 or dies_per_wafer < 10 or not 0.0 < fail_rate < 0.5:
        raise ValueError("need n_lots >= 3, wafers_per_lot >= 1, dies_per_wafer >= 10, 0 < fail_rate < 0.5")
    if not 0.0 <= proxy_rho < 1.0:
        raise ValueError("need 0 <= proxy_rho < 1")
    rng = np.random.default_rng(seed)
    n = n_lots * wafers_per_lot * dies_per_wafer
    lot_seq = np.repeat(np.arange(1, n_lots + 1), wafers_per_lot * dies_per_wafer)
    wafer = np.tile(np.repeat(np.arange(1, wafers_per_lot + 1), dies_per_wafer), n_lots)
    lot_mu = rng.normal(0.0, lot_sd, n_lots)
    if 1 <= shift_lot <= n_lots:
        lot_mu[shift_lot - 1] += shift_sd
    waf_mu = rng.normal(0.0, 0.1, n_lots * wafers_per_lot)
    z_vth = lot_mu[lot_seq - 1] + waf_mu[(lot_seq - 1) * wafers_per_lot + wafer - 1] + rng.normal(0.0, 1.0, n)
    z_idd = proxy_rho * z_vth + np.sqrt(1.0 - proxy_rho ** 2) * rng.normal(0.0, 1.0, n)
    z_leak = rng.normal(0.0, 1.0, n)
    vth = 450.0 + 12.0 * z_vth
    idd = 850.0 + 40.0 * z_idd
    log_ileak = np.log(2.0) + 0.7 * z_leak
    vos = rng.normal(0.0, 30.0, n)
    rds = 120.0 + 3.0 * rng.normal(0.0, 1.0, n)
    noise = rng.normal(0.0, 1.0, n)
    eta0 = true_logit_m43(vth, log_ileak, vos, rds, 0.0)
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(mid + eta0)))) < fail_rate:
            lo = mid
        else:
            hi = mid
    b0 = 0.5 * (lo + hi)
    p = 1.0 / (1.0 + np.exp(-(b0 + eta0)))
    fail = (rng.uniform(size=n) < p).astype(int)
    df = pd.DataFrame({"lot": np.array([f"L{k:02d}" for k in lot_seq]), "lot_seq": lot_seq,
                       "wafer": np.array([f"W{k}" for k in wafer]), "vth_ws_mv": vth, "idd_ws_ua": idd,
                       "ileak_ws_na": np.exp(log_ileak), "log_ileak": log_ileak, "vos_ws_uv": vos,
                       "rdson_ws_mohm": rds, "noise_1": noise, "p_true": p, "ft_fail": fail})
    df.attrs["b0"] = b0
    df.attrs["truth"] = "log-odds = b0 + 1.3 z_vth + 1.1 z_leak [vos > 0] + 1.5 [z_rds > 1.5]; idd is a proxy only"
    df.attrs["causal"] = ["vth_ws_mv", "log_ileak", "vos_ws_uv", "rdson_ws_mohm"]
    df.attrs["proxy"] = "idd_ws_ua"
    df.attrs["shift_lot"] = f"L{shift_lot:02d}"
    return df
def features_m43(df, feats=None) -> np.ndarray:
    """Model matrix (float64) with the columns FEATS_M43 (or ``feats``)."""
    return df[list(FEATS_M43 if feats is None else feats)].to_numpy(dtype=float)
def all_masks(M: int) -> np.ndarray:
    """All 2^M coalitions as a boolean (2^M, M) array; row index = binary number with feature 0 as the MSB."""
    return np.array(list(itertools.product([False, True], repeat=M)), dtype=bool)
def shapley_weight(s: int, M: int) -> float:
    """Shapley weight |S|! (M - |S| - 1)! / M! of a coalition S of size s that does not contain the player."""
    return factorial(s) * factorial(M - s - 1) / factorial(M)
def values_interventional(f, x, background, masks) -> np.ndarray:
    """v(S) = mean over background rows b of f(x_S, b_notS) (interventional / marginal expectation)."""
    x = np.asarray(x, float).ravel()
    B = np.asarray(background, float)
    Z = np.where(masks[:, None, :], x[None, None, :], B[None, :, :]).reshape(-1, x.size)
    return np.asarray(f(Z), float).reshape(len(masks), len(B)).mean(1)
def values_conditional_gauss(f, x, mu, cov, masks, n_mc: int = 200, seed: int = 0) -> np.ndarray:
    """v(S) = E[f(X) | X_S = x_S] with X ~ N(mu, cov) (observational / conditional expectation, Monte Carlo)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float).ravel()
    M = x.size
    E = rng.standard_normal((n_mc, M))
    rows = []
    for mk in masks:
        S, T = np.where(mk)[0], np.where(~mk)[0]
        Z = np.tile(x, (n_mc, 1))
        if T.size:
            if S.size:
                K = cov[np.ix_(T, S)] @ np.linalg.inv(cov[np.ix_(S, S)])
                m_c = mu[T] + K @ (x[S] - mu[S])
                C_c = cov[np.ix_(T, T)] - K @ cov[np.ix_(S, T)]
            else:
                m_c, C_c = mu[T], cov[np.ix_(T, T)]
            L = np.linalg.cholesky(C_c + 1e-10 * np.eye(T.size))
            Z[:, T] = m_c + E[:, :T.size] @ L.T
        rows.append(Z)
    return np.asarray(f(np.vstack(rows)), float).reshape(len(masks), n_mc).mean(1)
def shapley_from_values(v, masks) -> np.ndarray:
    """Exact Shapley values phi_j = sum_{S not containing j} w(|S|) [v(S + j) - v(S)] from all 2^M values."""
    M = masks.shape[1]
    idx = {tuple(m): i for i, m in enumerate(masks)}
    phi = np.zeros(M)
    for i, mk in enumerate(masks):
        s = int(mk.sum())
        for j in np.where(~mk)[0]:
            m2 = mk.copy()
            m2[j] = True
            phi[j] += shapley_weight(s, M) * (v[idx[tuple(m2)]] - v[i])
    return phi
def kernel_weight(s: int, M: int) -> float:
    """Shapley kernel pi(s) = (M - 1) / (C(M, s) s (M - s)); infinite at s = 0 and s = M."""
    if s == 0 or s == M:
        return np.inf
    return (M - 1) / (factorial(M) / (factorial(s) * factorial(M - s)) * s * (M - s))
def kernel_shap_from_values(v_sub, masks_sub, v_empty, v_full, weights=None) -> np.ndarray:
    """KernelSHAP: weighted least squares of v(S) - v(empty) on the coalition indicators, with the efficiency
    constraint sum(phi) = v_full - v_empty enforced exactly by eliminating the last feature."""
    Zm = np.asarray(masks_sub, float)
    M = Zm.shape[1]
    w = np.array([kernel_weight(int(z.sum()), M) for z in Zm]) if weights is None else np.asarray(weights, float)
    y = np.asarray(v_sub, float) - v_empty
    tot = v_full - v_empty
    A = Zm[:, :-1] - Zm[:, [-1]]
    r = y - Zm[:, -1] * tot
    AtW = A.T * w
    beta = np.linalg.solve(AtW @ A, AtW @ r)
    return np.append(beta, tot - beta.sum())
