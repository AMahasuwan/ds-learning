"""Seeded synthetic test-engineering data for m37 (GANs) and m38 (diffusion basics).
Kept separate from dslearn/data.py so Block 5 builders do not edit the same file.
Generators:
    OFFSET_MIX, mixture_pdf, offset_two_lines   1-D bimodal offset of two fab lines (exact density known)
    device_params                               2-D (vth_mv, log10_ioff) skewed, curved, correlated population
    standardise, unstandardise                  column scaling used before a GAN / diffusion model
    wafer_pattern_map                           small binary wafer fail maps (edge ring, centre, scratch, random)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
__all__ = ["OFFSET_MIX", "mixture_pdf", "mixture_cdf", "offset_two_lines", "device_params",
           "standardise", "unstandardise", "wafer_pattern_map"]
# Input offset (mV) of one amplifier made on two fab lines: 60 % line A, 40 % line B.
OFFSET_MIX: dict[str, tuple[float, ...]] = {"w": (0.6, 0.4), "mu": (-1.0, 1.4), "sd": (0.35, 0.30)}
def mixture_pdf(x, w=OFFSET_MIX["w"], mu=OFFSET_MIX["mu"], sd=OFFSET_MIX["sd"]) -> np.ndarray:
    """Density of a 1-D Gaussian mixture at x (any shape)."""
    x = np.asarray(x, dtype=float)[..., None]
    w, mu, sd = (np.asarray(a, dtype=float) for a in (w, mu, sd))
    return (w * np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))).sum(-1)
def mixture_cdf(x, w=OFFSET_MIX["w"], mu=OFFSET_MIX["mu"], sd=OFFSET_MIX["sd"]) -> np.ndarray:
    """CDF of the same mixture (for a one-sample KS test)."""
    from scipy import stats
    x = np.asarray(x, dtype=float)[..., None]
    return (np.asarray(w) * stats.norm.cdf(x, np.asarray(mu), np.asarray(sd))).sum(-1)
def offset_two_lines(n: int = 4000, seed: int = 0) -> np.ndarray:
    """n offsets (mV) drawn from OFFSET_MIX: a bimodal population (two fab lines)."""
    rng = np.random.default_rng(seed)
    k = rng.choice(2, size=n, p=OFFSET_MIX["w"])
    return np.asarray(OFFSET_MIX["mu"])[k] + np.asarray(OFFSET_MIX["sd"])[k] * rng.normal(size=n)
def device_params(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """WS device parameters of one MOSFET per die: threshold voltage vth_mv and log10 off-current.
    log10_ioff falls with vth (subthreshold slope), bends slightly (quadratic term) and has a
    right-skewed (Gumbel) residual, so the joint is correlated, curved and non-Gaussian.
    """
    rng = np.random.default_rng(seed)
    d = 12.0 * rng.normal(size=n)
    vth = 450.0 + d
    log_ioff = -9.0 - 0.035 * d + 0.0008 * d ** 2 + 0.25 * rng.gumbel(size=n)
    lot = rng.choice(["L1", "L2", "L3", "L4"], size=n)
    return pd.DataFrame({"lot": lot, "vth_mv": vth, "log10_ioff": log_ioff})
def standardise(x: np.ndarray, mean=None, sd=None):
    """Column-wise (x - mean) / sd; returns (z, mean, sd). Pass mean/sd to reuse training statistics."""
    x = np.asarray(x, dtype=float)
    mean = x.mean(0) if mean is None else np.asarray(mean)
    sd = x.std(0) if sd is None else np.asarray(sd)
    return (x - mean) / sd, mean, sd
def unstandardise(z: np.ndarray, mean, sd) -> np.ndarray:
    return np.asarray(z) * np.asarray(sd) + np.asarray(mean)
def wafer_pattern_map(kind: str = "edge_ring", size: int = 24, seed: int = 0) -> np.ndarray:
    """Binary wafer fail map (1 = fail, 0 = pass, NaN = off-wafer) for one spatial signature."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    r = np.hypot(xx - c, yy - c) / (size / 2)
    on = r <= 1.0
    if kind == "edge_ring":
        p = np.where(r > 0.8, 0.7, 0.03)
    elif kind == "centre":
        p = np.where(r < 0.35, 0.6, 0.03)
    elif kind == "scratch":
        p = np.where(np.abs((yy - c) - 0.6 * (xx - c)) < 1.0, 0.8, 0.03)
    else:
        p = np.full_like(r, 0.08)
    m = (rng.random((size, size)) < p).astype(float)
    m[~on] = np.nan
    return m
