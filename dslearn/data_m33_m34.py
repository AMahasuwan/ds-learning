"""Seeded synthetic test-engineering data for m33 (CNN) and m34 (RNN / LSTM / GRU).
Rule (same as dslearn/data.py): every generator takes a seed and uses np.random.default_rng(seed).
Generators:
    wafer_pattern_maps  2-D fail maps with a defect signature per wafer (m33, 2-D CNN)
    waveform_classes    1-D settling waveforms: clean / glitch / ringing / slow (m33, 1-D CNN)
    temp_ramp_response  temperature profile in, lagged on-chip sensor voltage out (m34, seq2seq)
    drift_windows       sliding windows of a tester drift series for one-step forecasting (m34 vs m28 ARIMA)
"""
from __future__ import annotations
import numpy as np
__all__ = ["WAFER_CLASSES", "WAVE_CLASSES", "wafer_mask", "wafer_pattern_maps", "waveform_classes",
           "temp_ramp_response", "drift_windows"]
WAFER_CLASSES = ["none", "centre", "edge", "scratch", "ring", "random"]
WAVE_CLASSES = ["clean", "glitch", "ringing", "slow"]
def wafer_mask(size: int = 26) -> np.ndarray:
    """Boolean (size, size) mask of the dies that lie on a round wafer."""
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    return np.hypot(xx - c, yy - c) <= c + 0.25
def wafer_pattern_maps(n_per_class: int = 200, size: int = 26, base_fail: tuple = (0.02, 0.08),
                       pattern_fail: float = 0.85, seed: int = 0):
    """Binary wafer fail maps (1 = failing die, 0 = passing or off-wafer) with one spatial signature each.
    Classes (WAFER_CLASSES): none (background only), centre (blob near the centre), edge (outer annulus),
    scratch (a thin straight line at a random angle), ring (donut at mid radius), random (high uniform fail rate).
    Background fail probability per wafer ~ U(base_fail); dies inside the signature fail with ``pattern_fail``.
    Returns X (n, size, size) float32, y (n,) int labels, mask (size, size) bool.
    Example: X, y, mask = wafer_pattern_maps(100, seed=0)
    """
    rng = np.random.default_rng(seed)
    mask = wafer_mask(size)
    c = (size - 1) / 2.0
    R = c
    yy, xx = np.mgrid[0:size, 0:size]
    dx, dy = xx - c, yy - c
    r = np.hypot(dx, dy)
    X, y = [], []
    for k, name in enumerate(WAFER_CLASSES):
        for _ in range(n_per_class):
            p = np.full((size, size), rng.uniform(*base_fail))
            if name == "centre":
                cx, cy = rng.normal(0, 1.2, 2)
                p[np.hypot(dx - cx, dy - cy) < rng.uniform(0.18, 0.32) * R] = pattern_fail
            elif name == "edge":
                p[r > R - rng.uniform(1.5, 3.0)] = pattern_fail
            elif name == "scratch":
                ang = rng.uniform(0, np.pi)
                off = rng.uniform(-0.4, 0.4) * R
                along = dx * np.cos(ang) + dy * np.sin(ang)
                perp = -dx * np.sin(ang) + dy * np.cos(ang)
                half = rng.uniform(0.4, 0.8) * R
                centre_al = rng.uniform(-0.3, 0.3) * R
                p[(np.abs(perp - off) < 0.7) & (np.abs(along - centre_al) < half)] = pattern_fail
            elif name == "ring":
                r0 = rng.uniform(0.45, 0.65) * R
                p[np.abs(r - r0) < rng.uniform(0.8, 1.4)] = pattern_fail
            elif name == "random":
                p[:] = rng.uniform(0.2, 0.35)
            fails = (rng.random((size, size)) < p) & mask
            X.append(fails.astype(np.float32))
            y.append(k)
    X, y = np.stack(X), np.asarray(y)
    order = rng.permutation(len(y))
    return X[order], y[order], mask
def waveform_classes(n_per_class: int = 300, length: int = 128, noise_sd: float = 0.04, seed: int = 0):
    """Digitised step responses of a DUT output after a load step (unit amplitude), one class each (WAVE_CLASSES):
    clean (first-order settle, tau ~ 3 samples), glitch (clean plus a 1-3 sample spike somewhere), ringing (damped
    oscillation after the step), slow (first-order settle with tau ~ 15-25 samples). The step time is random, so a
    model must recognise the shape wherever it occurs. Returns X (n, length) float32, y (n,) int.
    Example: X, y = waveform_classes(200, seed=1)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    X, y = [], []
    for k, name in enumerate(WAVE_CLASSES):
        for _ in range(n_per_class):
            t0 = rng.integers(10, length // 3)
            s = np.clip(t - t0, 0, None).astype(float)
            on = (t >= t0).astype(float)
            if name == "slow":
                w = on * (1 - np.exp(-s / rng.uniform(15, 25)))
            elif name == "ringing":
                w = on * (1 - np.exp(-s / rng.uniform(8, 14)) * np.cos(2 * np.pi * s / rng.uniform(6, 10)))
            else:
                w = on * (1 - np.exp(-s / rng.uniform(2, 4)))
            if name == "glitch":
                tg = rng.integers(5, length - 5)
                wid = rng.integers(1, 4)
                w[tg:tg + wid] += rng.choice([-1, 1]) * rng.uniform(0.4, 0.8)
            w = w * rng.uniform(0.9, 1.1) + rng.normal(0, noise_sd, length)
            X.append(w.astype(np.float32))
            y.append(k)
    X, y = np.stack(X), np.asarray(y)
    order = rng.permutation(len(y))
    return X[order], y[order]
def temp_ramp_response(n_seq: int = 400, length: int = 100, tau: float = 6.0, noise_mv: float = 1.0, seed: int = 0):
    """Temperature-ramp test of an on-chip temperature sensor. Chuck temperature T_t (deg C) follows random ramps
    and soaks between -40 and 125 C; the die lags the chuck with a first-order thermal time constant ``tau``
    (samples): Tdie_t = a Tdie_{t-1} + (1 - a) T_t with a = exp(-1/tau). The sensor reads
    v_t = 600 - 1.8 Tdie_t + 0.002 Tdie_t^2 + noise (mV, PTAT-like slope with a small bow).
    Task: predict v_t from the chuck temperatures T_1..T_t (needs memory of the past because of the lag).
    Returns T (n_seq, length) float32 chuck temperature, Tdie (n_seq, length), V (n_seq, length) float32 mV.
    Example: T, Tdie, V = temp_ramp_response(200, seed=0)
    """
    rng = np.random.default_rng(seed)
    a = np.exp(-1.0 / tau)
    T = np.zeros((n_seq, length))
    for i in range(n_seq):
        level = rng.uniform(-40, 125)
        t = 0
        while t < length:
            target = rng.uniform(-40, 125)
            ramp = int(rng.integers(5, 25))
            soak = int(rng.integers(5, 25))
            seg = np.concatenate([np.linspace(level, target, ramp + 1)[1:], np.full(soak, target)])
            T[i, t:t + seg.size] = seg[:length - t]
            t += seg.size
            level = target
    Tdie = np.zeros_like(T)
    Tdie[:, 0] = T[:, 0]
    for t in range(1, length):
        Tdie[:, t] = a * Tdie[:, t - 1] + (1 - a) * T[:, t]
    V = 600 - 1.8 * Tdie + 0.002 * Tdie ** 2 + rng.normal(0, noise_mv, T.shape)
    return T.astype(np.float32), Tdie, V.astype(np.float32)
def drift_windows(y: np.ndarray, window: int = 24):
    """Sliding windows for one-step forecasting of a series y (e.g. tester_drift_spc().vref_mv).
    Returns Xw (len(y) - window, window) of past values and target (len(y) - window,) = the next value.
    Example: Xw, nxt = drift_windows(np.arange(30.0), window=5)   # Xw[0] = 0..4, nxt[0] = 5
    """
    y = np.asarray(y, float)
    idx = np.arange(window)[None, :] + np.arange(len(y) - window)[:, None]
    return y[idx], y[window:]
