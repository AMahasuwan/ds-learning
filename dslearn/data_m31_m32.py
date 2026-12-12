"""Seeded synthetic electronics / test data for m31 (MLP + backprop) and m32 (training techniques).
Kept separate from dslearn/data.py on purpose (Block 5 agents build in parallel).
Generators:
    thermistor_adc_curve  NTC thermistor read by a 12-bit ADC: code -> temperature (a smooth nonlinear
                          calibration curve, for regression and the universal-approximation demo).
    ws_die_bins           wafer-sort parametrics per die -> final-test outcome (0 pass, 1 leakage fail,
                          2 speed fail), with curved class boundaries and optional nuisance parameters.
    standardise           z-score with statistics from the training rows only.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
__all__ = ["thermistor_adc_curve", "ws_die_bins", "standardise", "WS_FEATURES", "BIN_NAMES"]
WS_FEATURES = ["vth_mv", "ring_osc_mhz", "idd_ua", "leak_na"]
BIN_NAMES = ["pass", "leakage fail", "speed fail"]
def thermistor_adc_curve(n: int = 200, noise_c: float = 0.3, seed: int = 0,
                         r25: float = 10_000.0, beta: float = 3950.0, r_fix: float = 10_000.0,
                         t_min: float = -40.0, t_max: float = 125.0) -> pd.DataFrame:
    """NTC thermistor (R25 = 10 kOhm, B = 3950 K) on the low side of a divider with a fixed 10 kOhm resistor,
    read by a 12-bit ADC. The calibration task: raw ADC code -> temperature in degC.
    R(T) = R25 * exp(B (1/T - 1/298.15)),  code = 4095 * R / (R + R_fix).
    The inverse curve code -> T is S-shaped (steep at both ends), so a straight line fails and an MLP fits it.
    Columns: code (float, with 0.5 LSB noise), code_norm (code / 4095), temp_true, temp_c (reference reading
    with noise_c degC noise). Sorted by code.
    """
    rng = np.random.default_rng(seed)
    t = rng.uniform(t_min, t_max, n)
    tk = t + 273.15
    r = r25 * np.exp(beta * (1.0 / tk - 1.0 / 298.15))
    code = 4095.0 * r / (r + r_fix) + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"code": code, "code_norm": code / 4095.0, "temp_true": t,
                       "temp_c": t + rng.normal(0, noise_c, n)})
    return df.sort_values("code").reset_index(drop=True)
def ws_die_bins(n: int = 1500, seed: int = 0, n_noise: int = 0, label_noise: float = 0.02) -> pd.DataFrame:
    """One row per die: WS parametrics and the FT outcome class.
    vth_mv ~ N(450, 25), ring_osc_mhz ~ N(820, 40) (correlated with vth: higher vth -> slower),
    idd_ua (lognormal, tracks ring_osc), leak_na (lognormal, rises at low vth).
    Classes (on standardised z_vth, z_ro):
      1 leakage fail if z_vth + 0.35 z_ro^2 < -1.0          (low-vth corner, curved boundary)
      2 speed fail   if z_ro < -0.9 + 0.35 z_vth^2 (and not 1) (slow corner, curved the other way)
      0 pass otherwise.
    label_noise: fraction of dies whose class is replaced by a random class (retest / handler noise).
    n_noise: extra nuisance parametrics noise_1..noise_k ~ N(0, 1) with no link to the class (for overfitting demos).
    Columns: die_id, vth_mv, ring_osc_mhz, idd_ua, leak_na, [noise_*], bin (0/1/2), fail (bin > 0).
    """
    rng = np.random.default_rng(seed)
    z_vth = rng.normal(size=n)
    z_ro = -0.3 * z_vth + np.sqrt(1 - 0.09) * rng.normal(size=n)
    vth = 450 + 25 * z_vth
    ro = 820 + 40 * z_ro
    idd = np.exp(np.log(120) + 0.12 * z_ro + 0.05 * rng.normal(size=n))
    leak = np.exp(np.log(5) - 0.5 * z_vth + 0.3 * rng.normal(size=n))
    cls = np.zeros(n, dtype=int)
    cls[z_ro < -0.9 + 0.35 * z_vth ** 2] = 2
    cls[z_vth + 0.35 * z_ro ** 2 < -1.0] = 1
    flip = rng.random(n) < label_noise
    cls[flip] = rng.integers(0, 3, flip.sum())
    df = pd.DataFrame({"die_id": np.arange(n), "vth_mv": vth, "ring_osc_mhz": ro, "idd_ua": idd, "leak_na": leak})
    for j in range(n_noise):
        df[f"noise_{j + 1}"] = rng.normal(size=n)
    df["bin"] = cls
    df["fail"] = (cls > 0).astype(int)
    return df
def standardise(X_train: np.ndarray, *others: np.ndarray):
    """z-score every array with the mean / sd of X_train (never fit the scaler on validation or test rows).
    Returns (Z_train, *Z_others, mean, sd)."""
    X_train = np.asarray(X_train, dtype=float)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    out = [(X_train - mu) / sd] + [(np.asarray(o, dtype=float) - mu) / sd for o in others]
    return (*out, mu, sd)
