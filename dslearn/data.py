"""Seeded synthetic data generators for the course.

Rule for content agents: every generator takes a seed argument and uses
np.random.default_rng(seed), so every learner sees the same numbers.
Add new generators here (e.g. leakage_current, wafer_map, adc_inl) rather than inside notebooks.
"""
from __future__ import annotations

import numpy as np


def resistor_values(n: int = 1000, nominal: float = 1000.0, tol_pct: float = 1.0, seed: int = 0) -> np.ndarray:
    """Measured resistances (ohm) of n resistors from one reel.

    The tolerance band (nominal +/- tol_pct %) is treated as +/- 3 sigma of a normal
    distribution, so about 99.7 % of parts fall inside the band.

    Example: resistor_values(500, nominal=10e3, tol_pct=5, seed=1)
    """
    if n <= 0:
        raise ValueError("n must be a positive integer")
    if tol_pct < 0:
        raise ValueError("tol_pct must be >= 0")
    rng = np.random.default_rng(seed)
    sigma = nominal * tol_pct / 100.0 / 3.0
    return rng.normal(loc=nominal, scale=sigma, size=n)


def dac_transfer(n_bits: int = 10, vref: float = 2.5, gain_err_pct: float = 0.4, offset_mv: float = 3.0,
                 bow_lsb: float = 1.5, noise_lsb: float = 0.15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Measured output voltage (V) of a DAC at every code (m07 linear regression).

    Ideal: v = code * LSB with LSB = vref / 2**n_bits. The simulated part adds a gain error
    (gain_err_pct %), an offset (offset_mv mV), a parabolic integral non-linearity bow of
    bow_lsb LSB peak at mid-scale and Gaussian measurement noise of noise_lsb LSB rms.
    Returns (codes, volts). Example: codes, v = dac_transfer(10, seed=1)
    """
    if n_bits < 2:
        raise ValueError("n_bits must be >= 2")
    rng = np.random.default_rng(seed)
    codes = np.arange(2 ** n_bits)
    lsb = vref / 2 ** n_bits
    u = codes / codes[-1]
    bow = bow_lsb * 4.0 * u * (1.0 - u)
    volts = (offset_mv / 1000.0 + codes * lsb * (1.0 + gain_err_pct / 100.0)
             + (bow + rng.normal(0.0, noise_lsb, codes.size)) * lsb)
    return codes, volts


def ws_ft_params(n: int = 600, seed: int = 0):
    """Synthetic die-level table: wafer-sort (WS) parameters and one final-test (FT) result (m07).

    Columns: lot (A/B/C), vref_ws_mv, iq_ws_ua, ileak_ws_na, temp_c (FT handler temperature),
    vref_ft_mv (target). Ground truth (used to check the fit):
        vref_ft_mv = 2.0 + 0.98*vref_ws_mv + 0.15*iq_ws_ua - 0.012*(temp_c-25) + lot shift + noise
    with lot shift A=0, B=+0.6, C=-0.4 mV and noise sd 0.25 mV. ileak_ws_na has no effect
    (a decoy) and iq_ws_ua is correlated with vref_ws_mv (r about 0.6).
    Example: df = ws_ft_params(600, seed=0)
    """
    import pandas as pd

    if n <= 10:
        raise ValueError("n must be > 10")
    rng = np.random.default_rng(seed)
    lot = rng.choice(np.array(["A", "B", "C"]), size=n)
    vref_ws = rng.normal(1250.0, 1.5, n)
    iq_ws = 42.0 + 0.8 * (vref_ws - 1250.0) + rng.normal(0.0, 1.6, n)
    ileak = rng.lognormal(0.0, 0.5, n)
    temp = rng.choice(np.array([25.0, 85.0, 125.0]), size=n)
    shift = np.select([lot == "B", lot == "C"], [0.6, -0.4], 0.0)
    vref_ft = (2.0 + 0.98 * vref_ws + 0.15 * iq_ws - 0.012 * (temp - 25.0) + shift
               + rng.normal(0.0, 0.25, n))
    return pd.DataFrame({"lot": lot, "vref_ws_mv": vref_ws, "iq_ws_ua": iq_ws, "ileak_ws_na": ileak,
                         "temp_c": temp, "vref_ft_mv": vref_ft})


def wafer_defects(n: int = 300, alpha: float = 0.0, seed: int = 0):
    """Defect counts per wafer vs process parameters, with wafer area as exposure (m10 GLMs).

    Columns: wafer_mm (150/200/300), area_cm2 (inspected area), anneal_c, etch_s, chamber (A/B),
    defects (count). Ground truth (log link, area as offset):
        log mu = log(area_cm2) + log(0.02) + 0.15*(anneal_c-1000)/10 - 0.10*(etch_s-60)/10 + 0.30*[chamber B]
    i.e. 0.02 defects/cm2 for a nominal wafer in chamber A. alpha = 0 gives Poisson counts;
    alpha > 0 gives negative-binomial counts with Var = mu + alpha*mu^2 (overdispersion, a
    wafer-to-wafer random rate drawn from a Gamma with mean 1 and variance alpha).
    Example: df = wafer_defects(300, alpha=0.3, seed=1)
    """
    import pandas as pd

    if n <= 10:
        raise ValueError("n must be > 10")
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    rng = np.random.default_rng(seed)
    wafer_mm = rng.choice(np.array([150, 200, 300]), size=n, p=[0.2, 0.5, 0.3])
    area = np.pi * (wafer_mm / 20.0 - 0.3) ** 2            # cm2 inside a 3 mm edge exclusion
    anneal = rng.normal(1000.0, 15.0, n)
    etch = rng.uniform(40.0, 80.0, n)
    chamber = rng.choice(np.array(["A", "B"]), size=n)
    log_mu = (np.log(area) + np.log(0.02) + 0.15 * (anneal - 1000.0) / 10.0 - 0.10 * (etch - 60.0) / 10.0
              + 0.30 * (chamber == "B"))
    mu = np.exp(log_mu)
    if alpha > 0:
        mu = mu * rng.gamma(shape=1.0 / alpha, scale=alpha, size=n)
    defects = rng.poisson(mu)
    return pd.DataFrame({"wafer_mm": wafer_mm, "area_cm2": area, "anneal_c": anneal, "etch_s": etch,
                         "chamber": chamber, "defects": defects})


def stress_life(n: int = 200, shape: float = 2.0, seed: int = 0):
    """Hours to first failure under voltage and temperature stress: positive, right-skewed (m10 Gamma GLM).

    Columns: vstress_v (1.1..1.5 V), temp_c (85/105/125), life_h. Ground truth (log link):
        log E[life_h] = log(2000) - 4.0*(vstress_v-1.2) - 0.02*(temp_c-85)
    with Gamma noise of the given shape (coefficient of variation = 1/sqrt(shape)).
    Example: df = stress_life(200, shape=2.0, seed=3)
    """
    import pandas as pd

    if shape <= 0:
        raise ValueError("shape must be > 0")
    rng = np.random.default_rng(seed)
    v = rng.uniform(1.1, 1.5, n)
    temp = rng.choice(np.array([85.0, 105.0, 125.0]), size=n)
    mu = np.exp(np.log(2000.0) - 4.0 * (v - 1.2) - 0.02 * (temp - 85.0))
    life = rng.gamma(shape=shape, scale=mu / shape)
    return pd.DataFrame({"vstress_v": v, "temp_c": temp, "life_h": life})


def failbin_tests(n: int = 900, rho: float = 0.0, seed: int = 0):
    """Three test results per failing/passing device and its final bin (m11 naive Bayes).

    Bins (classes): "PASS" (60 %), "LEAK" (25 %, high Iddq), "VREF" (15 %, shifted reference).
    Columns: iddq_ua (log-normal: use log10), vref_mv, fmax_mhz, bin. Inside every bin,
    log10(iddq) and vref have correlation rho, so rho = 0 satisfies the naive-Bayes assumption
    and |rho| near 1 breaks it. Example: df = failbin_tests(900, rho=0.6, seed=2)
    """
    import pandas as pd

    if not -0.99 <= rho <= 0.99:
        raise ValueError("rho must be in [-0.99, 0.99]")
    rng = np.random.default_rng(seed)
    names = np.array(["PASS", "LEAK", "VREF"])
    y = rng.choice(names, size=n, p=[0.60, 0.25, 0.15])
    mean = {"PASS": (0.0, 1250.0, 105.0), "LEAK": (0.8, 1249.0, 101.0), "VREF": (0.1, 1256.0, 104.0)}
    sd = {"PASS": (0.25, 2.0, 3.0), "LEAK": (0.35, 2.5, 4.0), "VREF": (0.25, 3.0, 3.0)}
    out = np.empty((n, 3))
    for c in names:
        idx = np.flatnonzero(y == c)
        m, s = np.array(mean[c]), np.array(sd[c])
        cov = np.diag(s ** 2)
        cov[0, 1] = cov[1, 0] = rho * s[0] * s[1]
        out[idx] = rng.multivariate_normal(m, cov, size=idx.size)
    return pd.DataFrame({"iddq_ua": 10.0 ** out[:, 0], "vref_mv": out[:, 1], "fmax_mhz": out[:, 2], "bin": y})


def tester_log_keywords(n: int = 600, seed: int = 0):
    """Keyword counts from tester log messages and the engineer's root-cause label (m11 multinomial NB).

    Returns (X, vocab, y): X is an (n, 12) integer count matrix, vocab the 12 keywords, y the label
    in {"contact", "power", "timing"} (45 / 30 / 25 %). Each log has Poisson(3)+1 words drawn from
    a label-specific word distribution; some words are rare, so some (word, label) counts are zero
    and Laplace smoothing matters. Example: X, vocab, y = tester_log_keywords(600, seed=4)
    """
    rng = np.random.default_rng(seed)
    vocab = ["open", "short", "continuity", "retest", "overcurrent", "clamp", "vdd", "iddq",
             "setup", "hold", "strobe", "fmax"]
    labels = np.array(["contact", "power", "timing"])
    weights = {
        "contact": [8, 3, 9, 6, 0.5, 1, 1, 0.5, 0.3, 0.3, 0.6, 0],
        "power": [0.5, 2, 0.5, 3, 7, 6, 8, 7, 0, 0.3, 0.3, 0.5],
        "timing": [0.3, 0, 0.5, 4, 0.3, 0.5, 2, 0.5, 6, 6, 8, 7],
    }
    y = rng.choice(labels, size=n, p=[0.45, 0.30, 0.25])
    X = np.zeros((n, len(vocab)), dtype=int)
    for i, c in enumerate(y):
        p = np.asarray(weights[c], dtype=float)
        X[i] = rng.multinomial(rng.poisson(3) + 1, p / p.sum())
    return X, vocab, y


_WIDE_GROUPS = [("vref_mv", 1250.0, 1.5), ("iq_ua", 42.0, 1.6), ("ileak_na", 1.0, 0.3),
                ("vos_uv", 0.0, 50.0), ("fosc_khz", 1000.0, 8.0), ("rdson_mohm", 120.0, 4.0)]


def ws_ft_wide(n: int = 240, per_group: int = 5, within_r: float = 0.92, noise_sd: float = 1.5, seed: int = 0):
    """Wide, collinear die-level table for m08: 30 wafer-sort parameters, one final-test target.

    Six circuit blocks (vref_mv, iq_ua, ileak_na, vos_uv, fosc_khz, rdson_mohm) are each measured at
    per_group test conditions c1..c5. Readings of one block share a latent die value, so they are
    strongly correlated (within-block r about within_r); blocks are independent and on very different
    scales (mV near 1250, uV near 0, kHz near 1000), so scaling matters. Column lot is A/B/C.
    Ground truth (only 3 of the 30 columns matter), in standardised units z = (x - centre)/scale:
        ft_gain_err_ppm = 50 + 3.0*z(vref_mv_c1) - 2.0*z(vos_uv_c3) + 1.5*z(fosc_khz_c2) + noise(noise_sd)
    df.attrs["true_coef"] holds the raw-unit slopes of all 30 columns (zeros for the decoys).
    Example: df = ws_ft_wide(240, seed=0)
    """
    import pandas as pd

    if n <= 10 or per_group < 1 or not 0.0 <= within_r < 1.0:
        raise ValueError("need n > 10, per_group >= 1 and 0 <= within_r < 1")
    rng = np.random.default_rng(seed)
    e_sd = np.sqrt((1.0 - within_r) / within_r) if within_r > 0 else 1e6
    cols, true = {"lot": rng.choice(np.array(["A", "B", "C"]), size=n)}, {}
    zs = {}
    for name, centre, scale in _WIDE_GROUPS:
        latent = rng.normal(0.0, 1.0, n)
        for k in range(1, per_group + 1):
            z = (latent + e_sd * rng.normal(0.0, 1.0, n)) / np.sqrt(1.0 + e_sd ** 2)
            col = f"{name}_c{k}"
            cols[col] = centre + scale * z
            zs[col] = z
            true[col] = 0.0
    effects = {"vref_mv_c1": 3.0, "vos_uv_c3": -2.0, "fosc_khz_c2": 1.5}
    y = 50.0 + rng.normal(0.0, noise_sd, n)
    scales = {f"{nm}_c{k}": sc for nm, _c, sc in _WIDE_GROUPS for k in range(1, per_group + 1)}
    for col, b in effects.items():
        if col in zs:
            y = y + b * zs[col]
            true[col] = b / scales[col]
    cols["ft_gain_err_ppm"] = y
    df = pd.DataFrame(cols)
    df.attrs["true_coef"] = true
    return df


def ws_ft_fail(n: int = 4000, fail_rate: float = 0.05, seed: int = 0):
    """Die-level wafer-sort parameters and a binary final-test outcome for m09 (logistic regression).

    Columns: lot (A/B/C/D), vref_ws_mv, iq_ws_ua, ileak_ws_na, vos_ws_uv, ft_fail (1 = fails FT).
    Ground truth is a logistic model, P(fail) = sigmoid(b0 + eta) with
        eta = 1.4*(vref_ws_mv - 1250)/1.5 + 1.1*log(ileak_ws_na)/0.6 + 0.6*vos_ws_uv/40
    (iq_ws_ua is a decoy correlated with vref, r about 0.6). b0 is solved so that the expected fail
    rate of the sample equals fail_rate. Lots shift vref by A 0, B +0.5, C -0.5, D +1.0 mV.
    df.attrs holds "true_coef" (raw-unit slopes on vref_ws_mv, iq_ws_ua, log_ileak, vos_ws_uv) and "b0".
    Example: df = ws_ft_fail(4000, fail_rate=0.05, seed=0)
    """
    import pandas as pd

    if n <= 10 or not 0.0 < fail_rate < 1.0:
        raise ValueError("need n > 10 and 0 < fail_rate < 1")
    rng = np.random.default_rng(seed)
    lot = rng.choice(np.array(["A", "B", "C", "D"]), size=n)
    shift = np.select([lot == "B", lot == "C", lot == "D"], [0.5, -0.5, 1.0], 0.0)
    vref = rng.normal(1250.0, 1.5, n) + shift
    iq = 42.0 + 0.8 * (vref - 1250.0) + rng.normal(0.0, 1.6, n)
    ileak = rng.lognormal(0.0, 0.6, n)
    vos = rng.normal(0.0, 40.0, n)
    eta = 1.4 * (vref - 1250.0) / 1.5 + 1.1 * np.log(ileak) / 0.6 + 0.6 * vos / 40.0
    lo, hi = -40.0, 40.0
    for _ in range(200):                       # bisection: mean sigmoid(b0 + eta) = fail_rate
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(mid + eta)))) < fail_rate:
            lo = mid
        else:
            hi = mid
    b0 = 0.5 * (lo + hi)
    p = 1.0 / (1.0 + np.exp(-(b0 + eta)))
    fail = (rng.uniform(size=n) < p).astype(int)
    df = pd.DataFrame({"lot": lot, "vref_ws_mv": vref, "iq_ws_ua": iq, "ileak_ws_na": ileak,
                       "vos_ws_uv": vos, "ft_fail": fail})
    df.attrs["true_coef"] = {"vref_ws_mv": 1.4 / 1.5, "iq_ws_ua": 0.0, "log_ileak": 1.1 / 0.6, "vos_ws_uv": 0.6 / 40.0}
    df.attrs["b0"] = b0 - 1.4 * 1250.0 / 1.5
    return df


def paired_parametrics(n_good: int = 900, n_bad: int = 100, rho: float = 0.9, seed: int = 0):
    """Two correlated wafer-sort parametrics for good and bad dies (m12 LDA / QDA).

    Good dies: bivariate normal, vref_mv mean 1250 sd 1.5, iq_ua mean 42 sd 1.2, correlation rho.
    Bad dies (a defect mechanism that breaks the vref-iq tracking): centred 2.2 good-sd off the
    correlation line along the minor axis (vref high, iq low in standard units), wider spread and
    correlation 0.3. Most bad dies stay inside each test's own +/-3 sd limits, so per-test limits miss
    them while a Mahalanobis (ellipse) limit catches them.
    Columns: vref_mv, iq_ua, bad (0 good / 1 bad). Example: df = paired_parametrics(seed=1)
    """
    import pandas as pd

    if n_good < 10 or n_bad < 2:
        raise ValueError("need n_good >= 10 and n_bad >= 2")
    if not -0.99 <= rho <= 0.99:
        raise ValueError("rho must be in [-0.99, 0.99]")
    rng = np.random.default_rng(seed)
    z_good = rng.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], n_good)
    shift = 2.2 * np.array([1.0, -1.0]) / np.sqrt(2.0)
    z_bad = rng.multivariate_normal(shift, [[0.8, 0.3 * 0.8], [0.3 * 0.8, 0.8]], n_bad)
    z = np.vstack([z_good, z_bad])
    bad = np.r_[np.zeros(n_good, dtype=int), np.ones(n_bad, dtype=int)]
    order = rng.permutation(z.shape[0])
    z, bad = z[order], bad[order]
    return pd.DataFrame({"vref_mv": 1250.0 + 1.5 * z[:, 0], "iq_ua": 42.0 + 1.2 * z[:, 1], "bad": bad})


def wafer_map_param(radius: int = 20, noise_sd: float = 0.4, n_outliers: int = 15, outlier_size: float = 3.0,
                    seed: int = 0):
    """One parametric (e.g. a threshold-voltage offset in mV) measured on every die of a round wafer (m13 kNN).

    Dies sit on an integer grid (x, y) with x**2 + y**2 <= radius**2. The true value is a smooth
    wafer signature: a radial bowl (edge dies about +2 mV) plus a left-right gradient (+-0.8 mV).
    Measurements add Gaussian noise (noise_sd). n_outliers isolated dies get +/- outlier_size mV extra
    (random sign): these are the single-die defects that neighbourhood methods should flag.
    Columns: x, y, value, trend (noise-free signature), is_outlier. Example: df = wafer_map_param(seed=3)
    """
    import pandas as pd

    if radius < 3:
        raise ValueError("radius must be >= 3")
    rng = np.random.default_rng(seed)
    g = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(g, g)
    keep = xx ** 2 + yy ** 2 <= radius ** 2
    x, y = xx[keep].astype(float), yy[keep].astype(float)
    r2 = (x ** 2 + y ** 2) / radius ** 2
    trend = 2.0 * r2 + 0.8 * x / radius
    value = trend + rng.normal(0.0, noise_sd, x.size)
    is_out = np.zeros(x.size, dtype=bool)
    if n_outliers:
        idx = rng.choice(x.size, size=min(n_outliers, x.size), replace=False)
        value[idx] += outlier_size * rng.choice(np.array([-1.0, 1.0]), size=idx.size)
        is_out[idx] = True
    return pd.DataFrame({"x": x, "y": y, "value": value, "trend": trend, "is_outlier": is_out})
def ws_ring_screen(n: int = 1200, radius: float = 1.6, flip: float = 0.03, seed: int = 0):
    """Two WS readings in very different units and an FT outcome with a curved (ring) boundary (m14 SVM).
    vref_ws_mv = 1250 + 1.5*z1 (mV) and idd_ws_ma = 3.2 + 0.05*z2 (mA), z1, z2 standard normal,
    correlated r = 0.3. A die fails FT when it is far from nominal in either direction:
    ft_fail = 1 if z1**2 + z2**2 > radius**2 (a two-sided, circular spec window), then a share flip of
    labels is flipped at random (tester noise, marginal dies). Lots A-D shift z1 by 0, +0.2, -0.2, +0.4.
    Columns: lot, vref_ws_mv, idd_ws_ma, ft_fail. The fail rate is about 25 % for radius 1.6.
    Example: df = ws_ring_screen(1200, seed=0)
    """
    import pandas as pd
    if n <= 10 or radius <= 0 or not 0.0 <= flip < 0.5:
        raise ValueError("need n > 10, radius > 0 and 0 <= flip < 0.5")
    rng = np.random.default_rng(seed)
    lot = rng.choice(np.array(["A", "B", "C", "D"]), size=n)
    shift = np.select([lot == "B", lot == "C", lot == "D"], [0.2, -0.2, 0.4], 0.0)
    z1 = rng.normal(0.0, 1.0, n) + shift
    z2 = 0.3 * (z1 - shift) + np.sqrt(1 - 0.09) * rng.normal(0.0, 1.0, n)
    fail = (z1 ** 2 + z2 ** 2 > radius ** 2).astype(int)
    flip_mask = rng.random(n) < flip
    fail[flip_mask] = 1 - fail[flip_mask]
    return pd.DataFrame({"lot": lot, "vref_ws_mv": 1250.0 + 1.5 * z1, "idd_ws_ma": 3.2 + 0.05 * z2,
                         "ft_fail": fail})
def ws_rule_screen(n: int = 3000, base_rate: float = 0.02, seed: int = 0):
    """Die-level WS readings whose FT fails follow threshold rules (m15 decision trees).
    Columns: lot (A-D), vref_ws_mv ~ N(1250, 1.5), ileak_ws_na ~ lognormal(0, 0.6), iq_ws_ua (correlated
    with vref), vos_ws_uv ~ N(0, 40), noise_cont (continuous, no signal), noise_flag (0/1, no signal),
    ft_fail. Ground truth: P(fail) = 0.85 if (vref_ws_mv > 1251.5 and ileak_ws_na > 1.6)
    or |vos_ws_uv| > 95, else base_rate. Lot D shifts vref by +0.5 mV (held-out lot).
    df.attrs["rule"] holds the rule in words. Example: df = ws_rule_screen(3000, seed=0)
    """
    import pandas as pd
    if n <= 10 or not 0.0 <= base_rate < 0.85:
        raise ValueError("need n > 10 and 0 <= base_rate < 0.85")
    rng = np.random.default_rng(seed)
    lot = rng.choice(np.array(["A", "B", "C", "D"]), size=n)
    vref = rng.normal(1250.0, 1.5, n) + np.where(lot == "D", 0.5, 0.0)
    ileak = rng.lognormal(0.0, 0.6, n)
    iq = 42.0 + 0.8 * (vref - 1250.0) + rng.normal(0.0, 1.6, n)
    vos = rng.normal(0.0, 40.0, n)
    risky = ((vref > 1251.5) & (ileak > 1.6)) | (np.abs(vos) > 95.0)
    fail = (rng.random(n) < np.where(risky, 0.85, base_rate)).astype(int)
    df = pd.DataFrame({"lot": lot, "vref_ws_mv": vref, "ileak_ws_na": ileak, "iq_ws_ua": iq, "vos_ws_uv": vos,
                       "noise_cont": rng.normal(0.0, 1.0, n), "noise_flag": rng.integers(0, 2, n),
                       "ft_fail": fail})
    df.attrs["rule"] = "fail if (vref_ws_mv > 1251.5 and ileak_ws_na > 1.6) or |vos_ws_uv| > 95"
    return df


def ws_ft_ensemble(n: int = 3000, fail_rate: float = 0.08, n_noise: int = 4, lot_sd: float = 0.8, seed: int = 0):
    """Die-level WS parameters with a NON-linear, interacting FT truth (m16 random forest, m17 gradient boosting).

    Six lots A-F. Columns: lot, vref_ws_mv, vref_dup_mv (a second vref probe, r about 0.97: correlated twin),
    ileak_ws_na (log-normal), vos_ws_uv, idd_ws_ma, chuck_temp_c (lot-level tester setting: constant within
    a lot plus small noise, so it identifies the lot), noise_1..noise_{n_noise} (no signal),
    ft_gain_ppm (continuous FT gain error) and ft_fail (1 = fails FT).
    Truth (log-odds, z = standardised input):
        eta = b0 + 0.9*z_vref**2 + 1.6*z_leak*[vos > 0] + 2.0*[idd_ws_ma > 5.45] + u_lot
    i.e. a U-shaped vref window, a leakage x offset interaction and an Idd step, plus an unexplained lot
    effect u_lot ~ N(0, lot_sd) that chuck_temp_c can only "explain" by recognising the lot (leakage under
    random splits). b0 is solved so that the mean fail probability equals fail_rate.
        ft_gain_ppm = 40*tanh(z_vref) + 15*z_leak*[vos > 0] + 25*[idd > 5.45] + 10*u_lot + N(0, 8)
    df.attrs: "rule" (text), "informative" (column list), "b0". Example: df = ws_ft_ensemble(3000, seed=1)
    """
    import pandas as pd

    if n < 60 or not 0.0 < fail_rate < 1.0 or n_noise < 0:
        raise ValueError("need n >= 60, 0 < fail_rate < 1 and n_noise >= 0")
    rng = np.random.default_rng(seed)
    lots = np.array(list("ABCDEF"))
    lot = rng.choice(lots, size=n)
    u = dict(zip(lots, rng.normal(0.0, lot_sd, lots.size)))
    temp0 = dict(zip(lots, rng.normal(25.0, 2.0, lots.size)))
    u_lot = np.array([u[k] for k in lot])
    z_vref = rng.normal(0.0, 1.0, n)
    vref = 1250.0 + 1.5 * z_vref
    vref_dup = vref + rng.normal(0.0, 0.35, n)
    z_leak = rng.normal(0.0, 1.0, n)
    ileak = np.exp(0.6 * z_leak)
    vos = rng.normal(0.0, 40.0, n)
    idd = rng.normal(5.0, 0.3, n)
    temp = np.array([temp0[k] for k in lot]) + rng.normal(0.0, 0.1, n)
    eta = 0.9 * z_vref ** 2 + 1.6 * z_leak * (vos > 0) + 2.0 * (idd > 5.45) + u_lot
    lo, hi = -40.0, 40.0
    for _ in range(200):                       # bisection: mean sigmoid(b0 + eta) = fail_rate
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(mid + eta)))) < fail_rate:
            lo = mid
        else:
            hi = mid
    b0 = 0.5 * (lo + hi)
    fail = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(b0 + eta)))).astype(int)
    gain = (40.0 * np.tanh(z_vref) + 15.0 * z_leak * (vos > 0) + 25.0 * (idd > 5.45) + 10.0 * u_lot
            + rng.normal(0.0, 8.0, n))
    cols = {"lot": lot, "vref_ws_mv": vref, "vref_dup_mv": vref_dup, "ileak_ws_na": ileak, "vos_ws_uv": vos,
            "idd_ws_ma": idd, "chuck_temp_c": temp}
    for k in range(1, n_noise + 1):
        cols[f"noise_{k}"] = rng.normal(0.0, 1.0, n)
    cols["ft_gain_ppm"] = gain
    cols["ft_fail"] = fail
    df = pd.DataFrame(cols)
    df.attrs["rule"] = "log-odds = b0 + 0.9 z_vref^2 + 1.6 z_leak [vos > 0] + 2 [idd > 5.45 mA] + lot effect"
    df.attrs["informative"] = ["vref_ws_mv", "ileak_ws_na", "vos_ws_uv", "idd_ws_ma"]
    df.attrs["b0"] = b0
    return df


def site_clusters(n: int = 1200, n_sites: int = 4, sep: float = 1.0, iq_sd: float = 200.0, seed: int = 0):
    """Die-level FT parametrics from a multi-site tester whose sites carry small offsets (m18 k-means).

    Each die is tested on one of n_sites sites (0..n_sites-1, about equal counts). Site s adds an offset to
    vos_uv (offset voltage, uV; within-site sd 15) and idd_ma (supply current, mA; within-site sd 0.04).
    The offsets sit on a circle: vos offset = sep*60*cos(2 pi s / n_sites), idd offset = sep*0.15*sin(...),
    so the sites are well separated when sep >= 1 and overlap when sep < 0.5.
    iq_ua is a third reading with a large spread (sd iq_sd uA) and NO site structure: it dominates raw
    Euclidean distances (the scaling lesson). Columns: site, lot (A-C), vos_uv, idd_ma, iq_ua.
    Example: df = site_clusters(1200, n_sites=4, seed=1)
    """
    import pandas as pd

    if n < 20 or n_sites < 1 or sep < 0:
        raise ValueError("need n >= 20, n_sites >= 1 and sep >= 0")
    rng = np.random.default_rng(seed)
    site = rng.permutation(np.arange(n) % n_sites)
    ang = 2.0 * np.pi * site / n_sites + np.pi / 4.0
    vos = 2.0 + sep * 60.0 * np.cos(ang) + rng.normal(0.0, 15.0, n)
    idd = 5.0 + sep * 0.15 * np.sin(ang) + rng.normal(0.0, 0.04, n)
    iq = 1500.0 + rng.normal(0.0, iq_sd, n)
    lot = rng.choice(np.array(list("ABC")), size=n)
    df = pd.DataFrame({"site": site, "lot": lot, "vos_uv": vos, "idd_ma": idd, "iq_ua": iq})
    df.attrs["truth"] = f"{n_sites} tester sites, offsets on a circle of radius sep*(60 uV, 0.15 mA); iq_ua is pure noise"
    return df


def bimodal_population(n: int = 1500, frac_b: float = 0.3, shift: float = 1.0, fail_a: float = 0.02,
                       fail_b: float = 0.25, seed: int = 0):
    """Two process populations mixed in one lot (m19 Gaussian mixtures and EM).

    Population A (share 1 - frac_b): vth_mv ~ 450 + correlated noise, log10_ileak around -1.0 (0.1 nA).
    Population B (share frac_b): shifted by shift*(25 mV, 0.6 decade), wider and with a different tilt,
    e.g. a second implant dose or a drifted furnace. Within A: sd (8 mV, 0.15 dec), corr +0.6;
    within B: sd (12 mV, 0.25 dec), corr -0.3. FT fail probability fail_a in A and fail_b in B, so the
    posterior P(B | x) is a screening score. Columns: pop (0 = A, 1 = B), vth_mv, log10_ileak, ft_fail.
    df.attrs: "means" (2x2), "covs" (2x2x2), "weights". Example: df = bimodal_population(1500, seed=1)
    """
    import pandas as pd

    if n < 20 or not 0.0 < frac_b < 1.0:
        raise ValueError("need n >= 20 and 0 < frac_b < 1")
    rng = np.random.default_rng(seed)
    mu = np.array([[450.0, -1.0], [450.0 + 25.0 * shift, -1.0 + 0.6 * shift]])
    sd = np.array([[8.0, 0.15], [12.0, 0.25]])
    rho = np.array([0.6, -0.3])
    covs = np.array([[[s[0] ** 2, r * s[0] * s[1]], [r * s[0] * s[1], s[1] ** 2]] for s, r in zip(sd, rho)])
    pop = (rng.uniform(size=n) < frac_b).astype(int)
    Z = rng.normal(size=(n, 2))
    X = np.empty((n, 2))
    for k in (0, 1):
        m = pop == k
        X[m] = mu[k] + Z[m] @ np.linalg.cholesky(covs[k]).T
    fail = (rng.uniform(size=n) < np.where(pop == 1, fail_b, fail_a)).astype(int)
    df = pd.DataFrame({"pop": pop, "vth_mv": X[:, 0], "log10_ileak": X[:, 1], "ft_fail": fail})
    df.attrs["means"] = mu
    df.attrs["covs"] = covs
    df.attrs["weights"] = np.array([1.0 - frac_b, frac_b])
    return df
def corr_pair(n: int = 400, rho: float = 0.8, sd_ratio: float = 1.0, seed: int = 0):
    """Two correlated WS readings for 2-D PCA (m22): vref_ws_mv and iq_ws_ua.
    z ~ N(0, [[1, rho], [rho, 1]]); vref = 1250 + 1.5 z1, iq = 42 + 1.5 sd_ratio z2 (iq in uA).
    Example: df = corr_pair(400, rho=0.8, seed=0)
    """
    import pandas as pd
    if not -0.999 <= rho <= 0.999 or n < 3:
        raise ValueError("need |rho| <= 0.999 and n >= 3")
    rng = np.random.default_rng(seed)
    z1 = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(1.0 - rho ** 2) * rng.normal(size=n)
    return pd.DataFrame({"vref_ws_mv": 1250.0 + 1.5 * z1, "iq_ws_ua": 42.0 + 1.5 * sd_ratio * z2})
WS_PCA_FACTORS = ["f1_gate_oxide (radial, uniform)", "f2_sheet_res (heavy-tailed, Laplace)",
                  "f3_implant (two chambers, bimodal)"]
def ws_parametric_pca(n: int = 1600, n_tests: int = 40, noise_sd: float = 0.35, lot_shift: float = 1.5,
                      n_outliers: int = 16, seed: int = 0):
    """High-dimensional WS parametric table driven by 3 hidden process factors (m22 PCA, m23 ICA, m25).
    Four lots A-D (equal share). Each die has 3 latent factors with unit variance and distinct
    NON-Gaussian shapes: f1 uniform (radial gate-oxide gradient), f2 Laplace (sheet resistance, heavy
    tails), f3 bimodal +-1 (two implant chambers). Test j (columns t01_... t{n_tests}_...) is
        z_j = sum_k L[j, k] * f_k + noise_sd * e_j,   x_j = mean_j + scale_j * z_j
    with loadings L = structured overlapping groups times factor strengths c = (3, 2, 1.3), and units whose
    scale_j spans 1e-3 to 50 (covariance PCA without scaling is dominated by the large-unit tests).
    The last 4 tests carry no factor (pure noise). Lot D has f1 shifted by +lot_shift (an excursion for
    multivariate SPC). Outliers (lots A-C only): n_outliers // 2 dies of type "spe" (three tests of one
    group pushed 2.5 sd against the correlation: inside univariate limits, breaks the correlation) and the
    rest of type "t2" (f2 set to +-4.5: far along a normal process axis, correlation intact).
    Columns: die, lot, test columns, f1, f2, f3 (the hidden truth), outlier ("none" / "spe" / "t2").
    df.attrs: "tests", "loadings" (n_tests x 3, includes c), "means", "scales", "factors".
    Example: df = ws_parametric_pca(seed=0); X = df[df.attrs["tests"]].to_numpy()
    """
    import pandas as pd
    if n < 100 or n_tests < 10:
        raise ValueError("need n >= 100 and n_tests >= 10")
    rng = np.random.default_rng(seed)
    base = ["vtn_mv", "vtp_mv", "idsat_ua", "ioff_na", "iq_ua", "rpoly_ohm", "rmet_mohm", "tpd_ps",
            "vref_mv", "fosc_khz", "vos_uv", "gm_ms", "ibias_ua", "ileak_na"]
    scale_of = {"vtn_mv": 4.0, "vtp_mv": 5.0, "idsat_ua": 25.0, "ioff_na": 0.002, "iq_ua": 0.8, "rpoly_ohm": 12.0,
                "rmet_mohm": 0.5, "tpd_ps": 3.0, "vref_mv": 1.5, "fosc_khz": 50.0, "vos_uv": 6.0, "gm_ms": 0.02,
                "ibias_ua": 0.3, "ileak_na": 0.01}
    mean_of = {"vtn_mv": 450.0, "vtp_mv": -480.0, "idsat_ua": 520.0, "ioff_na": 0.05, "iq_ua": 42.0,
               "rpoly_ohm": 300.0, "rmet_mohm": 35.0, "tpd_ps": 85.0, "vref_mv": 1250.0, "fosc_khz": 3200.0,
               "vos_uv": 0.0, "gm_ms": 1.2, "ibias_ua": 10.0, "ileak_na": 0.3}
    names, means, scales = [], [], []
    for j in range(n_tests):
        b = base[j % len(base)]
        names.append(f"t{j + 1:02d}_{b}")
        means.append(mean_of[b])
        scales.append(scale_of[b] * rng.uniform(0.8, 1.25))
    n_sig = n_tests - 4
    g = np.arange(n_sig) * 3 // n_sig
    L = np.zeros((n_tests, 3))
    for j in range(n_sig):
        L[j, g[j]] = rng.uniform(0.7, 1.0) * rng.choice([-1.0, 1.0])
        other = (g[j] + 1 + rng.integers(0, 2)) % 3
        L[j, other] = rng.uniform(0.2, 0.5) * rng.choice([-1.0, 1.0])
    L = L * np.array([3.0, 2.0, 1.3])
    lot = np.array(list("ABCD"))[np.arange(n) % 4]
    f1 = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), n) + lot_shift * (lot == "D")
    f2 = rng.laplace(0.0, 1.0 / np.sqrt(2.0), n)
    f3 = rng.choice([-1.0, 1.0], n) * 0.97 + 0.243 * rng.normal(size=n)
    F = np.c_[f1, f2, f3]
    outlier = np.array(["none"] * n, dtype=object)
    n_spe = n_outliers // 2
    central = np.where((lot != "D") & (np.abs(F).max(1) < 1.0))[0]
    idx_spe = rng.choice(central, size=n_spe, replace=False)
    rest = np.setdiff1d(np.where(lot != "D")[0], idx_spe)
    idx_t2 = rng.choice(rest, size=n_outliers - n_spe, replace=False)
    F[idx_t2, 1] = rng.choice([-4.5, 4.5], idx_t2.size)
    outlier[idx_t2] = "t2"
    Z = F @ L.T + noise_sd * rng.normal(size=(n, n_tests))
    sd_z = np.sqrt((L ** 2).sum(1) + noise_sd ** 2)
    for i in idx_spe:
        grp = rng.integers(0, 3)
        tri = rng.choice(np.where(g == grp)[0], 3, replace=False)
        sgn = np.sign(L[tri, grp]) * np.array([1.0, -1.0, 1.0])
        Z[i, tri] += 2.5 * sd_z[tri] * sgn
        outlier[i] = "spe"
    X = np.asarray(means) + np.asarray(scales) * Z
    df = pd.DataFrame(X, columns=names)
    df.insert(0, "lot", lot)
    df.insert(0, "die", np.arange(n))
    df["f1"], df["f2"], df["f3"] = F[:, 0], F[:, 1], F[:, 2]
    df["outlier"] = outlier
    df.attrs["tests"] = names
    df.attrs["loadings"] = L
    df.attrs["means"] = np.asarray(means)
    df.attrs["scales"] = np.asarray(scales)
    df.attrs["factors"] = WS_PCA_FACTORS
    return df
def mixing_matrix(angle_deg: float = 30.0, n_sources: int = 3) -> np.ndarray:
    """Crosstalk mixing matrix A for blind source separation (m23). angle 0 = no crosstalk (A = I).
    2 sources: [[cos a, sin a], [sin a / 2, cos a]]; 3 sources adds a third row/column with sin(a)/2 coupling.
    Well conditioned (cond < 16) for 0 <= angle_deg <= 50.
    """
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    if n_sources == 2:
        return np.array([[c, s], [0.5 * s, c]])
    return np.array([[c, s, 0.5 * s], [0.5 * s, c, 0.5 * s], [0.5 * s, 0.6 * s, c]])
def mixed_sources(n: int = 2000, angle_deg: float = 30.0, n_sources: int = 3, third: str = "uniform",
                  seed: int = 0):
    """Measured signals that are mixtures of independent sources: x = A s (m23 ICA).
    Time base: 1 s sampled n times. Sources (each scaled to zero mean, unit variance):
    s1 = device output, a 5 Hz sine; s2 = supply ripple / clock crosstalk, a 13 Hz square wave;
    s3 (if n_sources = 3) = a noise source: "uniform" (sub-Gaussian), "laplace" (super-Gaussian) or
    "gaussian" (unidentifiable by ICA). A = mixing_matrix(angle_deg, n_sources). Sensor noise sd 0.02.
    Returns (t, S, X, A) with S, X of shape (n, n_sources).
    Example: t, S, X, A = mixed_sources(2000, angle_deg=30, seed=0)
    """
    if n_sources not in (2, 3) or n < 50:
        raise ValueError("need n_sources in (2, 3) and n >= 50")
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    cols = [np.sin(2 * np.pi * 5.0 * t + 0.3), np.sign(np.sin(2 * np.pi * 13.0 * t + 0.1))]
    if n_sources == 3:
        if third == "uniform":
            cols.append(rng.uniform(-1.0, 1.0, n))
        elif third == "laplace":
            cols.append(rng.laplace(0.0, 1.0, n))
        elif third == "gaussian":
            cols.append(rng.normal(size=n))
        else:
            raise ValueError("third must be 'uniform', 'laplace' or 'gaussian'")
    S = np.column_stack(cols)
    S = (S - S.mean(0)) / S.std(0)
    A = mixing_matrix(angle_deg, n_sources)
    X = S @ A.T + 0.02 * rng.normal(size=(n, n_sources))
    return t, S, X, A


DIE_PARAM_NAMES = ["vref_mv", "iq_ua", "ileak_na", "vos_uv", "idd_ma", "gain_err_ppm", "fosc_khz", "ron_mohm",
                   "vth_mv", "bw_mhz", "psrr_db", "thd_dbc"]


def die_param_population(n: int = 600, n_params: int = 12, sep: float = 1.0, seed: int = 0):
    """High-dimensional WS parametric die population with hidden sub-populations (m24 t-SNE / UMAP).

    n_params (4..12) correlated tests per die (names from DIE_PARAM_NAMES, real-looking units). Three shared
    latent factors (process corner) make the tests correlated. Hidden groups (column `group`, the truth that a
    visualisation should reveal): 0 main population (about 60 %), 1 a tester-site / probe-card offset (about 22 %,
    shift on tests 0-3), 2 a process skew along the second latent factor (about 12 %, shift on tests 4-7 with a
    different sign pattern), 3 a small tight excursion (about 6 %, shift on the last tests, half the spread).
    sep scales every group shift (sep = 0: one population). No single pair of tests shows all four groups.
    Columns: lot (A-C), the n_params tests, group. df.attrs["tests"] lists the test columns.
    Example: df = die_param_population(600, seed=1)
    """
    import pandas as pd

    if n < 20 or not 4 <= n_params <= 12 or sep < 0:
        raise ValueError("need n >= 20, 4 <= n_params <= 12 and sep >= 0")
    rng = np.random.default_rng(seed)
    p = n_params
    group = rng.choice(4, size=n, p=[0.60, 0.22, 0.12, 0.06])
    load = np.random.default_rng(1234).normal(0.0, 0.55, size=(p, 3))
    Z = rng.normal(size=(n, 3)) @ load.T + rng.normal(0.0, 0.6, size=(n, p))
    shift = np.zeros((4, p))
    shift[1, 0:min(4, p)] = 1.8
    shift[2, 4 % p:min(8, p)] += np.array([1.6, -1.6, 1.6, -1.6])[:len(range(4 % p, min(8, p)))]
    shift[2, 0] += 0.4
    shift[3, max(p - 4, 0):] = -2.6
    Z = np.where(group[:, None] == 3, 0.5 * Z, Z) + sep * shift[group]
    mean = np.array([1250.0, 42.0, 1.0, 0.0, 5.0, 0.0, 1000.0, 180.0, 450.0, 12.0, 70.0, -80.0])[:p]
    scale = np.array([1.5, 1.2, 0.15, 30.0, 0.3, 40.0, 8.0, 6.0, 8.0, 0.4, 2.0, 1.5])[:p]
    X = mean + scale * Z
    names = DIE_PARAM_NAMES[:p]
    cols = {"lot": rng.choice(np.array(list("ABC")), size=n)}
    cols.update({nm: X[:, j] for j, nm in enumerate(names)})
    cols["group"] = group
    df = pd.DataFrame(cols)
    df.attrs["tests"] = names
    return df


def ws_anomaly_wafer(radius: int = 18, n_tail: int = 8, n_corr: int = 8, n_local: int = 8, fail_rate: float = 0.02,
                     seed: int = 0):
    """One wafer of WS parametrics with injected outliers of three kinds (m25 anomaly detection).

    Dies on an integer grid with x**2 + y**2 <= radius**2. Tests (all inside their spec limits):
    vref_mv (radial wafer signature of about +4 mV at the edge plus N(0, 0.8)), iq_ua (follows vref, r about 0.9),
    log10_ileak (about -1 decade, sd 0.12) and vos_uv ~ N(0, 30). Injected outliers (outlier_type):
    "tail"  - one test pushed 6-8 robust sigma out (what univariate PAT catches);
    "corr"  - vref +2.2 sd and iq -2.2 sd: each test looks normal, the vref-iq correlation is broken
              (what Mahalanobis catches and PAT misses);
    "local" - a centre die moved up by the edge signature (+4 mV vref, iq consistent): globally ordinary,
              but far from its wafer neighbours (what NNR / spatial methods catch).
    ws_fail: hard WS bin fails, fail_rate at random plus a scratch-like cluster (for good-die-in-bad-neighbourhood).
    Injected outliers are WS passes. Columns: x, y, vref_mv, iq_ua, log10_ileak, vos_uv, ws_fail, is_outlier,
    outlier_type. Example: df = ws_anomaly_wafer(seed=2)
    """
    import pandas as pd

    if radius < 6 or min(n_tail, n_corr, n_local) < 0 or not 0.0 <= fail_rate < 0.5:
        raise ValueError("need radius >= 6, non-negative outlier counts and 0 <= fail_rate < 0.5")
    rng = np.random.default_rng(seed)
    g = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(g, g)
    keep = xx ** 2 + yy ** 2 <= radius ** 2
    x, y = xx[keep].astype(float), yy[keep].astype(float)
    n = x.size
    r2 = (x ** 2 + y ** 2) / radius ** 2
    zr = rng.normal(0.0, 1.0, n)
    vref = 1250.0 + 4.0 * r2 + 0.8 * zr
    iq = 42.0 + 0.9 * 1.2 * (vref - 1250.0 - 4.0 * r2) / 0.8 + 0.6 * (4.0 * r2) + rng.normal(0.0, 1.2 * np.sqrt(1 - 0.81), n)
    leak = -1.0 + 0.12 * rng.normal(0.0, 1.0, n)
    vos = rng.normal(0.0, 30.0, n)
    # scratch: dies close to the line y = 0.6 x + 4 between x = -10 and 6 fail WS
    scratch = (np.abs(y - (0.6 * x + 4.0)) < 0.8) & (x > -10) & (x < 6)
    ws_fail = (scratch | (rng.uniform(size=n) < fail_rate)).astype(int)
    otype = np.array(["none"] * n, dtype=object)
    free = np.flatnonzero((ws_fail == 0) & (r2 < 0.85))
    centre = free[r2[free] < 0.2]
    pick_local = rng.choice(centre, size=min(n_local, centre.size), replace=False)
    rest = np.setdiff1d(free, pick_local)
    pick = rng.choice(rest, size=n_tail + n_corr, replace=False)
    pick_tail, pick_corr = pick[:n_tail], pick[n_tail:]
    for i in pick_tail:
        k = rng.integers(0, 4)
        s = rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 8.0)
        if k == 0:
            vref[i] += s * 0.8
            iq[i] += s * 0.8 * 0.9 * 1.2 / 0.8
        elif k == 1:
            iq[i] += s * 1.2
        elif k == 2:
            leak[i] += abs(s) * 0.12
        else:
            vos[i] += s * 30.0
    sd_v, sd_i = float(np.std(vref)), float(np.std(iq))
    vref[pick_corr] = np.mean(vref) + 2.2 * sd_v * np.sign(rng.normal(size=pick_corr.size))
    iq[pick_corr] = np.mean(iq) - 2.2 * sd_i * np.sign(vref[pick_corr] - np.mean(vref))
    vref[pick_local] += 4.0
    iq[pick_local] += 0.6 * 4.0                # same direction as the wafer signature: globally ordinary
    otype[pick_tail], otype[pick_corr], otype[pick_local] = "tail", "corr", "local"
    df = pd.DataFrame({"x": x.astype(int), "y": y.astype(int), "vref_mv": vref, "iq_ua": iq, "log10_ileak": leak,
                       "vos_uv": vos, "ws_fail": ws_fail, "is_outlier": (otype != "none").astype(int),
                       "outlier_type": otype.astype(str)})
    df.attrs["tests"] = ["vref_mv", "iq_ua", "log10_ileak", "vos_uv"]
    return df
_FP_PARAMS = [("vref_mv", 1250.0, 1.0), ("iq_ua", 42.0, 1.2), ("ileak_na", 1.0, 0.2),
              ("vos_uv", 0.0, 40.0), ("fosc_khz", 1000.0, 6.0), ("rdson_mohm", 120.0, 3.0)]
_FP_SHIFT = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                      [1.6, 1.4, 0.0, 0.0, 0.0, -1.0],
                      [-0.6, 0.0, 2.0, -1.6, 0.6, 0.0],
                      [0.8, -1.4, -1.0, 1.4, -1.2, 1.4]])
def lot_fingerprints(n_lots: int = 36, n_families: int = 3, sep: float = 1.0, noise_sd: float = 0.45, seed: int = 0):
    """Lot-level parametric fingerprint: the median of 6 WS tests per lot (m20 hierarchical clustering).
    Each lot belongs to a hidden process family (e.g. fab line / tool set, 'F1'..'F4'); a family moves
    the lot medians by sep * _FP_SHIFT[family] in standardised units, and each lot adds its own
    N(0, noise_sd) offset per test. Tests are on very different scales (mV near 1250, uV near 0,
    kHz near 1000), so the raw Euclidean distance is dominated by the large-spread columns.
    Columns: lot (L01..), family (hidden truth), vref_mv, iq_ua, ileak_na, vos_uv, fosc_khz, rdson_mohm.
    Example: df = lot_fingerprints(36, n_families=3, seed=0)
    """
    import pandas as pd
    if n_lots < 4 or not 1 <= n_families <= 4:
        raise ValueError("need n_lots >= 4 and 1 <= n_families <= 4")
    rng = np.random.default_rng(seed)
    fam = np.sort(rng.permutation(np.arange(n_lots) % n_families))
    z = sep * _FP_SHIFT[fam] + rng.normal(0.0, noise_sd, (n_lots, len(_FP_PARAMS)))
    cols = {"lot": [f"L{i + 1:02d}" for i in range(n_lots)], "family": np.array([f"F{f + 1}" for f in fam])}
    for j, (name, centre, scale) in enumerate(_FP_PARAMS):
        cols[name] = centre + scale * z[:, j]
    df = pd.DataFrame(cols)
    df.attrs["tests"] = [p[0] for p in _FP_PARAMS]
    return df
def wafer_defect_map(radius: int = 20, n_random: int = 40, n_blobs: int = 2, blob_size: int = 25,
                     scratch: bool = True, seed: int = 0):
    """Pass/fail map of one round wafer with random and systematic (spatially clustered) defects (m21 DBSCAN).
    Dies sit on an integer grid (x, y) with x**2 + y**2 <= radius**2. Defect sources:
      random  : n_random dies chosen uniformly (point defects, particles): isolated in space;
      cluster : n_blobs blobs, each about blob_size dies drawn around a centre with sd 1.6 dies
                (a contamination spot or a probe-card / litho hot spot);
      scratch : one straight scratch about 1.2*radius dies long, 1-2 dies wide (handling damage).
    A die hit by several sources keeps the first systematic one. Columns: x, y, defect (bool),
    source ('none', 'random', 'cluster', 'scratch'), blob (blob id, -1 if not a blob die).
    Example: df = wafer_defect_map(seed=2); pts = df.loc[df.defect, ["x", "y"]].to_numpy()
    """
    import pandas as pd
    if radius < 5:
        raise ValueError("radius must be >= 5")
    rng = np.random.default_rng(seed)
    g = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(g, g)
    keep = xx ** 2 + yy ** 2 <= radius ** 2
    x, y = xx[keep].astype(float), yy[keep].astype(float)
    n = x.size
    source = np.array(["none"] * n, dtype=object)
    blob = np.full(n, -1)
    for b in range(n_blobs):
        ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 0.75) * radius
        cx, cy = rad * np.cos(ang), rad * np.sin(ang)
        w = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 1.6 ** 2))
        idx = rng.choice(n, size=min(blob_size, int((w > 1e-3).sum())), replace=False, p=w / w.sum())
        new = idx[source[idx] == "none"]
        source[new], blob[new] = "cluster", b
    if scratch:
        ang = rng.uniform(0, np.pi)
        x0, y0 = rng.uniform(-0.3, 0.3, 2) * radius
        ux, uy = np.cos(ang), np.sin(ang)
        t = (x - x0) * ux + (y - y0) * uy
        dperp = np.abs(-(x - x0) * uy + (y - y0) * ux)
        on = (dperp <= 0.75) & (np.abs(t) <= 0.6 * radius) & (rng.random(n) < 0.97) & (source == "none")
        source[on] = "scratch"
    free = np.flatnonzero(source == "none")
    idx = rng.choice(free, size=min(n_random, free.size), replace=False)
    source[idx] = "random"
    return pd.DataFrame({"x": x, "y": y, "defect": source != "none", "source": source.astype(str), "blob": blob})
def lot_fail_counts(n_lots: int = 15, mean_rate: float = 0.02, kappa: float = 300.0, n_min: int = 40,
                    n_max: int = 4000, seed: int = 0):
    """Per-lot tested units and FT fails for Bayesian fail-rate estimation and partial pooling (m26).
    Each lot's true fail rate is drawn from Beta(mean_rate*kappa, (1-mean_rate)*kappa): kappa is the
    'prior sample size' of the population (large kappa = lots are alike). Lot sizes are log-uniform
    between n_min and n_max (a few big production lots and several low-volume engineering lots).
    fails ~ Binomial(n, true_rate). Columns: lot, n, fails, true_rate, raw_rate.
    Example: df = lot_fail_counts(seed=1); df.fails.sum() / df.n.sum()
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    a, b = mean_rate * kappa, (1.0 - mean_rate) * kappa
    p = rng.beta(a, b, n_lots)
    n = np.round(np.exp(rng.uniform(np.log(n_min), np.log(n_max), n_lots))).astype(int)
    k = rng.binomial(n, p)
    lots = [f"L{i + 1:02d}" for i in range(n_lots)]
    return pd.DataFrame({"lot": lots, "n": n, "fails": k, "true_rate": p, "raw_rate": k / n})
def drift_truth(temp):
    """Noise-free offset drift (mV) of a reference vs temperature (deg C) used by drift_vs_temp (m27).
    A smooth bow (second-order tempco) plus a gentle wiggle; zero near 25 C.
    """
    t = (np.asarray(temp, dtype=float) - 25.0) / 100.0
    return 1.5 * t - 2.0 * t ** 2 + 0.35 * np.sin(6.0 * t)
def drift_vs_temp(n: int = 20, noise_sd: float = 0.08, t_min: float = -40.0, t_max: float = 125.0, seed: int = 0):
    """A few expensive temperature-chamber measurements of an offset drift (m27 Gaussian processes).
    n temperatures drawn uniformly in [t_min, t_max] (sorted); value = drift_truth(temp) + N(0, noise_sd).
    Columns: temp, value, truth. Example: df = drift_vs_temp(n=12, seed=2)
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    temp = np.sort(rng.uniform(t_min, t_max, n))
    truth = drift_truth(temp)
    return pd.DataFrame({"temp": temp, "value": truth + rng.normal(0.0, noise_sd, n), "truth": truth})
def trim_error_truth(code):
    """Noise-free |output error| (LSB) of a part vs a continuous trim setting in [0, 1] (m27 Bayesian optimisation).
    Two local minima; the global minimum is near code 0.63.
    """
    c = np.asarray(code, dtype=float)
    return (2.0 - 1.4 * np.exp(-((c - 0.63) / 0.08) ** 2) - 0.7 * np.exp(-((c - 0.22) / 0.06) ** 2)
            + 2.0 * (c - 0.5) ** 2)
def trim_measure(code, noise_sd: float = 0.05, seed: int = 0):
    """One noisy, 'expensive' bench measurement of trim_error_truth at each trim code (m27)."""
    rng = np.random.default_rng(seed)
    c = np.atleast_1d(np.asarray(code, dtype=float))
    return trim_error_truth(c) + rng.normal(0.0, noise_sd, c.size)
def arima_series(n: int = 300, phi=(0.7,), theta=(), d: int = 0, sigma: float = 1.0, mu: float = 0.0,
                 burn: int = 200, seed: int = 0) -> np.ndarray:
    """Simulate ARIMA(p, d, q) (m28): w_t = mu + sum phi_i (w_{t-i} - mu) + e_t + sum theta_j e_{t-j}, e_t ~ N(0, sigma^2),
    then integrate w d times (cumulative sum) to get y. A burn-in of ``burn`` steps removes the start-up transient.
    Example: y = arima_series(500, phi=(0.6, 0.2), theta=(0.4,), d=1, seed=1)
    """
    rng = np.random.default_rng(seed)
    phi, theta = np.atleast_1d(np.asarray(phi, float)), np.atleast_1d(np.asarray(theta, float))
    p, q, m = phi.size, theta.size, n + burn
    e = rng.normal(0.0, sigma, m)
    w = np.zeros(m)
    for t in range(m):
        ar = sum(phi[i] * w[t - 1 - i] for i in range(p) if t - 1 - i >= 0)
        ma = sum(theta[j] * e[t - 1 - j] for j in range(q) if t - 1 - j >= 0)
        w[t] = ar + e[t] + ma
    y = w[burn:] + (mu if d == 0 else 0.0)
    for _ in range(int(d)):
        y = mu + np.cumsum(y)
    return y
def tester_drift_spc(n: int = 400, phi: float = 0.8, sigma: float = 0.5, drift_per_100: float = 0.0,
                     shift_period: int = 0, shift_amp: float = 0.0, nominal: float = 2500.0, seed: int = 0):
    """Reference-voltage reading (mV) logged at every touchdown on one tester (m28): an AR(1) wander around
    ``nominal`` (thermal / contact memory), an optional linear calibration drift (mV per 100 touchdowns) and an optional
    periodic shift pattern (e.g. a handler temperature cycle of ``shift_period`` touchdowns). Columns: touchdown, vref_mv.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, sigma, n + 100)
    a = np.zeros(n + 100)
    for t in range(1, n + 100):
        a[t] = phi * a[t - 1] + e[t]
    a = a[100:]
    t = np.arange(n)
    y = nominal + a + drift_per_100 * t / 100.0
    if shift_period > 0:
        y = y + shift_amp * np.sin(2 * np.pi * t / shift_period)
    return pd.DataFrame({"touchdown": t, "vref_mv": y})
def kalman_drift_track(n: int = 300, q: float = 0.01, r: float = 1.0, x0: float = 0.0, step_at: int | None = None,
                       step_size: float = 0.0, seed: int = 0):
    """Local-level (random-walk) state observed with noise (m29): x_t = x_{t-1} + w_t, w ~ N(0, q);
    z_t = x_t + v_t, v ~ N(0, r). Optional step of ``step_size`` at ``step_at`` (e.g. a probe-card change).
    Use it for a slowly drifting tester reference or contact resistance. Columns: t, x_true, z.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, np.sqrt(q), n)
    w[0] = 0.0
    x = x0 + np.cumsum(w)
    if step_at is not None:
        x[int(step_at):] += step_size
    z = x + rng.normal(0.0, np.sqrt(r), n)
    return pd.DataFrame({"t": np.arange(n), "x_true": x, "z": z})
def kalman_pos_vel(n: int = 200, dt: float = 1.0, q: float = 0.001, r: float = 4.0, v0: float = 0.05, seed: int = 0):
    """Constant-velocity state (position, velocity) with white-acceleration noise (m29), only position measured.
    x_t = F x_{t-1} + w_t, F = [[1, dt], [0, 1]], Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]]; z_t = x_t[0] + v_t, v ~ N(0, r).
    Read it as a contact resistance (mOhm) creeping up with a drift rate (mOhm per touchdown). Columns: t, pos, vel, z.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    L = np.linalg.cholesky(Q)
    s = np.zeros((n, 2))
    s[0] = [0.0, v0]
    for t in range(1, n):
        s[t] = F @ s[t - 1] + L @ rng.normal(size=2)
    z = s[:, 0] + rng.normal(0.0, np.sqrt(r), n)
    return pd.DataFrame({"t": np.arange(n), "pos": s[:, 0], "vel": s[:, 1], "z": z})
def hmm_sample(A, B, pi, n: int = 300, seed: int = 0):
    """Sample a discrete-emission hidden Markov model (m30). A: K x K transitions (rows sum to 1), B: K x M emissions,
    pi: K initial probabilities. Returns (states, obs) as int arrays of length n.
    """
    rng = np.random.default_rng(seed)
    A, B, pi = np.asarray(A, float), np.asarray(B, float), np.asarray(pi, float)
    K, M = B.shape
    s = np.zeros(n, dtype=int)
    o = np.zeros(n, dtype=int)
    s[0] = rng.choice(K, p=pi)
    o[0] = rng.choice(M, p=B[s[0]])
    for t in range(1, n):
        s[t] = rng.choice(K, p=A[s[t - 1]])
        o[t] = rng.choice(M, p=B[s[t]])
    return s, o
HANDLER_STATES = ["good", "intermittent", "failing"]
HANDLER_BINS = ["pass", "contact_fail", "param_fail"]
HANDLER_A = np.array([[0.97, 0.025, 0.005], [0.10, 0.85, 0.05], [0.02, 0.08, 0.90]])
HANDLER_B = np.array([[0.95, 0.02, 0.03], [0.55, 0.40, 0.05], [0.30, 0.25, 0.45]])
HANDLER_PI = np.array([0.90, 0.08, 0.02])
def handler_bin_sequence(n: int = 600, stay_good: float = 0.97, contact_fail_intermittent: float = 0.40, seed: int = 0):
    """Bin sequence of one test site in touchdown order with a hidden handler/contactor state (m30).
    States: 0 good, 1 intermittent contact, 2 failing; bins: 0 pass, 1 contact (open/short) fail, 2 parametric fail.
    ``stay_good`` sets P(good -> good); ``contact_fail_intermittent`` sets P(contact fail | intermittent).
    Returns a DataFrame (touchdown, state, state_name, bin, bin_name) with attrs A, B, pi (the true parameters).
    """
    import pandas as pd
    A = HANDLER_A.copy()
    A[0] = [stay_good, (1 - stay_good) * 5 / 6, (1 - stay_good) / 6]
    B = HANDLER_B.copy()
    B[1] = [0.95 - contact_fail_intermittent, contact_fail_intermittent, 0.05]
    s, o = hmm_sample(A, B, HANDLER_PI, n, seed=seed)
    df = pd.DataFrame({"touchdown": np.arange(n), "state": s, "state_name": np.array(HANDLER_STATES)[s],
                       "bin": o, "bin_name": np.array(HANDLER_BINS)[o]})
    df.attrs.update(A=A, B=B, pi=HANDLER_PI.copy())
    return df
def yield_regime_series(n_days: int = 300, stay_normal: float = 0.97, stay_degraded: float = 0.90,
                        mean_normal: float = 92.0, mean_degraded: float = 85.0, sd_normal: float = 1.5,
                        sd_degraded: float = 2.5, seed: int = 0):
    """Daily FT yield (%) of one product with a hidden regime (m30 Gaussian HMM): 0 = normal, 1 = degraded
    (e.g. a bad material lot or a drifting tester). The regime follows a 2-state Markov chain with the given stay
    probabilities; each day's yield is N(mean, sd^2) of its regime. Columns: day, regime, yield_pct.
    """
    import pandas as pd
    A = np.array([[stay_normal, 1 - stay_normal], [1 - stay_degraded, stay_degraded]])
    rng = np.random.default_rng(seed)
    s = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        s[t] = rng.choice(2, p=A[s[t - 1]])
    mu, sd = np.array([mean_normal, mean_degraded]), np.array([sd_normal, sd_degraded])
    y = rng.normal(mu[s], sd[s])
    df = pd.DataFrame({"day": np.arange(n_days), "regime": s, "yield_pct": y})
    df.attrs.update(A=A, means=mu, sds=sd)
    return df
