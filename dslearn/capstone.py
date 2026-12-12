"""The shared Block 7 capstone problem (m46-m52): one seeded WS -> FT screening dataset and its rules.
Every capstone (m47-m51) imports ONLY this file for data, split, CV, scoring and the results registry,
so that all model families are compared on exactly the same problem (m52). Do not edit it from a capstone.
Contents
    make_dataset(seed)          16 lots x 6 wafers x 317 dies (30 432 dies) with x/y, 22 WS tests, one leak-trap
                                column (ft_idd_ma), a continuous FT parameter (ft_vref_mv), FT fail ~1.5 %
    SPLIT / get_train / get_val / get_test
                                the frozen lot split: 10 train lots, 3 validation lots, 3 held-out test lots.
                                get_test() refuses unless allow_test=True and logs the caller (only m52 may use it)
    LotGroupKFold / lot_cv_splits / assert_lot_grouped
                                cross-validation grouped by lot on the train lots (sklearn compatible)
    RobustClipper / make_preprocessor
                                the data-preparation pipeline (median impute, log of currents, clip, scale),
                                always fitted inside a training fold
    score / choose_threshold    one scoring function: AUC, AP, capture, overkill, escapes,
                                cost = 20 x escapes + 1 x overkill, DPPM at the chosen threshold
    neighbour_features          mean of a test over the 8 wafer neighbours (label-free, for spatial models)
    save_result / load_results  results registry in modules/b7_capstones/results/*.json (env DSLEARN_CAPSTONE_RESULTS)
How the FT fail is generated (hidden from the learner in m46 until the EDA has been done), log-odds:
    eta = b0 + 0.55 z_idd + 0.45 z_vbg - 0.35 z_psrr                         (linear part: logistic can use it)
        + 0.75 (z_vthn^2 + z_vthp^2 - 2)                                     (smooth ring boundary: SVM / kernels)
        + 3.0 [z_leak > 1.2 and z_rcont > 0.8]                               (AND interaction: trees)
        + 3.5 s_blob + 0.6 [edge ring]                                       (local wafer defects: neighbours / GNN)
        + u_lot + w_wafer                                                    (lot and wafer effects)
with b0 solved so the mean FT fail rate is 1.5 %. Lot L06 is an excursion lot (leakage +0.35 decade,
vth_n +1 sd). A blob defect raises the leakage of the dies inside it only a little (+0.15 decade on a
0.3 decade noise), so a single die hardly shows it but the mean of its neighbours does.
"""
from __future__ import annotations
import datetime as _dt
import functools
import inspect
import json
import os
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
__all__ = ["SEED", "TARGET", "REG_TARGET", "FEATURES", "WS_TESTS", "NUISANCE", "LEAK_COLUMNS", "ID_COLUMNS",
           "LOG_FEATURES", "TWINS", "EXCURSION_LOT", "SPLIT", "COST_ESCAPE", "COST_OVERKILL", "DPPM_TARGET",
           "DATA_DICTIONARY", "make_dataset", "get_train", "get_val", "get_test", "LotGroupKFold",
           "lot_cv_splits", "assert_lot_grouped", "assert_no_test_lots", "RobustClipper", "make_preprocessor",
           "score", "choose_threshold", "neighbour_features", "results_dir", "save_result", "load_results",
           "data_dictionary_frame"]
REPO_ROOT = Path(__file__).resolve().parent.parent
SEED = 46
TARGET = "ft_fail"
REG_TARGET = "ft_vref_mv"
COST_ESCAPE = 20
COST_OVERKILL = 1
DPPM_TARGET = 4000
EXCURSION_LOT = "L06"
N_LOTS, WAFERS_PER_LOT, GRID_R = 16, 6, 10
LOTS = [f"L{i + 1:02d}" for i in range(N_LOTS)]
SPLIT = {"train": LOTS[:10], "val": LOTS[10:13], "test": LOTS[13:]}
ID_COLUMNS = ["lot", "lot_seq", "wafer", "die_id", "x", "y"]
WS_TESTS = ["vref_ws_mv", "vref_trim_mv", "ileak_vdd_na", "ileak_io_na", "idd_q_ma", "idd_dyn_ma", "vos_uv",
            "ibias_na", "vth_n_mv", "vth_p_mv", "fosc_mhz", "ring_osc_mhz", "rcont_ohm", "rpoly_ohm", "gain_db",
            "psrr_db", "inl_lsb", "dnl_lsb", "vbg_mv"]
NUISANCE = ["chuck_temp_c", "probe_card", "test_time_ms"]
FEATURES = WS_TESTS + NUISANCE
LEAK_COLUMNS = ["ft_idd_ma"]
LOG_FEATURES = ["ileak_vdd_na", "ileak_io_na"]
TWINS = [("vref_ws_mv", "vref_trim_mv"), ("ileak_vdd_na", "ileak_io_na"), ("fosc_mhz", "ring_osc_mhz")]
# column -> (unit, physical meaning, role)
DATA_DICTIONARY: dict[str, tuple[str, str, str]] = {
    "lot": ("-", "wafer lot name L01..L16, in start-date order", "id / CV group"),
    "lot_seq": ("-", "lot position in time 0..15", "id"),
    "wafer": ("-", "wafer name, e.g. L03W2", "id"),
    "die_id": ("-", "unique die key wafer_x_y", "id"),
    "x": ("die", "die column on the wafer, -10..10", "position"),
    "y": ("die", "die row on the wafer, -10..10", "position"),
    "vref_ws_mv": ("mV", "reference voltage at wafer sort (untrimmed, nominal 1250)", "WS test"),
    "vref_trim_mv": ("mV", "same reference measured after the trim-code read-back: twin of vref_ws_mv", "WS test (twin)"),
    "ileak_vdd_na": ("nA", "supply-pin leakage current, log-normal (gate-oxide / junction defects)", "WS test"),
    "ileak_io_na": ("nA", "I/O-pin leakage current: twin of ileak_vdd_na, sees local blob defects slightly", "WS test (twin)"),
    "idd_q_ma": ("mA", "quiescent supply current", "WS test"),
    "idd_dyn_ma": ("mA", "dynamic supply current while the oscillator runs (tracks speed)", "WS test"),
    "vos_uv": ("uV", "amplifier input offset voltage", "WS test (no FT signal)"),
    "ibias_na": ("nA", "amplifier input bias current", "WS test (no FT signal)"),
    "vth_n_mv": ("mV", "NMOS threshold voltage from a process-control monitor", "WS test"),
    "vth_p_mv": ("mV", "PMOS threshold voltage magnitude", "WS test"),
    "fosc_mhz": ("MHz", "internal oscillator frequency (fast silicon = high)", "WS test"),
    "ring_osc_mhz": ("MHz", "ring-oscillator speed monitor: twin of fosc_mhz", "WS test (twin)"),
    "rcont_ohm": ("ohm", "contact-chain resistance; rare contact glitches give huge outliers", "WS test"),
    "rpoly_ohm": ("ohm", "poly sheet-resistor value", "WS test (no FT signal)"),
    "gain_db": ("dB", "open-loop amplifier gain; missing more often at the wafer edge", "WS test (no FT signal)"),
    "psrr_db": ("dB", "power-supply rejection ratio; about 1.5 % missing at random", "WS test"),
    "inl_lsb": ("LSB", "ADC integral non-linearity; about 0.8 % missing", "WS test (no FT signal)"),
    "dnl_lsb": ("LSB", "ADC differential non-linearity", "WS test (no FT signal)"),
    "vbg_mv": ("mV", "bandgap voltage (nominal 1200)", "WS test"),
    "chuck_temp_c": ("C", "prober chuck temperature: constant per lot, a lot fingerprint", "nuisance"),
    "probe_card": ("-", "probe card number 1..4 used for the wafer", "nuisance"),
    "test_time_ms": ("ms", "WS test time of the die", "nuisance"),
    "ft_idd_ma": ("mA", "supply current measured AT FINAL TEST: partly the outcome itself", "LEAK TRAP: never a feature"),
    "ft_vref_mv": ("mV", "reference voltage measured at final test (continuous FT parameter)", "regression target"),
    "ft_fail": ("0/1", "1 = the die failed final test", "classification target"),
}
def data_dictionary_frame() -> pd.DataFrame:
    """DATA_DICTIONARY as a DataFrame (index = column name; unit, meaning, role)."""
    return pd.DataFrame.from_dict(DATA_DICTIONARY, orient="index", columns=["unit", "meaning", "role"])
def _solve_b0(eta: np.ndarray, rate: float) -> float:
    """Intercept b0 such that mean(sigmoid(b0 + eta)) = rate (bisection)."""
    lo, hi = -40.0, 40.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 / (1.0 + np.exp(-(mid + eta)))) < rate:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
@functools.lru_cache(maxsize=4)
def _generate(seed: int, fail_rate: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(-GRID_R, GRID_R + 1), np.arange(-GRID_R, GRID_R + 1))
    inside = gx ** 2 + gy ** 2 <= GRID_R ** 2
    xs, ys = gx[inside], gy[inside]
    nd = len(xs)
    n_w = N_LOTS * WAFERS_PER_LOT
    n = n_w * nd
    w_idx = np.repeat(np.arange(n_w), nd)
    l_idx = w_idx // WAFERS_PER_LOT
    x, y = np.tile(xs, n_w), np.tile(ys, n_w)
    rad = np.sqrt(x ** 2 + y ** 2) / GRID_R
    exc = (l_idx == LOTS.index(EXCURSION_LOT)).astype(float)
    # lot-level offsets and fingerprints
    lot_vref, lot_idd, lot_vbg = rng.normal(0, 2.0, N_LOTS), rng.normal(0, 0.3, N_LOTS), rng.normal(0, 0.3, N_LOTS)
    lot_temp, u_lot = 25 + rng.normal(0, 1.5, N_LOTS), rng.normal(0, 0.3, N_LOTS)
    w_eff, card = rng.normal(0, 0.2, n_w), rng.integers(1, 5, n_w)
    # local blob defects: about half of the wafers carry one blob of radius 2.5-4 dies
    s_blob = np.zeros(n)
    for w in np.where(rng.random(n_w) < 0.5)[0]:
        ang, rr = rng.uniform(0, 2 * np.pi), GRID_R * np.sqrt(rng.uniform(0, 0.55))
        cx, cy, br = rr * np.cos(ang), rr * np.sin(ang), rng.uniform(2.5, 4.0)
        sl = slice(w * nd, (w + 1) * nd)
        d = np.sqrt((x[sl] - cx) ** 2 + (y[sl] - cy) ** 2)
        s_blob[sl] = np.clip(1.0 - d / br, 0, None) ** 0.7
    edge = (rad > 0.92).astype(float)
    z = lambda: rng.standard_normal(n)  # noqa: E731
    z_vref, z_leak0, z_idd, z_n, z_p, z_f, z_rc, z_bg, z_psrr = (z() for _ in range(9))
    z_leak = z_leak0 + exc * 0.35 / 0.3
    z_n = z_n + exc * 1.0
    log_leak = 0.3 * z_leak + 0.12 * s_blob
    vref = 1250 + lot_vref[l_idx] + 5 * z_vref
    cols = {
        "lot": np.array(LOTS)[l_idx], "lot_seq": l_idx,
        "wafer": np.char.add(np.array(LOTS)[l_idx], np.char.add("W", ((w_idx % WAFERS_PER_LOT) + 1).astype(str))),
        "x": x, "y": y,
        "vref_ws_mv": vref,
        "vref_trim_mv": 1252 + lot_vref[l_idx] + 5 * (0.985 * z_vref + 0.17 * z()),
        "ileak_vdd_na": 10 ** (log_leak + 0.02 * z()),
        "ileak_io_na": 10 ** (0.95 * log_leak + 0.10 * z() + 0.30 * s_blob + 0.3),
        "idd_q_ma": 3.2 + lot_idd[l_idx] * 0.15 + 0.15 * z_idd,
        "idd_dyn_ma": 12 + 0.8 * z_f + 0.3 * z(),
        "vos_uv": rng.normal(0, 40, n), "ibias_na": 2.0 + 0.3 * z(),
        "vth_n_mv": 420 + 12 * z_n, "vth_p_mv": 450 + 12 * z_p,
        "fosc_mhz": 100 - 1.5 * (z_n + z_p) / np.sqrt(2) + 2.5 * z_f,
        "ring_osc_mhz": 50 + 0.6 * (-1.5 * (z_n + z_p) / np.sqrt(2) + 2.5 * z_f) + 0.25 * z(),
        "rcont_ohm": 2.0 + 0.1 * z_rc + 0.08 * edge,
        "rpoly_ohm": 1000 + 15 * z(),
        "gain_db": 92 + 1.5 * z(), "psrr_db": 75 + 2.0 * z_psrr,
        "inl_lsb": 0.5 * z(), "dnl_lsb": 0.15 * z(),
        "vbg_mv": 1200 + lot_vbg[l_idx] * 3 + 3 * z_bg,
        "chuck_temp_c": lot_temp[l_idx] + 0.05 * z(), "probe_card": card[w_idx],
        "test_time_ms": 180 + 4 * z(),
    }
    eta = (0.9 * z_idd + 0.7 * z_bg - 0.6 * z_psrr
           + 0.75 * (z_n ** 2 + z_p ** 2 - 2)
           + 3.0 * ((z_leak > 1.2) & (z_rc > 0.8))
           + 3.5 * s_blob + 0.6 * edge + u_lot[l_idx] + w_eff[w_idx])
    b0 = _solve_b0(eta, fail_rate)
    p_true = 1 / (1 + np.exp(-(b0 + eta)))
    fail = (rng.random(n) < p_true).astype(int)
    cols["ft_idd_ma"] = cols["idd_q_ma"] + 0.02 + 0.5 * fail + 0.04 * z()
    cols["ft_vref_mv"] = (1250 + 0.92 * (vref - 1250) + 0.6 * (cols["vbg_mv"] - 1200) - 0.4 * (lot_temp[l_idx] - 25)
                          + 2.0 * s_blob + 1.2 * z())
    cols[TARGET] = fail
    df = pd.DataFrame(cols)
    # outliers and missing values (what real datalogs look like)
    glitch = rng.random(n) < 0.003
    df.loc[glitch, "rcont_ohm"] *= rng.uniform(5, 40, glitch.sum())
    df.loc[rng.random(n) < 0.015, "psrr_db"] = np.nan
    df.loc[rng.random(n) < 0.008, "inl_lsb"] = np.nan
    df.loc[rng.random(n) < np.where(rad > 0.9, 0.06, 0.004), "gain_db"] = np.nan
    df.insert(3, "die_id", df["wafer"] + "_" + df["x"].astype(str) + "_" + df["y"].astype(str))
    df.attrs.update({"b0": float(b0), "seed": seed, "p_true": p_true, "s_blob": s_blob})
    return df
def make_dataset(seed: int = SEED, fail_rate: float = 0.015) -> pd.DataFrame:
    """The full capstone table (all 16 lots, including the held-out test lots): 30 432 dies, one row per die.
    Use get_train() / get_val() in a capstone; this function exists for m46's EDA of the shape of the data and
    for unit tests. Columns: ID_COLUMNS, FEATURES (WS_TESTS + NUISANCE), LEAK_COLUMNS, REG_TARGET, TARGET.
    Deterministic for a given seed; cached (generation takes about 0.5 s) and returned as a copy.
    df.attrs: "b0" (intercept), "seed", "p_true" (true fail probability), "s_blob" (blob severity 0..1).
    """
    df = _generate(int(seed), float(fail_rate))
    out = df.copy()
    out.attrs = dict(df.attrs)
    return out
def _subset(lots: list[str], seed: int) -> pd.DataFrame:
    df = make_dataset(seed)
    keep = df["lot"].isin(lots).to_numpy()
    out = df[keep].reset_index(drop=True)
    out.attrs = {"seed": seed, "lots": list(lots)}
    return out
def get_train(seed: int = SEED) -> pd.DataFrame:
    """The 10 train lots L01-L10 (19 020 dies, includes the excursion lot L06). Tune and fit here only."""
    return _subset(SPLIT["train"], seed)
def get_val(seed: int = SEED) -> pd.DataFrame:
    """The 3 validation lots L11-L13 (5 706 dies). Choose the threshold and compare models here.
    val_predictions passed to save_result must follow the row order of this frame."""
    return _subset(SPLIT["val"], seed)
def _access_log() -> Path:
    return results_dir() / "test_access.log"
def get_test(allow_test: bool = False, caller: str | None = None, seed: int = SEED) -> pd.DataFrame:
    """The 3 held-out test lots L14-L16. Only m52 may call this, once the models are frozen.
    Raises PermissionError unless allow_test=True. Every granted access is appended to
    results/test_access.log with the time, the caller name and the calling file, so a grader can see who used it.
    """
    frame = inspect.stack()[1]
    where = f"{Path(frame.filename).name}:{frame.lineno}"
    if not allow_test:
        raise PermissionError("The test lots are held out until m52. Use get_train() and get_val(); "
                              "get_test(allow_test=True, caller='m52_...') is for the final comparison only.")
    who = caller or "unknown"
    _access_log().parent.mkdir(parents=True, exist_ok=True)
    with open(_access_log(), "a", encoding="utf-8") as fh:
        fh.write(f"{_dt.datetime.now().isoformat(timespec='seconds')}\t{who}\t{where}\n")
    return _subset(SPLIT["test"], seed)
def assert_no_test_lots(df: pd.DataFrame) -> None:
    """Raise AssertionError if any held-out test lot is present in df (grader helper)."""
    bad = sorted(set(df["lot"]) & set(SPLIT["test"]))
    assert not bad, f"test lots {bad} must not be used before m52"
# ---------------------------------------------------------------- cross-validation by lot
class LotGroupKFold:
    """K-fold cross-validation with whole lots as groups (sklearn splitter API).
    Lots are sorted by name and dealt round-robin to the folds (lot i -> fold i % n_splits), so each fold of
    the 10 train lots holds 2 lots, deterministically, and no lot is ever split. Use it as
    ``cross_val_score(model, X, y, groups=df["lot"], cv=LotGroupKFold(5))`` or ``GridSearchCV(..., cv=...)``
    with ``.fit(X, y, groups=lots)``. groups is required.
    """
    def __init__(self, n_splits: int = 5):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits
    def split(self, X=None, y=None, groups=None):
        if groups is None:
            raise ValueError("LotGroupKFold needs groups= (the lot of every row)")
        g = np.asarray(groups)
        uniq = np.array(sorted(set(g.tolist())))
        if len(uniq) < self.n_splits:
            raise ValueError(f"{len(uniq)} lots < n_splits={self.n_splits}")
        fold_of = {lot: i % self.n_splits for i, lot in enumerate(uniq)}
        f = np.array([fold_of[v] for v in g])
        for k in range(self.n_splits):
            yield np.where(f != k)[0], np.where(f == k)[0]
def lot_cv_splits(df: pd.DataFrame, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """List of (train_idx, test_idx) positional indices of LotGroupKFold on df (refuses test lots)."""
    assert_no_test_lots(df)
    return list(LotGroupKFold(n_splits).split(groups=df["lot"].to_numpy()))
def assert_lot_grouped(splits, groups) -> None:
    """Raise AssertionError if any lot appears in both the train and the test part of a split (grader helper)."""
    g = np.asarray(groups)
    for k, (tr, te) in enumerate(splits):
        both = set(g[tr]) & set(g[te])
        assert not both, f"fold {k}: lots {sorted(both)} are in both train and test"
# ---------------------------------------------------------------- data preparation
def _sk_base():
    from sklearn.base import BaseEstimator, TransformerMixin
    return BaseEstimator, TransformerMixin
_BE, _TM = _sk_base()
class RobustClipper(_BE, _TM):
    """Clip every column to median +- k * 1.4826 * MAD learned on the training rows (outlier treatment).
    1.4826 * MAD is a robust sd (it ignores the glitches themselves); k=5 keeps genuine Gaussian tails
    (5 sd) while contact glitches (x5-x40 of the median) are pulled back to the edge of the normal range."""
    def __init__(self, k: float = 5.0):
        self.k = k
    def fit(self, X, y=None):
        A = np.asarray(X, float)
        med = np.nanmedian(A, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(A - med), axis=0)
        mad = np.where(mad > 0, mad, np.nanstd(A, axis=0) + 1e-12)
        self.lo_, self.hi_ = med - self.k * mad, med + self.k * mad
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)
def _log10_cols(X, idx):
    A = np.array(X, float, copy=True)
    A[:, idx] = np.log10(np.clip(A[:, idx], 1e-6, None))
    return A
def make_preprocessor(features: list[str] | None = None, log_features: list[str] | None = None,
                      clip_k: float = 5.0, scale: bool = True):
    """sklearn Pipeline: log10 of the leakage currents -> median imputation (+ missing indicators)
    -> RobustClipper(clip_k) -> StandardScaler. Put it in front of the model and fit it INSIDE each CV fold.
    features: column order of X (default FEATURES); log_features default LOG_FEATURES present in features.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    feats = list(features or FEATURES)
    logs = [feats.index(c) for c in (log_features if log_features is not None else LOG_FEATURES) if c in feats]
    steps = [("log", FunctionTransformer(_log10_cols, kw_args={"idx": logs})),
             ("impute", SimpleImputer(strategy="median", add_indicator=True)),
             ("clip", RobustClipper(clip_k))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)
def neighbour_features(df: pd.DataFrame, cols: list[str], log_cols: list[str] | None = None,
                       suffix: str = "_nb") -> pd.DataFrame:
    """Mean of each column over the up-to-8 neighbouring dies of the same wafer (the die itself excluded).
    Uses only WS readings (no labels), so it is not leakage; log_cols (default LOG_FEATURES) are averaged
    in log10. Returns a frame with columns c + suffix, aligned with df.index. Missing neighbours are skipped.
    """
    log_cols = LOG_FEATURES if log_cols is None else log_cols
    out = pd.DataFrame(index=df.index)
    key = df["wafer"].astype(str).to_numpy()
    xs, ys = df["x"].to_numpy(), df["y"].to_numpy()
    pos = {(k, a, b): i for i, (k, a, b) in enumerate(zip(key, xs, ys))}
    nb_idx = np.full((len(df), 8), -1)
    shifts = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    for j, (dx, dy) in enumerate(shifts):
        nb_idx[:, j] = [pos.get((k, a + dx, b + dy), -1) for k, a, b in zip(key, xs, ys)]
    mask = nb_idx >= 0
    for c in cols:
        v = df[c].to_numpy(float)
        if c in log_cols:
            v = np.log10(np.clip(v, 1e-6, None))
        V = np.where(mask, v[np.clip(nb_idx, 0, None)], np.nan)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[c + suffix] = np.nanmean(V, axis=1)
    return out
# ---------------------------------------------------------------- scoring
def score(y_true, p, threshold: float) -> dict:
    """The one scoring function of the capstones. A die is rejected when p >= threshold.
    Returns auc, ap (average precision), capture (share of FT fails rejected), overkill (good dies rejected),
    escapes (FT fails shipped), cost = COST_ESCAPE * escapes + COST_OVERKILL * overkill, dppm (escapes per
    million shipped dies), reject_rate, threshold, n, n_fail. All plain Python numbers (JSON-ready).
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y_true).astype(int)
    s = np.asarray(p, float)
    if y.shape != s.shape:
        raise ValueError(f"y_true {y.shape} and p {s.shape} differ")
    if np.isnan(s).any():
        raise ValueError("predictions contain NaN")
    rej = s >= threshold
    nf = int(y.sum())
    esc = int(np.sum(~rej & (y == 1)))
    ovk = int(np.sum(rej & (y == 0)))
    shipped = int(np.sum(~rej))
    two = 0 < nf < len(y)
    return {"auc": float(roc_auc_score(y, s)) if two else float("nan"),
            "ap": float(average_precision_score(y, s)) if two else float("nan"),
            "capture": float((nf - esc) / nf) if nf else float("nan"),
            "overkill": ovk, "escapes": esc, "cost": int(COST_ESCAPE * esc + COST_OVERKILL * ovk),
            "dppm": float(1e6 * esc / shipped) if shipped else 0.0,
            "reject_rate": float(rej.mean()), "threshold": float(threshold), "n": int(len(y)), "n_fail": nf}
def choose_threshold(y_true, p, grid=None) -> float:
    """Threshold with the lowest cost (20 x escapes + overkill) on (y_true, p). Use it on the VALIDATION lots
    (or on out-of-fold train predictions), never on the test lots. grid default: every distinct score
    plus +inf (reject nothing). Ties go to the highest threshold (fewest rejects)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(p, float)
    if grid is None:
        order = np.argsort(-s, kind="stable")
        ss, yy = s[order], y[order]
        cum_fail = np.cumsum(yy)
        cum_good = np.cumsum(1 - yy)
        last = np.r_[ss[1:] != ss[:-1], True]       # reject all dies with score >= ss[i]
        cand = ss[last]
        cost = COST_ESCAPE * (y.sum() - cum_fail[last]) + COST_OVERKILL * cum_good[last]
        cand = np.r_[np.inf, cand]
        cost = np.r_[COST_ESCAPE * y.sum(), cost]
        return float(cand[int(np.argmin(cost))])
    grid = np.asarray(grid, float)
    costs = [COST_ESCAPE * np.sum((s < t) & (y == 1)) + COST_OVERKILL * np.sum((s >= t) & (y == 0)) for t in grid]
    best = np.flatnonzero(costs == np.min(costs))
    return float(grid[best].max())
# ---------------------------------------------------------------- results registry
TEST_MODULE = "m52_capstone_comparison_report"
def results_dir() -> Path:
    """modules/b7_capstones/results (override with the env variable DSLEARN_CAPSTONE_RESULTS)."""
    return Path(os.environ.get("DSLEARN_CAPSTONE_RESULTS", REPO_ROOT / "modules" / "b7_capstones" / "results"))
def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in v]
    return v
def save_result(module_id: str, model_name: str, metrics: dict, val_predictions, test_predictions=None,
                extra: dict | None = None) -> Path:
    """Write one model's result to results/<module_id>__<model_slug>.json (overwrites: idempotent).
    metrics: usually score(y_val, p_val, threshold) (must contain at least auc, ap, cost and threshold).
    val_predictions: one FT-fail score per die of get_val(), in its row order (checked).
    test_predictions: only m52 may pass them (ValueError otherwise). extra: any JSON-able notes
    (hyperparameters, CV scores). Returns the path.
    """
    need = {"auc", "ap", "cost", "threshold"}
    if not need <= set(metrics):
        raise ValueError(f"metrics must contain {sorted(need)}")
    pv = np.asarray(val_predictions, float).ravel()
    n_val = int(get_val().shape[0])
    if pv.shape[0] != n_val:
        raise ValueError(f"val_predictions has {pv.shape[0]} values, get_val() has {n_val} dies")
    if test_predictions is not None and module_id != TEST_MODULE:
        raise ValueError("only m52 may save test-lot predictions; pass test_predictions=None")
    rec = {"module_id": module_id, "model_name": model_name, "saved_at": _dt.datetime.now().isoformat(timespec="seconds"),
           "seed": SEED, "metrics": _clean(dict(metrics)), "val_predictions": _clean(pv),
           "test_predictions": None if test_predictions is None else _clean(np.asarray(test_predictions, float).ravel()),
           "extra": _clean(extra or {})}
    d = results_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{module_id}__{_slug(model_name)}.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    return path
def load_results(with_predictions: bool = False) -> pd.DataFrame:
    """All saved results as one DataFrame (one row per module/model, metrics flattened into columns).
    with_predictions=True adds the val_predictions / test_predictions arrays as object columns."""
    rows = []
    for f in sorted(results_dir().glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        row = {"module_id": r["module_id"], "model_name": r["model_name"], "saved_at": r["saved_at"]}
        row.update(r["metrics"])
        if with_predictions:
            row["val_predictions"] = np.asarray(r["val_predictions"], float)
            tp = r.get("test_predictions")
            row["test_predictions"] = None if tp is None else np.asarray(tp, float)
        row["extra"] = r.get("extra", {})
        rows.append(row)
    return pd.DataFrame(rows)
