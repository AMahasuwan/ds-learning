"""Label-free screening helpers for the m50 capstone (unsupervised / anomaly view of the shared problem).
Used by scripts/make_m50.py (lesson, solution, page assets) and app/pages/50_capstone_unsupervised_anomaly.py.
Everything here is fitted WITHOUT the FT label; the labels of the validation lots are used only to evaluate.
Contents
    ws_scaler / ws_matrix       make_preprocessor on the 19 WS tests (no nuisance columns, no missing flags)
    robust_z_by_lot / pat_score dynamic PAT: robust z (median, 1.4826 MAD) per lot, score = max |z|
    static_pat_limits           static PAT: median +- k robust sd learned on the train lots
    mahalanobis_scratch         d^2 = (x - mu)^T S^-1 (x - mu) from scratch
    pca_spe_t2                  PCA residual SPE (Q statistic) and Hotelling T^2 in the first q components
    lof_scratch                 local outlier factor from scratch (k-distance, reachability, lrd)
    iforest_scores_scratch      isolation-forest score rebuilt from the fitted trees: -2^(-E h / c(psi))
    c_factor                    average path length of an unsuccessful BST search, c(n)
    AnomalyFeatures             sklearn transformer: preprocessed features + label-free anomaly scores
    lot_bootstrap_ci            hierarchical bootstrap (lots, then wafers within lot) CI of AP and cost
    lot_fingerprint_t2          lot-level excursion score: robust T^2 of each lot's medians vs the other lots
    build_autoencoder           small dense Keras autoencoder (m36) for reconstruction-error scoring
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from dslearn import capstone as C
WS = list(C.WS_TESTS)
def ws_scaler(fit_df: pd.DataFrame):
    """make_preprocessor(WS_TESTS) fitted on fit_df (label-free: X only)."""
    return C.make_preprocessor(WS).fit(fit_df[WS])
def ws_matrix(pre, df: pd.DataFrame) -> np.ndarray:
    """Scaled WS matrix (n, 19): the preprocessor output without the missing-value indicator columns."""
    return pre.transform(df[WS])[:, :len(WS)]
def _log_ws(df: pd.DataFrame, cols=None) -> np.ndarray:
    cols = WS if cols is None else cols
    X = df[cols].to_numpy(float, copy=True)
    for j, c in enumerate(cols):
        if c in C.LOG_FEATURES:
            X[:, j] = np.log10(np.clip(X[:, j], 1e-6, None))
    return X
def robust_z_by_lot(df: pd.DataFrame, cols=None, by: str = "lot") -> np.ndarray:
    """Dynamic PAT robust z: (x - median_lot) / (1.4826 MAD_lot) per column, computed inside every lot
    (leakages in log10). NaN stays NaN. Uses only WS readings of the lot itself (available before ink-out)."""
    X = _log_ws(df, cols)
    Z = np.full(X.shape, np.nan)
    for _, idx in df.groupby(by).indices.items():
        A = X[idx]
        med = np.nanmedian(A, axis=0)
        mad = 1.4826 * np.nanmedian(np.abs(A - med), axis=0)
        Z[idx] = (A - med) / np.where(mad > 0, mad, 1.0)
    return Z
def pat_score(df: pd.DataFrame, cols=None, by: str = "lot") -> np.ndarray:
    """Dynamic PAT score per die = max over the tests of |robust z within its lot| (NaN tests ignored)."""
    Z = np.abs(robust_z_by_lot(df, cols, by))
    return np.nan_to_num(np.nanmax(np.where(np.isnan(Z), -np.inf, Z), axis=1), neginf=0.0)
def static_pat_limits(train_df: pd.DataFrame, k: float = 6.0, cols=None) -> pd.DataFrame:
    """Static PAT: limits median +- k * 1.4826 MAD learned once on the train lots (leakages in log10)."""
    cols = WS if cols is None else cols
    X = _log_ws(train_df, cols)
    med = np.nanmedian(X, axis=0)
    rsd = 1.4826 * np.nanmedian(np.abs(X - med), axis=0)
    return pd.DataFrame({"median": med, "robust_sd": rsd, "lo": med - k * rsd, "hi": med + k * rsd}, index=cols)
def static_pat_score(df: pd.DataFrame, limits: pd.DataFrame) -> np.ndarray:
    """max |x - median| / robust_sd over the tests, with the static (train-lot) centre and spread."""
    X = _log_ws(df, list(limits.index))
    Z = np.abs((X - limits["median"].to_numpy()) / limits["robust_sd"].to_numpy())
    return np.nan_to_num(np.nanmax(np.where(np.isnan(Z), -np.inf, Z), axis=1), neginf=0.0)
def mahalanobis_scratch(X: np.ndarray, mu: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance of every row of X to (mu, S): solve, never invert explicitly."""
    D = X - mu
    L = np.linalg.cholesky(S)
    W = np.linalg.solve(L, D.T)
    return np.sum(W * W, axis=0)
def pca_spe_t2(Z_fit: np.ndarray, Z: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA from scratch (SVD of the centred fit matrix). Returns (SPE, T2, explained variance ratio):
    SPE = ||z - P P^T z||^2 (off-model distance), T2 = sum_j t_j^2 / lambda_j over the first q scores."""
    mu = Z_fit.mean(axis=0)
    U, s, Vt = np.linalg.svd(Z_fit - mu, full_matrices=False)
    lam = s ** 2 / (len(Z_fit) - 1)
    P = Vt[:q].T
    T = (Z - mu) @ P
    R = (Z - mu) - T @ P.T
    return np.sum(R ** 2, axis=1), np.sum(T ** 2 / lam[:q], axis=1), lam / lam.sum()
def lof_scratch(X: np.ndarray, k: int) -> np.ndarray:
    """Local outlier factor of every row of X within X (training-set LOF, like sklearn's
    negative_outlier_factor_ with the sign flipped). O(n^2) memory: for small n only."""
    D = np.sqrt(np.maximum(np.sum(X ** 2, 1)[:, None] + np.sum(X ** 2, 1)[None, :] - 2 * X @ X.T, 0))
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1, kind="stable")[:, :k]
    kdist = D[np.arange(len(X)), nn[:, -1]]
    reach = np.maximum(D[np.arange(len(X))[:, None], nn], kdist[nn])
    lrd = 1.0 / (np.mean(reach, axis=1) + 1e-10)
    return np.mean(lrd[nn], axis=1) / lrd
def c_factor(n) -> np.ndarray:
    """c(n) = 2 H(n-1) - 2 (n-1)/n, H(i) ~ ln(i) + 0.5772: the mean path length of an unsuccessful search
    in a binary search tree of n points (c(1) = 0, c(2) = 1). It normalises isolation-forest depths."""
    n = np.asarray(n, float)
    out = np.zeros_like(n)
    big = n > 2
    out[big] = 2.0 * (np.log(n[big] - 1.0) + np.euler_gamma) - 2.0 * (n[big] - 1.0) / n[big]
    out[n == 2] = 1.0
    return out
def iforest_scores_scratch(iso, X: np.ndarray) -> np.ndarray:
    """Rebuild sklearn IsolationForest.score_samples from its trees: for every tree the depth of the leaf
    reached plus c(n_leaf) (the unbuilt rest of the tree), averaged over trees: s = -2^(-E[h] / c(psi))."""
    h = np.zeros(len(X))
    for tree, feats in zip(iso.estimators_, iso.estimators_features_):
        Xs = X[:, feats]
        leaves = tree.apply(Xs)
        depth = np.asarray(tree.decision_path(Xs).sum(axis=1)).ravel() - 1
        h += depth + c_factor(tree.tree_.n_node_samples[leaves])
    h /= len(iso.estimators_)
    return -(2.0 ** (-h / c_factor([iso.max_samples_])[0]))
ANOMALY_COLUMNS = ["a_mahalanobis", "a_iforest", "a_pca_spe"]
class AnomalyFeatures(BaseEstimator, TransformerMixin):
    """Pipeline step: label-free anomaly scores appended to the preprocessed features.
    fit(X) learns, on the training rows only and WITHOUT y: make_preprocessor(columns), a robust covariance
    (MinCovDet) and an isolation forest and a PCA on the 19 WS tests. transform(X) returns
    [preprocessed columns | log robust Mahalanobis d^2 | isolation-forest score | log PCA SPE].
    X: DataFrame holding `columns` (all WS_TESTS must be among them). Inside a CV pipeline it is refitted
    per fold, so the anomaly models never see the held-out lots."""
    def __init__(self, columns=None, q: int = 10, n_trees: int = 200, support_fraction: float = 0.75,
                 add_scores: bool = True, random_state: int = 0):
        self.columns = columns
        self.q = q
        self.n_trees = n_trees
        self.support_fraction = support_fraction
        self.add_scores = add_scores
        self.random_state = random_state
    def fit(self, X, y=None):
        from sklearn.covariance import MinCovDet
        from sklearn.decomposition import PCA
        from sklearn.ensemble import IsolationForest
        cols = list(self.columns or C.FEATURES)
        self.cols_ = cols
        X = pd.DataFrame(X, columns=cols) if not isinstance(X, pd.DataFrame) else X
        self.pre_ = C.make_preprocessor(cols, scale=False).fit(X[cols])
        if self.add_scores:
            self.ws_pre_ = ws_scaler(X)
            Z = ws_matrix(self.ws_pre_, X)
            self.mcd_ = MinCovDet(support_fraction=self.support_fraction, random_state=self.random_state).fit(Z[::3])
            self.iso_ = IsolationForest(n_estimators=self.n_trees, max_samples=256,
                                        random_state=self.random_state).fit(Z)
            self.pca_ = PCA(self.q).fit(Z)
        return self
    def scores(self, X) -> np.ndarray:
        Z = ws_matrix(self.ws_pre_, X)
        R = Z - self.pca_.inverse_transform(self.pca_.transform(Z))
        return np.c_[np.log(self.mcd_.mahalanobis(Z) + 1e-9), -self.iso_.score_samples(Z),
                     np.log(np.sum(R ** 2, axis=1) + 1e-9)]
    def transform(self, X):
        X = pd.DataFrame(X, columns=self.cols_) if not isinstance(X, pd.DataFrame) else X
        A = self.pre_.transform(X[self.cols_])
        return np.c_[A, self.scores(X)] if self.add_scores else A
def lot_bootstrap_ci(y, s, lots, wafers, threshold: float, n_boot: int = 300, seed: int = 0,
                     alpha: float = 0.10) -> dict:
    """Hierarchical bootstrap of the validation lots: draw lots with replacement, then wafers with
    replacement inside each drawn lot, and recompute AP and the cost at the FIXED threshold.
    Cost is rescaled to the size of the original set so it is comparable with the point value.
    Returns {ap, ap_lo, ap_hi, cost, cost_lo, cost_hi} (a (1 - alpha) percentile interval)."""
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
        c = C.COST_ESCAPE * np.sum(~rej & (yb == 1)) + C.COST_OVERKILL * np.sum(rej & (yb == 0))
        costs.append(c * len(y) / len(yb))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    rej = s >= threshold
    cost0 = C.COST_ESCAPE * np.sum(~rej & (y == 1)) + C.COST_OVERKILL * np.sum(rej & (y == 0))
    return {"ap": float(average_precision_score(y, s)), "ap_lo": float(np.percentile(aps, q[0])),
            "ap_hi": float(np.percentile(aps, q[1])), "cost": float(cost0),
            "cost_lo": float(np.percentile(costs, q[0])), "cost_hi": float(np.percentile(costs, q[1]))}
def lot_fingerprint_t2(df: pd.DataFrame, cols=None) -> pd.Series:
    """Lot-level excursion score (label-free): the median of every WS test per lot, then for each lot the
    sum over tests of its squared robust z against the OTHER lots (leave-one-lot-out median and MAD).
    A whole-lot shift that per-lot (dynamic) PAT cannot see shows up here."""
    cols = WS if cols is None else cols
    X = pd.DataFrame(_log_ws(df, cols), columns=cols)
    M = X.groupby(df["lot"].to_numpy()).median()
    out = {}
    for lot in M.index:
        rest = M.drop(index=lot)
        med = rest.median()
        rsd = 1.4826 * (rest - med).abs().median()
        rsd = rsd.where(rsd > 0, rest.std() + 1e-12)
        out[lot] = float((((M.loc[lot] - med) / rsd) ** 2).sum())
    return pd.Series(out).sort_values(ascending=False)
def build_autoencoder(n_in: int, hidden: int = 12, code: int = 4, l2: float = 1e-4, lr: float = 3e-3):
    """Dense autoencoder n_in -> hidden -> code -> hidden -> n_in (ReLU, linear output), MSE loss, Adam."""
    import keras
    reg = keras.regularizers.l2(l2)
    inp = keras.Input((n_in,))
    h = keras.layers.Dense(hidden, activation="relu", kernel_regularizer=reg)(inp)
    z = keras.layers.Dense(code, activation="linear", kernel_regularizer=reg, name="code")(h)
    h2 = keras.layers.Dense(hidden, activation="relu", kernel_regularizer=reg)(z)
    out = keras.layers.Dense(n_in, activation="linear")(h2)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return model
def autoencoder_numpy(model, X: np.ndarray) -> np.ndarray:
    """Forward pass of build_autoencoder in NumPy with the Keras weights (from-scratch check)."""
    W = [w.numpy() if hasattr(w, "numpy") else np.asarray(w) for w in model.weights]
    a = X
    for i in range(0, len(W), 2):
        a = a @ W[i] + W[i + 1]
        if i in (0, 4):
            a = np.maximum(a, 0)
    return a
