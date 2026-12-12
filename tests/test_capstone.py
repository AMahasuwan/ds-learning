"""Unit tests of dslearn/capstone.py, the shared Block 7 capstone problem (m46-m52)."""
import time
import numpy as np
import pandas as pd
import pytest
from dslearn import capstone as C
@pytest.fixture(autouse=True)
def tmp_results(tmp_path, monkeypatch):
    monkeypatch.setenv("DSLEARN_CAPSTONE_RESULTS", str(tmp_path / "results"))
def test_generation_fast_and_shaped():
    C._generate.cache_clear()
    t0 = time.time()
    df = C.make_dataset()
    assert time.time() - t0 < 5.0
    assert 20_000 <= len(df) <= 40_000
    assert df["lot"].nunique() == 16 and df["wafer"].nunique() == 96
    assert 0.01 <= df[C.TARGET].mean() <= 0.02
    for c in C.ID_COLUMNS + C.FEATURES + C.LEAK_COLUMNS + [C.REG_TARGET, C.TARGET]:
        assert c in df.columns, c
        assert c in C.DATA_DICTIONARY, c
    assert 15 <= len(C.WS_TESTS) <= 30
    assert df["die_id"].is_unique
def test_deterministic_and_copy():
    a, b = C.make_dataset(), C.make_dataset()
    pd.testing.assert_frame_equal(a, b)
    a.loc[0, "vref_ws_mv"] = -1.0
    assert C.make_dataset().loc[0, "vref_ws_mv"] != -1.0
    assert not C.make_dataset(seed=1)["vref_ws_mv"].equals(b["vref_ws_mv"])
def test_structure_twins_leak_excursion_missing():
    df = C.make_dataset()
    tr = C.get_train()
    for a, b in C.TWINS:
        va, vb = tr[a], tr[b]
        if a in C.LOG_FEATURES:
            va, vb = np.log10(va), np.log10(vb)
        assert np.corrcoef(va, vb)[0, 1] > 0.9
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(tr[C.TARGET], tr["ft_idd_ma"]) > 0.95
    rate = df.groupby("lot")[C.TARGET].mean()
    assert rate.idxmax() == C.EXCURSION_LOT and rate.max() > 2 * rate.median()
    assert df["psrr_db"].isna().mean() > 0.005 and df["gain_db"].isna().any()
    assert df["rcont_ohm"].max() > 5 * df["rcont_ohm"].median()
def test_split_frozen_and_disjoint():
    tr, va = C.get_train(), C.get_val()
    assert sorted(tr["lot"].unique()) == C.SPLIT["train"]
    assert sorted(va["lot"].unique()) == C.SPLIT["val"]
    assert not set(tr["lot"]) & set(va["lot"])
    assert len(tr) + len(va) + 3 * 6 * 317 == len(C.make_dataset())
    C.assert_no_test_lots(tr)
    C.assert_no_test_lots(va)
def test_get_test_guard_and_log():
    with pytest.raises(PermissionError):
        C.get_test()
    te = C.get_test(allow_test=True, caller="unit-test")
    assert sorted(te["lot"].unique()) == C.SPLIT["test"]
    with pytest.raises(AssertionError):
        C.assert_no_test_lots(te)
    log = (C.results_dir() / "test_access.log").read_text()
    assert "unit-test" in log and "test_capstone.py" in log
def test_lot_group_cv():
    tr = C.get_train()
    splits = C.lot_cv_splits(tr, 5)
    assert len(splits) == 5
    C.assert_lot_grouped(splits, tr["lot"])
    te_all = np.concatenate([te for _, te in splits])
    assert np.array_equal(np.sort(te_all), np.arange(len(tr)))
    assert all(len(set(tr["lot"].to_numpy()[te])) == 2 for _, te in splits)
    with pytest.raises(ValueError):
        list(C.LotGroupKFold(5).split(np.zeros(4)))
    bad = [(np.array([0, 1]), np.array([1, 2]))]
    with pytest.raises(AssertionError):
        C.assert_lot_grouped(bad, np.array(["a", "a", "b"]))
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    s = cross_val_score(make_pipeline(C.make_preprocessor(), LogisticRegression(max_iter=2000)), tr[C.FEATURES],
                        tr[C.TARGET], groups=tr["lot"], cv=C.LotGroupKFold(5), scoring="average_precision")
    assert len(s) == 5 and np.all(s > 0.01)
def test_preprocessor_handles_nan_and_outliers():
    tr = C.get_train()
    pre = C.make_preprocessor().fit(tr[C.FEATURES])
    Z = pre.transform(tr[C.FEATURES])
    assert not np.isnan(Z).any()
    assert Z.shape[1] == len(C.FEATURES) + 3          # + missing indicators of gain, psrr, inl
    assert np.abs(Z[:, :len(C.FEATURES)]).max() < 12          # glitches clipped (indicators are rare 0/1)
def test_score_and_threshold_toy():
    y = np.array([1, 1, 0, 0, 0, 1])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.05, 0.6])
    s = C.score(y, p, 0.5)
    assert (s["escapes"], s["overkill"], s["cost"]) == (1, 1, 21)
    assert s["capture"] == pytest.approx(2 / 3)
    assert s["dppm"] == pytest.approx(1e6 * 1 / 3)
    assert s["auc"] == pytest.approx(7 / 9)
    t = C.choose_threshold(y, p)
    assert C.score(y, p, t)["cost"] == min(C.score(y, p, u)["cost"] for u in list(p) + [np.inf])
    assert C.choose_threshold(np.array([0, 0, 1]), np.array([0.1, 0.2, 0.3])) == pytest.approx(0.3)
    assert C.choose_threshold(y, p, grid=[0.15, 0.5, 0.7]) in (0.15, 0.5, 0.7)
    with pytest.raises(ValueError):
        C.score(y, p[:3], 0.5)
def test_neighbour_features():
    df = pd.DataFrame({"wafer": ["w"] * 4 + ["v"], "x": [0, 1, 0, 5, 0], "y": [0, 0, 1, 5, 0],
                       "a": [1.0, 2.0, 3.0, 9.0, 100.0]})
    nb = C.neighbour_features(df, ["a"], log_cols=[])
    assert nb.loc[0, "a_nb"] == pytest.approx(2.5)
    assert nb.loc[1, "a_nb"] == pytest.approx(2.0)
    assert np.isnan(nb.loc[3, "a_nb"]) and np.isnan(nb.loc[4, "a_nb"])
def test_registry_roundtrip():
    va = C.get_val()
    p = np.full(len(va), 0.01)
    m = C.score(va[C.TARGET], p, 0.5)
    path = C.save_result("m47_capstone_linear_probabilistic", "Toy model", m, p, extra={"C": 1.0})
    assert path.exists() and path.name == "m47_capstone_linear_probabilistic__toy_model.json"
    C.save_result("m47_capstone_linear_probabilistic", "Toy model", m, p)   # idempotent overwrite
    r = C.load_results(with_predictions=True)
    assert len(r) == 1 and r.loc[0, "cost"] == m["cost"] and len(r.loc[0, "val_predictions"]) == len(va)
    with pytest.raises(ValueError):
        C.save_result("m47_capstone_linear_probabilistic", "bad", m, p[:10])
    with pytest.raises(ValueError):
        C.save_result("m48_capstone_trees_boosting", "bad", m, p, test_predictions=np.zeros(5))
    with pytest.raises(ValueError):
        C.save_result("m48_capstone_trees_boosting", "bad", {"auc": 0.5}, p)
