"""Heavy training of the m51 capstone (deep learning) once, on the GPU; the lesson and the page load the assets.
Run (after scripts/tune_m51.py wrote m51_cv_grid.json):
    . scripts/env/activate_cuda.sh   (inside the ds_learning env)
    python scripts/train_m51.py
Writes modules/b7_capstones/m51_capstone_deep_learning/assets/m51_assets.npz and m51_summary.json (overwrites).
Steps (train lots only for every fit; the validation lots are only scored; the test lots are never read):
    1. best grid row by lot-CV AP -> fixed epoch count = median of its early-stopping epochs
    2. out-of-fold (OOF) MLP scores on the train lots with that configuration (lot-grouped 5 folds)
    3. seed ensemble: 5 MLPs on all train lots (fixed epochs), prior-corrected, averaged; MC dropout (T = 30)
    4. wafer-map CNN (plain) and MLP + CNN residual (channel 0 = MLP logit), early stopping on one held-out
       train-lot fold, 3 seeds each
"""
import json
import os
import sys
import time
from pathlib import Path
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from dslearn import capstone as C  # noqa: E402
from dslearn import dl_m51 as D  # noqa: E402
OUT = Path(__file__).resolve().parent.parent / "modules" / "b7_capstones" / "m51_capstone_deep_learning" / "assets"
N_SEEDS, N_CNN_SEEDS, T_MC = 5, 3, 30
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
def main() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    print("GPUs:", gpus)
    if not gpus:
        raise SystemExit("no GPU visible: source scripts/env/activate_cuda.sh in the ds_learning env (no CPU fallback)")
    tf.config.experimental.enable_tensor_float_32_execution(False)
    t_all = time.time()
    grid = json.loads((OUT / "m51_cv_grid.json").read_text(encoding="utf-8"))["grid"]
    # the module studies the embedding + class weights + prior correction: keep only those rows; they are all within
    # one CV standard deviation of the overall best row, so this costs nothing measurable (the lesson shows it)
    best = max([g for g in grid if g["use_card"] and g["weight"] != "none"], key=lambda g: g["cv_ap"])
    ep = int(np.median(best["best_epochs"]))
    print("best config:", best["name"], f"CV AP {best['cv_ap']:.3f}", "epochs", ep)
    kw = dict(dropout=best["dropout"], use_card=best["use_card"], widths=tuple(best["widths"]))
    tr, va = C.get_train(), C.get_val()
    C.assert_no_test_lots(tr)
    C.assert_no_test_lots(va)
    F = D.NUM_FEATURES
    y, yv, card, card_v = tr[C.TARGET].to_numpy(), va[C.TARGET].to_numpy(), D.card_index(tr), D.card_index(va)
    r = D.weight_ratio(y, best["weight"])
    splits = C.lot_cv_splits(tr, 5)
    C.assert_lot_grouped(splits, tr["lot"])
    # 2. OOF scores (prior-corrected) with the chosen configuration
    oof = np.zeros(len(tr))
    for k, (a, b) in enumerate(splits):
        pre = C.make_preprocessor(F).fit(tr.iloc[a][F])
        A, B = pre.transform(tr.iloc[a][F]).astype("float32"), pre.transform(tr.iloc[b][F]).astype("float32")
        m, _ = D.fit_mlp(A, card[a], y[a], r, seed=k, epochs=ep, **kw)
        oof[b] = D.prior_correct(D.predict(m, B, card[b]), r)
    print(f"OOF AP {C.score(y, oof, 0.5)['ap']:.3f}", flush=True)
    # 3. seed ensemble on all train lots
    pre = C.make_preprocessor(F).fit(tr[F])
    Xt, Xv = pre.transform(tr[F]).astype("float32"), pre.transform(va[F]).astype("float32")
    seeds_raw, seeds_pc, hist = [], [], []
    for s in range(N_SEEDS):
        m, h = D.fit_mlp(Xt, card, y, r, seed=100 + s, epochs=ep, **kw)
        raw = D.predict(m, Xv, card_v)
        seeds_raw.append(raw)
        seeds_pc.append(D.prior_correct(raw, r))
        hist.append(h["loss"])
        if s == 0:
            m0 = m
            np_check = float(np.max(np.abs(D.mlp_numpy(m, Xv[:2000], card_v[:2000]) - raw[:2000])))
            mc = D.mc_dropout(m, Xv, card_v, T=T_MC, seed=0)
            m0.save(OUT / "m51_mlp_seed0.keras")
        print(f"seed {s}: val AP {C.score(yv, seeds_pc[-1], 0.5)['ap']:.3f}", flush=True)
    seeds_pc = np.array(seeds_pc)
    p_ens = seeds_pc.mean(0)
    mc_pc = D.prior_correct(mc, r)
    # 4. wafer-map CNNs: early stopping on fold-0 lots of the train lots
    a, b = splits[0]
    trA, trB = tr.iloc[a], tr.iloc[b]
    preC = C.make_preprocessor(F).fit(trA[F])
    Z = {n: preC.transform(d[F]).astype("float32") for n, d in [("A", trA), ("B", trB), ("V", va)]}
    lg = {"A": logit(oof[a]), "B": logit(oof[b]), "V": logit(p_ens)}
    cnn = {}
    for mode in ["plain", "residual"]:
        T = {}
        for n, d in [("A", trA), ("B", trB), ("V", va)]:
            ZZ = Z[n] if mode == "plain" else np.c_[lg[n][:, None], Z[n]].astype("float32")
            T[n] = D.wafer_tensors(d, ZZ)
        ps, eps = [], []
        for s in range(N_CNN_SEEDS):
            XA, YA, MA, _ = T["A"]
            XB, YB, MB, _ = T["B"]
            extra = {} if mode == "plain" else {"skip": 1.0}
            m, h = D.fit_cnn(XA, YA, MA, r, seed=200 + s, val=(XB, YB, MB), **extra)
            ps.append(D.cnn_rows(m, T["V"][0], T["V"][3]))
            eps.append(int(np.argmin(h["val_loss"])) + 1)
        p = D.prior_correct(np.mean(ps, 0), r) if mode == "plain" else np.mean(ps, 0)
        cnn[mode] = {"p": p, "epochs": eps}
        print(f"CNN {mode}: val AP {C.score(yv, p, 0.5)['ap']:.3f} epochs {eps}", flush=True)
    np.savez_compressed(OUT / "m51_assets.npz", oof=oof, seeds_raw=np.array(seeds_raw), seeds_pc=seeds_pc,
                        p_ens=p_ens, mc=mc_pc.astype("float32"), cnn_plain=cnn["plain"]["p"],
                        cnn_residual=cnn["residual"]["p"], loss=np.array([np.pad(l, (0, ep - len(l))) for l in hist]))
    summ = {"best": best, "epochs": ep, "r": r, "weight": best["weight"], "n_seeds": N_SEEDS, "T_mc": T_MC,
            "numpy_vs_keras_max_abs": np_check, "cnn_epochs": {k: v["epochs"] for k, v in cnn.items()},
            "device": str(gpus[0].name), "tf": tf.__version__, "seconds": round(time.time() - t_all, 1)}
    (OUT / "m51_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ)[:400])
if __name__ == "__main__":
    main()
