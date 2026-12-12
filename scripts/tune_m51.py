"""Lot-grouped CV hyperparameter grid of the m51 tabular MLP (train lots L01-L10 only), on the GPU.
Run: . scripts/env/activate_cuda.sh (in the ds_learning env), then python scripts/tune_m51.py
Writes modules/b7_capstones/m51_capstone_deep_learning/assets/m51_cv_grid.json (idempotent: overwrites).
Why a script: every Keras fit costs about 9 s (graph build + compile), so a 7-config x 5-fold grid (35 fits,
about 5 min) does not fit in the 3-minute notebook budget. The lesson loads this grid and re-runs the
chosen configuration live, so the choice is reproducible and checked.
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
GRID = [  # (name, class weight mode, dropout, use_card, widths)
    ("no weight, dropout 0.3", "none", 0.3, True, (64, 32)),
    ("sqrt weight, dropout 0.3", "sqrt", 0.3, True, (64, 32)),
    ("balanced weight, dropout 0.3", "balanced", 0.3, True, (64, 32)),
    ("sqrt weight, dropout 0.1", "sqrt", 0.1, True, (64, 32)),
    ("sqrt weight, dropout 0.5", "sqrt", 0.5, True, (64, 32)),
    ("sqrt weight, dropout 0.3, no card embedding", "sqrt", 0.3, False, (64, 32)),
    ("sqrt weight, dropout 0.3, wide 128-64", "sqrt", 0.3, True, (128, 64)),
]
def main() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    print("GPUs:", gpus)
    if not gpus:
        raise SystemExit("no GPU visible: source scripts/env/activate_cuda.sh in the ds_learning env (no CPU fallback)")
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tr = C.get_train()
    C.assert_no_test_lots(tr)
    y, card, F = tr[C.TARGET].to_numpy(), D.card_index(tr), D.NUM_FEATURES
    splits = C.lot_cv_splits(tr, 5)
    C.assert_lot_grouped(splits, tr["lot"])
    folds = []
    for a, b in splits:
        pre = C.make_preprocessor(F).fit(tr.iloc[a][F])       # fitted inside the training fold
        folds.append((pre.transform(tr.iloc[a][F]).astype("float32"), pre.transform(tr.iloc[b][F]).astype("float32")))
    rows = []
    for name, mode, drop, use_card, widths in GRID:
        t0, aps, eps = time.time(), [], []
        r = D.weight_ratio(y, mode)
        for k, (a, b) in enumerate(splits):
            A, B = folds[k]
            m, h = D.fit_mlp(A, card[a], y[a], r, seed=k, val=(B, card[b], y[b]), dropout=drop, use_card=use_card,
                             widths=widths)
            aps.append(C.score(y[b], D.predict(m, B, card[b]), 0.5)["ap"])
            eps.append(int(np.argmax(h["val_ap"])) + 1)
        rows.append({"name": name, "weight": mode, "r": r, "dropout": drop, "use_card": use_card, "widths": list(widths),
                     "fold_ap": aps, "cv_ap": float(np.mean(aps)), "cv_ap_sd": float(np.std(aps, ddof=1)),
                     "best_epochs": eps})
        print(f"{name:45s} CV AP {np.mean(aps):.3f} +- {np.std(aps, ddof=1):.3f}  epochs {eps}  {time.time() - t0:.0f} s",
              flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "m51_cv_grid.json").write_text(json.dumps({"grid": rows, "folds": [sorted(set(tr['lot'].iloc[b])) for _, b in splits],
                                                       "device": str(gpus[0].name)}, indent=1), encoding="utf-8")
    print("wrote", OUT / "m51_cv_grid.json")
if __name__ == "__main__":
    main()
