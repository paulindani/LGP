"""Shared data loading, prediction export and result reporting for the runners (spectral GP, TabPFN-3, TabICL-2, CRPS ensemble,
Flow-Spline, SLGP).

All runners read the SAME split file: an npz with X_tr, y_tr, X_va, y_va, X_te, y_te (written by tools/make_raw_npz.py, features
z-scored by the training rows; the `_mg` variant has the per-coordinate median-gap rescaling used by the GP recipe). The val rows
of the file are pooled into the training set (the files used here carry only a token 20-row val set); a runner that needs a
validation set for early stopping carves it from the pooled training rows (val_frac). `n_train_max` subsamples the training rows
with a fixed seed (the in-context models are capped at 100k rows). `keep_val=True` keeps the file's own val rows as the val block
instead (the benchmark protocol: models that need a stopping signal train on train and stop on val).

Prediction export (`--pred_out`, read by scripts/run_sweep.py into bench/store.py cells): `pred_grid` is a per-split response grid
(a deterministic function of the train + val targets, so every model of a split shares it) and `save_pred` writes per block
(test, and val when it was held out) the exact per-row header y, mean, logpdf (log density at y), pit (CDF at y), crps, plus the
predictive CDF on the grid (float32), which is what mixtures, mixture CRPS and calibration tests are computed from.
"""
import json
import os
import time

import numpy as np


def load_split(npz, n_train_max=0, seed=0, val_frac=0.0, keep_val=False):
    z = np.load(npz)
    tgt = lambda k: z[f"r_{k}"] if f"r_{k}" in z.files else z[f"y_{k}"]  # noqa: E731
    X_te, y_te = np.asarray(z["X_te"], np.float64), np.asarray(tgt("te"), np.float64).reshape(-1)
    if keep_val:
        assert not n_train_max and not val_frac, "keep_val: the file's val rows are the val set (no carving, no subsampling)"
        X_va, y_va = np.asarray(z["X_va"], np.float64), np.asarray(tgt("va"), np.float64).reshape(-1)
        assert len(y_va) > 0, f"{npz}: keep_val needs a non-empty val block"
        X, y = np.asarray(z["X_tr"], np.float64), np.asarray(tgt("tr"), np.float64).reshape(-1)
        return {"train": (X, y), "val": (X_va, y_va), "test": (X_te, y_te), "n_full_train": len(y)}
    X = np.concatenate([np.asarray(z["X_tr"], np.float64), np.asarray(z["X_va"], np.float64)], axis=0)
    y = np.concatenate([np.asarray(tgt("tr"), np.float64).reshape(-1), np.asarray(tgt("va"), np.float64).reshape(-1)])
    n_full = len(y)
    if n_train_max and n_full > n_train_max:
        sub = np.random.RandomState(seed).choice(n_full, n_train_max, replace=False)
        X, y = X[sub], y[sub]
    X_va = np.zeros((0, X.shape[1])); y_va = np.zeros((0,))
    if val_frac > 0:
        perm = np.random.RandomState(seed + 1).permutation(len(y))
        n_va = max(int(round(val_frac * len(y))), 20)
        X_va, y_va, X, y = X[perm[:n_va]], y[perm[:n_va]], X[perm[n_va:]], y[perm[n_va:]]
    return {"train": (X, y), "val": (X_va, y_va), "test": (X_te, y_te), "n_full_train": n_full}


def pred_grid(npz):
    """The split's shared response grid: 600 quantiles of the train + val targets and 400 uniform points on their range widened by
    10% per side, merged (duplicates dropped, so at most 1000 points; discrete targets give fewer)."""
    z = np.load(npz)
    y = np.concatenate([np.asarray(z["y_tr"], np.float64).reshape(-1), np.asarray(z["y_va"], np.float64).reshape(-1)])
    lo, hi = y.min(), y.max()
    pad = 0.1 * (hi - lo)
    return np.unique(np.concatenate([np.quantile(y, np.linspace(0.0, 1.0, 600)), np.linspace(lo - pad, hi + pad, 400)]))


def save_pred(path, y_grid, dist_type, blocks, **extra):
    """blocks: {"test": dict(y, mean, logpdf, pit, crps, cdf), "val": ...}; cdf is (n, len(y_grid)), clipped to [0, 1] and made
    monotone. Extra arrays (e.g. the model's own payload) are stored as-is."""
    out = {"y_grid": np.asarray(y_grid, np.float64), "dist_type": np.array(dist_type)}
    for b, d in blocks.items():
        n = len(d["y"])
        for k in ("y", "mean", "logpdf", "pit", "crps"):
            v = np.asarray(d[k], np.float64).reshape(-1)
            assert v.shape == (n,), f"{b}.{k}: shape {v.shape}, expected ({n},)"
            out[f"{b}_{k}"] = v
        cdf = np.asarray(d["cdf"], np.float64)
        assert cdf.shape == (n, len(y_grid)), f"{b}.cdf: shape {cdf.shape}, expected ({n}, {len(y_grid)})"
        out[f"{b}_cdf"] = np.clip(np.maximum.accumulate(np.nan_to_num(cdf, nan=0.0), axis=1), 0.0, 1.0).astype(np.float32)
    out.update({k: np.asarray(v) for k, v in extra.items()})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **out)


def report(out, model, dataset, n_train, n_test, metrics, seconds, extra=None):
    """One uniform RESULT line + a JSON file with the same fields (metrics: nll, rmse, crps, cde, pit_ks, pz_bias, pz_nmad, pz_outlier)."""
    rec = {"model": model, "dataset": dataset, "n_train": int(n_train), "n_test": int(n_test), "seconds": float(seconds),
           "date": time.strftime("%Y-%m-%d %H:%M"), **{k: float(v) for k, v in metrics.items()}, **(extra or {})}
    print(f"RESULT model={model} dataset={dataset} n_train={n_train} nll={rec['nll']:+.4f} rmse={rec['rmse']:.5f} crps={rec['crps']:.5f} "
          f"cde={rec['cde']:+.3f} pit_ks={rec['pit_ks']:.4f} pz_nmad={rec['pz_nmad']:.5f} pz_outlier={rec['pz_outlier']:.4f} ({seconds:.0f}s)", flush=True)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(rec, f, indent=1)
    return rec
