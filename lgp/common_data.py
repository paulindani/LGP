"""Shared data loading and result reporting for the four runners (spectral GP, TabPFN-3, TabICL-2, CRPS ensemble).

All runners read the SAME split file: an npz with X_tr, y_tr, X_va, y_va, X_te, y_te (written by tools/make_raw_npz.py, features
z-scored by the training rows; the `_mg` variant has the per-coordinate median-gap rescaling used by the GP recipe). The val rows
of the file are pooled into the training set (the files used here carry only a token 20-row val set); a runner that needs a
validation set for early stopping carves it from the pooled training rows (val_frac), or keeps the file's own val rows apart
(keep_val). `n_train_max` subsamples the training rows with a fixed seed. `save_pred` / `pred_grid` export a runner's test predictive
(per-row log density, PIT, CRPS, mean, and the CDF on a shared response grid).
"""
import json
import os
import time

import numpy as np


def load_split(npz, n_train_max=0, seed=0, val_frac=0.0, keep_val=False):
    """keep_val: the file's val rows are returned as the validation set instead of being pooled into the training rows."""
    z = np.load(npz)
    tgt = lambda k: z[f"r_{k}"] if f"r_{k}" in z.files else z[f"y_{k}"]  # noqa: E731
    X_f, y_f = np.asarray(z["X_va"], np.float64), np.asarray(tgt("va"), np.float64).reshape(-1)
    X, y = np.asarray(z["X_tr"], np.float64), np.asarray(tgt("tr"), np.float64).reshape(-1)
    if not keep_val:
        X, y = np.concatenate([X, X_f], axis=0), np.concatenate([y, y_f])
    X_te, y_te = np.asarray(z["X_te"], np.float64), np.asarray(tgt("te"), np.float64).reshape(-1)
    n_full = len(y)
    if n_train_max and n_full > n_train_max:
        sub = np.random.RandomState(seed).choice(n_full, n_train_max, replace=False)
        X, y = X[sub], y[sub]
    X_va, y_va = (X_f, y_f) if keep_val else (np.zeros((0, X.shape[1])), np.zeros((0,)))
    if val_frac > 0 and not keep_val:
        perm = np.random.RandomState(seed + 1).permutation(len(y))
        n_va = max(int(round(val_frac * len(y))), 20)
        X_va, y_va, X, y = X[perm[:n_va]], y[perm[:n_va]], X[perm[n_va:]], y[perm[n_va:]]
    return {"train": (X, y), "val": (X_va, y_va), "test": (X_te, y_te), "n_full_train": n_full}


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


def pred_grid(npz, n_grid=1001, pad=0.05):
    """A shared response grid for exported predictives: the training + test target range of the split file widened by `pad` of its width."""
    z = np.load(npz)
    tgt = lambda k: z[f"r_{k}"] if f"r_{k}" in z.files else z[f"y_{k}"]  # noqa: E731
    y = np.concatenate([np.asarray(tgt(k), np.float64).reshape(-1) for k in ("tr", "va", "te")])
    lo, hi = float(y.min()), float(y.max())
    return np.linspace(lo - pad * (hi - lo), hi + pad * (hi - lo), n_grid)


def save_pred(path, grid, model, blocks):
    """Export a predictive: blocks = {name: {y, mean, logpdf, pit, crps, cdf (rows x len(grid))}} -> npz with keys <name>_<field>."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arrs = {f"{b}_{k}": np.asarray(v, np.float32 if k == "cdf" else np.float64) for b, d in blocks.items() for k, v in d.items()}
    np.savez(path, grid=np.asarray(grid, np.float64), model=np.asarray(model), **arrs)
