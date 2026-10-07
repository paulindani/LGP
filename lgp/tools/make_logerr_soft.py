"""Log-scale error columns + soft clipping, the input preparation of the Happy Gibbs record (datasets/happy_test0.1_noval_raw10_mg_logerrcols_soft5.npz).

From a *_mg_errcols split (value columns already median-gap scaled, then the raw error sds):
  1. every error column -> log -> z-score (train stats) -> times its median-gap scale (the |difference of the median u = F_KDE(y) between the rows above and
     below the column's median|, KDE bandwidth factor 0.5, the rule of tools/rescale_features_by_median_gap.py);
  2. every column (values and log errors) SOFT-CLIPPED in its own train+val sd units: identity for |z| <= 3, then 3 + 2 tanh((|z| - 3) / 2) (C1 at 3,
     saturates at 5 sd), so the far halos (failed photometry) stop dominating the kernel distances.

Usage: python tools/make_logerr_soft.py --inp datasets/<name>_mg_errcols.npz --out datasets/<name>_mg_logerrcols_soft5.npz [--n_val_cols 5]
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(_HERE))
from data.target_transform import KDETransform  # noqa: E402


def softclip(Z, a=3.0, c=5.0):
    A = np.abs(Z)
    return np.where(A <= a, Z, np.sign(Z) * (a + (c - a) * np.tanh((A - a) / (c - a))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inp", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n_val_cols", type=int, default=5, help="number of leading VALUE columns; the rest are error sds")
    p.add_argument("--clip_a", type=float, default=3.0); p.add_argument("--clip_c", type=float, default=5.0)
    a = p.parse_args()
    z = np.load(a.inp); nv = a.n_val_cols
    out = {k: z[k].copy() for k in z.files}
    Xtr, y = z["X_tr"], z["y_tr"].reshape(-1)
    assert np.all(Xtr[:, nv:] > 0), "error columns must be positive sds"
    L = np.log(Xtr[:, nv:]); mu, sd = L.mean(0), L.std(0)
    u = np.asarray(KDETransform(bandwidth_factor=0.5).fit(y).transform(y)).reshape(-1)
    F = (L - mu) / sd
    s = np.array([abs(np.median(u[F[:, j] > np.median(F[:, j])]) - np.median(u[~(F[:, j] > np.median(F[:, j]))])) for j in range(F.shape[1])])
    for k in ("X_tr", "X_va", "X_te"):
        X = z[k].copy(); X[:, nv:] = (np.log(X[:, nv:]) - mu) / sd * s; out[k] = X
    print(f"log-error columns: median-gap scales {np.round(s, 4).tolist()}", flush=True)
    Xp = np.concatenate([out["X_tr"], out["X_va"]]); m, sdc = Xp.mean(0), Xp.std(0)
    Z0 = {k: (out[k] - m) / sdc for k in ("X_tr", "X_va", "X_te")}
    for k in ("X_tr", "X_va", "X_te"):
        out[k] = m + sdc * softclip(Z0[k], a.clip_a, a.clip_c)
    for k in ("X_tr", "X_te"):
        print(f"{k}: max |z| before {np.round(np.abs(Z0[k]).max(0), 1).tolist()}; rows with any column beyond {a.clip_a:g} sd "
              f"{int((np.abs(Z0[k]) > a.clip_a).any(1).sum())} of {len(Z0[k])}", flush=True)
    np.savez(a.out, **out)
    Xn = np.concatenate([out["X_tr"], out["X_va"]])
    print(f"saved {a.out}; per-column sd {np.round(Xn.std(0), 4).tolist()}; sqrt(sum var) {np.sqrt(Xn.var(0).sum()):.4f}", flush=True)


if __name__ == "__main__":
    main()
