"""Happy / Teddy split with subset A as the TRAINING set and another subset (default B) as the TEST set, built with exactly the pipeline of
datasets/<name>_test0.1_noval_raw10_mg_logerrcols_soft5.npz (all statistics from the training rows):
  1. the five ML features feat1..feat5 of the Beck et al. 2017 catalogue (mag_r and four colours, normalised by subset A), z-scored by the
     training rows (tools/make_raw_npz.py);
  2. per-coordinate median-gap rescaling (tools/rescale_features_by_median_gap.py);
  3. the per-FEATURE error sds appended as columns (_mg_errcols): the magnitude errors uErr..zErr of the forTemplateBased file (rows matched to the ML
     file by galaxy id AND redshift: Teddy B lists one galaxy with two spectra twice in the ML file and four times in the template file) propagated through the exact linear map magnitudes -> scaled features (fitted on the training rows, as tools/add_input_errors.py):
     sd_ia = sqrt(sum_k M_ka^2 err_ik^2);
  4. log errors, z-scored, median-gap scaled, then every column soft-clipped at 3 -> 5 sd (tools/make_logerr_soft.py).
--check rebuilds the existing A 90/10 split (seed 0) and compares it with datasets/<name>_test0.1_noval_raw10_mg_logerrcols_soft5.npz.

Usage: python tools/make_photoz_ab_split.py --dataset happy --test B   -> datasets/happy_A_test_B_raw10_mg_logerrcols_soft5.npz
       python tools/make_photoz_ab_split.py --dataset teddy --test B   -> datasets/teddy_A_test_B_raw10_mg_logerrcols_soft5.npz
       python tools/make_photoz_ab_split.py --dataset teddy --check
"""
import argparse
import os
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
_PHZ = os.environ.get("PHOTOZ_DIR", os.path.join(os.path.dirname(_ROOT), "data", "photoz_catalogues"))   # git clone https://github.com/COINtoolbox/photoz_catalogues


def load(ds, sub):
    """(features feat1..5, z_spec, magnitudes u..z, error sds uErr..zErr) of <ds> subset <sub>; every ML row is matched to the template row with
    the same galaxy id and redshift (first unused match), and the r magnitudes are checked to agree."""
    cat = os.path.join(_PHZ, ds.capitalize())
    f_ml = os.path.join(cat, f"{ds}_{sub}")
    f_t = os.path.join(cat, "forTemplateBased", f"{ds}T_{sub}" + (".cat" if ds == "teddy" else ""))
    ml, tf = np.loadtxt(f_ml, comments="#"), np.loadtxt(f_t, comments="#")
    ids_m = np.loadtxt(f_ml, comments="#", usecols=0, dtype=np.int64)
    ids_t = np.loadtxt(f_t, comments="#", usecols=0, dtype=np.int64)
    if len(ids_m) == len(ids_t) and np.array_equal(ids_m, ids_t):
        rows = np.arange(len(ids_m))
    else:
        pos = {}
        for j, i_ in enumerate(ids_t):
            pos.setdefault(int(i_), []).append(j)
        used, rows = set(), np.empty(len(ids_m), np.int64)
        for i, i_ in enumerate(ids_m):
            j = next(j for j in pos[int(i_)] if j not in used and abs(tf[j, 11] - ml[i, 6]) < 1e-5)
            used.add(j); rows[i] = j
        print(f"[{ds} {sub}] {len(ids_m)} ML rows matched by (id, redshift) to {len(ids_t)} template rows ({len(ids_t) - len(ids_m)} template rows unused)", flush=True)
    tf = tf[rows]
    assert np.allclose(ml[:, 6], tf[:, 11], atol=1e-5) and np.allclose(ml[:, 1], tf[:, 3], atol=1e-5), f"{f_ml} and {f_t}: redshift / r magnitude mismatch"
    return ml[:, 7:12], ml[:, 6], tf[:, 1:6], tf[:, 6:11]


def build(Xtr, ytr, Mtr, Etr, Xva, yva, Eva, Xte, yte, Ete, out):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12                                              # 1. z-score by the training rows
    raw = out.replace("_mg_logerrcols_soft5.npz", ".npz")
    np.savez(raw, X_tr=(Xtr - mu) / sd, y_tr=ytr, X_va=(Xva - mu) / sd, y_va=yva, X_te=(Xte - mu) / sd, y_te=yte)
    mg = raw.replace(".npz", "_mg.npz")
    subprocess.run([sys.executable, os.path.join(_HERE, "rescale_features_by_median_gap.py"), raw, mg], check=True)   # 2.
    z = np.load(mg)
    A = np.concatenate([Mtr, np.ones((len(Mtr), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(A, z["X_tr"], rcond=None); Mm = coef[:-1]                     # scaled features = magnitudes @ Mm + b
    r2 = 1.0 - (z["X_tr"] - A @ coef).var(0) / z["X_tr"].var(0)
    assert np.all(r2 > 0.999999), f"features are not a linear map of the magnitudes (R^2 {r2})"
    Etr, Eva, Ete = (np.sqrt(np.einsum("ka,ik->ia", Mm ** 2, E ** 2)) for E in (Etr, Eva, Ete))   # per-feature error sds
    ec = raw.replace(".npz", "_mg_errcols.npz")
    np.savez(ec, X_tr=np.concatenate([z["X_tr"], Etr], 1), y_tr=ytr, X_va=np.concatenate([z["X_va"], Eva], 1), y_va=yva,
             X_te=np.concatenate([z["X_te"], Ete], 1), y_te=yte)                          # 3.
    subprocess.run([sys.executable, os.path.join(_HERE, "make_logerr_soft.py"), "--inp", ec, "--out", out], check=True)   # 4.
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="happy", choices=["happy", "teddy"])
    p.add_argument("--test", default="B", choices=["B", "C", "D"])
    p.add_argument("--check", action="store_true", help="rebuild the existing Happy A 90/10 split and compare")
    a = p.parse_args()
    ds = a.dataset
    XA, yA, MA, EA = load(ds, "A")
    if a.check:
        n = len(yA); perm = np.random.RandomState(0).permutation(n); n_te = int(round(0.1 * n))          # the make_raw_npz.py split
        te, rest = perm[:n_te], perm[n_te:]; va, tr = rest[:20], rest[20:]
        out = build(XA[tr], yA[tr], MA[tr], EA[tr], XA[va], yA[va], EA[va], XA[te], yA[te], EA[te], os.path.join(_ROOT, "datasets", f"{ds}check_raw10_mg_logerrcols_soft5.npz"))
        ref, new = np.load(os.path.join(_ROOT, "datasets", f"{ds}_test0.1_noval_raw10_mg_logerrcols_soft5.npz")), np.load(out)
        for k in ("X_tr", "y_tr", "X_va", "X_te", "y_te"):
            print(f"[check] {k}: shape {new[k].shape} vs {ref[k].shape}, max |difference| {np.abs(new[k] - ref[k]).max():.3e}", flush=True)
        return
    XB, yB, _, EB = load(ds, a.test)
    out = os.path.join(_ROOT, "datasets", f"{ds}_A_test_{a.test}_raw10_mg_logerrcols_soft5.npz")
    build(XA, yA, MA, EA, XA[:0], yA[:0], EA[:0], XB, yB, EB, out)
    z = np.load(out)
    print(f"[{ds} A -> {a.test}] training rows {len(z['y_tr'])}, test rows {len(z['y_te'])}, D {z['X_tr'].shape[1]} -> {out}", flush=True)


if __name__ == "__main__":
    main()
