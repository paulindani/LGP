"""Add per-object INPUT-ERROR COVARIANCES to a split file (for spectral_runner.py --input_cov).

The photometric catalogues report a magnitude error per band; the runner's features are a fixed linear map of the magnitudes (Happy /
Teddy: mag_r and four colours, standardised; SDSS: the magnitudes themselves; then z-scoring by the training rows and the median-gap
rescaling, all linear). This tool recovers that linear map M (features = magnitudes @ M + b, fitted by least squares on the training rows
and checked to be exact), propagates the per-object magnitude errors to the feature space, C_i = M^T diag(err_i^2) M, and writes the split
file again with C_tr / C_va / C_te (n x D x D, float64) next to the original arrays. The runner appends the D^2 covariance entries to
its input rows and damps every random Fourier feature by exp(-c/2 w^T C_i w) (the expected feature under x ~ N(w_i, C_i)).

The rows of the catalogue file must be in the order of datasets/uci_data/<name>/data.txt (true for the Beck et al. template-fitting files
happyT_A / teddyT_A.cat, whose galaxies are in the order of happy_A / teddy_A, and for the SDSS CSV); the split (seed 0, --test_frac 0.1,
token 20-row val set) is re-derived exactly as tools/make_raw_npz.py does it and verified against the targets stored in the split file.

Usage:
  python tools/add_input_errors.py happy datasets/happy_test0.1_noval_raw5_mg.npz ../photoz_catalogues/Happy/forTemplateBased/happyT_A \
      --mag_cols 1,2,3,4,5 --err_cols 6,7,8,9,10 --z_col 11 --out datasets/happy_test0.1_noval_raw5_mg_err.npz
  python tools/add_input_errors.py sdss datasets/sdss_test0.1_noval_raw5_mg.npz datasets/uci_data/sdss/sdss_galaxies.csv --delimiter , --skiprows 2
"""
import argparse
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
p = argparse.ArgumentParser()
p.add_argument("dataset"); p.add_argument("npz"); p.add_argument("catalogue", help="text catalogue with magnitudes and errors, rows in data.txt order")
p.add_argument("--mag_cols", default="1,2,3,4,5"); p.add_argument("--err_cols", default="6,7,8,9,10")
p.add_argument("--z_col", type=int, default=11, help="redshift column of the catalogue (checked against data.txt's target)")
p.add_argument("--test_frac", type=float, default=0.1)
p.add_argument("--split_seed", type=int, default=0, help="seed of the split (make_raw_npz.py --split_seed)")
p.add_argument("--delimiter", default=None, help="catalogue delimiter (default whitespace; ',' for the SDSS CSV)"); p.add_argument("--skiprows", type=int, default=0, help="header rows to skip (2 for the SDSS CSV)")
p.add_argument("--out", default="")
args = p.parse_args()

d_ = os.path.join(_ROOT, "datasets", "uci_data", args.dataset)
raw = np.loadtxt(os.path.join(d_, "data.txt")); ti = int(np.loadtxt(os.path.join(d_, "index_target.txt")))
cat = np.loadtxt(args.catalogue, comments="#", delimiter=args.delimiter, skiprows=args.skiprows)
mc = [int(c) for c in args.mag_cols.split(",")]; ec = [int(c) for c in args.err_cols.split(",")]
assert cat.shape[0] == raw.shape[0], f"catalogue has {cat.shape[0]} rows, data.txt {raw.shape[0]}"
assert np.allclose(cat[:, args.z_col], raw[:, ti], atol=1e-5), "catalogue redshifts do not match data.txt: row order differs"
mags, errs = cat[:, mc], cat[:, ec]
n = raw.shape[0]
rs = np.random.RandomState(args.split_seed); perm = rs.permutation(n); n_te = int(round(args.test_frac * n))        # the make_raw_npz.py split
te, rest = perm[:n_te], perm[n_te:]; va, tr = rest[:20], rest[20:]
z = np.load(args.npz)
for k, idx in (("tr", tr), ("va", va), ("te", te)):
    assert np.allclose(z[f"y_{k}"].reshape(-1), raw[idx, ti], atol=1e-6), f"split mismatch on {k}: the npz was not made with this rule"
X_tr = np.asarray(z["X_tr"], np.float64); D = X_tr.shape[1]
A = np.concatenate([mags[tr], np.ones((len(tr), 1))], axis=1)
coef, *_ = np.linalg.lstsq(A, X_tr, rcond=None); M, b = coef[:-1], coef[-1]                             # features = mags @ M + b
resid = X_tr - (mags[tr] @ M + b)
r2 = 1.0 - resid.var(0) / X_tr.var(0)
assert np.all(r2 > 0.999999), f"the features are not a linear map of the magnitudes (R^2 {r2})"
out = {k: z[k] for k in z.files}
for k, idx in (("tr", tr), ("va", va), ("te", te)):
    out[f"C_{k}"] = np.einsum("ka,ik,kb->iab", M, errs[idx] ** 2, M)                                     # (n, D, D) feature-space covariances
out["err_map"] = M
path = args.out or args.npz.replace(".npz", "_err.npz")
np.savez(path, **out)
sd_feat = X_tr.std(0); sd_err = np.sqrt(np.einsum("iaa->ia", out["C_tr"]))
print(f"{args.dataset}: {n} rows, split {len(tr)}/{len(va)}/{len(te)} verified; linear map magnitudes -> features exact (min R^2 {r2.min():.8f}); "
      f"per-feature error sd / feature sd: median {np.round(np.median(sd_err, 0) / sd_feat, 3).tolist()}, 90% {np.round(np.quantile(sd_err, 0.9, axis=0) / sd_feat, 3).tolist()}; "
      f"-> {path}", flush=True)
