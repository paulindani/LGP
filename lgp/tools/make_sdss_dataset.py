"""SDSS DR18 photometric-redshift dataset of Izbicki & Rodrigues' benchmark ("Benchmarking Tabular Foundation Models for CDE in
Regression", case study, Sec. 6), taken from the authors' repository (rizbicki/tabDensityComparisons, datasets/sdss_galaxies.csv:
objid, u, g, r, i, z, err_u..err_z, redshift; 500,000 galaxies).  Their loader uses the FIVE ugriz magnitudes as covariates and the
spectroscopic redshift as target, keeping rows with finite values -- reproduced here and written in the Gal-UCI layout
uci_data/sdss/{data.txt, index_features.txt, index_target.txt} (split left to the loaders: seed 0, --test_frac, --val_frac).
--with_errors additionally keeps the five magnitude errors as features (uci_data/sdss_err/).
Usage: python make_sdss_dataset.py [--csv path] [--with_errors]   (downloads the CSV, 64 MB, if absent)"""
import argparse
import os
import urllib.request

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
URL = "https://raw.githubusercontent.com/rizbicki/tabDensityComparisons/master/datasets/sdss_galaxies.csv"
p = argparse.ArgumentParser(); p.add_argument("--csv", default=os.path.join(_ROOT, "datasets", "uci_data", "sdss", "sdss_galaxies.csv")); p.add_argument("--with_errors", action="store_true")
args = p.parse_args()
os.makedirs(os.path.dirname(args.csv), exist_ok=True)
if not os.path.exists(args.csv):
    print(f"downloading {URL} ...", flush=True); urllib.request.urlretrieve(URL, args.csv)
data = np.genfromtxt(args.csv, delimiter=",", skip_header=2, dtype=float)          # row 0 = "#Table1", row 1 = header
assert data.ndim == 2 and data.shape[1] == 12, data.shape
X = data[:, 1:11] if args.with_errors else data[:, 1:6]
z = data[:, 11]
keep = np.isfinite(X).all(axis=1) & np.isfinite(z)
X, z = X[keep], z[keep]
name = "sdss_err" if args.with_errors else "sdss"
d_ = os.path.join(_ROOT, "datasets", "uci_data", name); os.makedirs(d_, exist_ok=True)
np.savetxt(os.path.join(d_, "data.txt"), np.concatenate([X, z[:, None]], 1), fmt="%.7g")
np.savetxt(os.path.join(d_, "index_features.txt"), np.arange(X.shape[1]), fmt="%d")
np.savetxt(os.path.join(d_, "index_target.txt"), [X.shape[1]], fmt="%d")
print(f"{name}: {X.shape[0]} rows kept of {data.shape[0]} ({int((~keep).sum())} dropped), {X.shape[1]} features "
      f"{'ugriz + errors' if args.with_errors else 'ugriz'}; redshift mean {z.mean():.4f} sd {z.std():.4f} min {z.min():.4f} max {z.max():.4f}, "
      f"quantiles 1/50/99% {np.quantile(z, [0.01, 0.5, 0.99]).round(4).tolist()}; magnitude ranges {[(round(float(a),2), round(float(b),2)) for a, b in zip(X[:, :5].min(0), X[:, :5].max(0))]}", flush=True)
