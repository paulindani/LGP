"""Station splits for our full model with early stopping on the meteo data (the "early stopping on 3 held-out stations" rows of the
appendix). Every split tests on the 3 Bern stations, as the paper does; split k (k = 0..4) holds out its own 3 of the 26 training
stations as validation rows (the k-th group of 3 in a seed-0 permutation of the sorted station names, so the five groups are
disjoint) and trains on the other 23. Features are z-scored by the training block (mean and population sd), then median-gap
rescaled by ../lgp/tools/rescale_features_by_median_gap.py, as for the paper's
benchmarks. These are exactly the split files of the runs reported (made then by the benchmark harness of the project branch
`benchmark`: dataset `meteo`, split scheme `meteo_bern`).
Writes runs/data/meteo/split<k>.npz and split<k>_mg.npz (X_tr, y_tr, X_va, y_va, X_te, y_te, st_tr, st_va, st_te). Needs
meteo/fetch_data.sh first. Usage: python meteo/make_es_splits.py
"""
import csv
import os
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "common"))
from paths import REPO_ROOT, RUNS  # noqa: E402

N_SPLITS, N_VAL_STATIONS, SEED = 5, 3, 0
rows = list(csv.DictReader(open(os.path.join(_HERE, "data", "data_meteo.txt"), encoding="latin1")))
cols = [np.array([float(r[c]) for r in rows]) for c in ("Latitude", "Longitude", "Station.height.m..a..sea.level")]
y = np.array([float(r["tre200d0"]) for r in rows])
st = np.array([r["Station"] for r in rows])
test = np.array([r["Canton"] == "BE" for r in rows])
train_st = np.array(sorted(set(st[~test])))
perm = train_st[np.random.RandomState(SEED).permutation(len(train_st))]
out_dir = os.path.join(RUNS, "data", "meteo")
os.makedirs(out_dir, exist_ok=True)
for k in range(N_SPLITS):
    val = np.isin(st, perm[k * N_VAL_STATIONS:(k + 1) * N_VAL_STATIONS])
    tr = ~test & ~val
    # the harness's operations, in its order (bench/loader.py): the summation order of nanmean / nanstd follows the array
    # layout, so this reproduces the split files of the reported runs bit for bit (a plain X.mean(0) differs by ~1e-11)
    Z = np.column_stack(cols)
    sc = np.ones(Z.shape[1], bool)
    mean, sd = np.nanmean(Z[tr][:, sc], axis=0), np.nanstd(Z[tr][:, sc], axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
    Z[:, sc] = (Z[:, sc] - mean) / sd
    out = os.path.join(out_dir, f"split{k}.npz")
    np.savez(out, X_tr=Z[tr], y_tr=y[tr], X_va=Z[val], y_va=y[val], X_te=Z[test], y_te=y[test], st_tr=st[tr], st_va=st[val], st_te=st[test])
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, "tools", "rescale_features_by_median_gap.py"), out, out.replace(".npz", "_mg.npz")],
                   check=True, stdout=subprocess.DEVNULL)
    print(f"split {k}: val stations {sorted(perm[k * N_VAL_STATIONS:(k + 1) * N_VAL_STATIONS])}; train {int(tr.sum())}, val {int(val.sum())}, "
          f"test {int(test.sum())} rows -> {out.replace('.npz', '_mg.npz')}")
