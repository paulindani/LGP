"""Write a Gal-UCI dataset's RAW (z-scored by train) features in the runner's --target_npz format, using the same split rule as
the runners / embed scripts (20% test, seed 0; --no_val = only a token 20-row val set, which the runner's --full_pool pools back).
--split_seed s > 0 draws the split with seed s and adds _seed<s> to the file name.
Usage: python make_raw_npz.py <dataset> [--no_val] [--test_frac 0.2] [--val_frac 0.125] [--split_seed 0]
       ->  <dataset>[_test<f>][_noval|_val<f>][_seed<s>]_raw<D>.npz"""
import argparse
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)                                   # repo root: datasets/uci_data/<name> in, datasets/<name>_....npz out
p = argparse.ArgumentParser(); p.add_argument("dataset"); p.add_argument("--no_val", action="store_true"); p.add_argument("--test_frac", type=float, default=0.2); p.add_argument("--val_frac", type=float, default=0.125, help="val fraction of the non-test rows")
p.add_argument("--split_seed", type=int, default=0, help="seed of the split (0 = the runners' default split)")
args = p.parse_args()
d_ = os.path.join(_ROOT, "datasets", "uci_data", args.dataset)
raw = np.loadtxt(os.path.join(d_, "data.txt"))
fi = np.loadtxt(os.path.join(d_, "index_features.txt")).astype(int); ti = int(np.loadtxt(os.path.join(d_, "index_target.txt")))
Xa, ya = raw[:, fi], raw[:, ti]
rs = np.random.RandomState(args.split_seed)
_fix = os.path.join(d_, "index_test.txt")
if os.path.exists(_fix):
    te = np.loadtxt(_fix).astype(int); rest = rs.permutation(np.setdiff1d(np.arange(Xa.shape[0]), te))
else:
    perm = rs.permutation(Xa.shape[0]); n_te = int(round(args.test_frac * len(perm))); te, rest = perm[:n_te], perm[n_te:]
n_va = 20 if args.no_val else max(int(round(args.val_frac * len(rest))), 20); va, tr = rest[:n_va], rest[n_va:]
mu, sd = Xa[tr].mean(0), Xa[tr].std(0) + 1e-12
_sfx = ("" if args.test_frac == 0.2 else f"_test{args.test_frac:g}") + ("_noval" if args.no_val else ("" if args.val_frac == 0.125 else f"_val{args.val_frac:g}"))
_sfx += f"_seed{args.split_seed}" if args.split_seed else ""
out = os.path.join(_ROOT, "datasets", f"{args.dataset}{_sfx}_raw{Xa.shape[1]}.npz")
np.savez(out, X_tr=(Xa[tr] - mu) / sd, y_tr=ya[tr].astype(np.float64), X_va=(Xa[va] - mu) / sd, y_va=ya[va].astype(np.float64),
         X_te=(Xa[te] - mu) / sd, y_te=ya[te].astype(np.float64))
print(f"{args.dataset}: train {len(tr)}, val {len(va)}, test {len(te)}, D={Xa.shape[1]} -> {out}", flush=True)
