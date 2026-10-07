"""Happy A -> B scaling splits of the comparison, from the paper's soft5 split <REPO_ROOT>/datasets/happy_A_test_B_raw10_mg_logerrcols_soft5.npz
(../lgp/datasets; built by tools/make_photoz_ab_split.py)
(train = Happy A, 74,950 galaxies; test = Happy B, 74,900; 10 inputs: one magnitude, four colours, their five log error sds, prepared
once from all of sample A, so no subset sees test statistics).
  training rows  nested subsets of A: the first n rows of RandomState(0).permutation(74,950), n = 1k, 5k, 10k, 25k, 74,950
  test rows      happy_n<n>.npz: all of B (our GP); happy_n<n>_t10k.npz: a fixed 10,000-row subset of B, RandomState(1), sorted
                 (SLGP: its exact scorer costs a 1401-point density per distinct test input); te_index maps it into B, so our
                 GP's per-row scores on B are compared on exactly these rows
Writes runs/data/happy/; prints the SLGP response support rule [0, 1.1 x max redshift of A].
Usage: python redshift/make_subsets.py [--src path/to/happy_A_test_B_raw10_mg_logerrcols_soft5.npz]   (default: under REPO_ROOT)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
from paths import REPO_ROOT, RUNS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--src", default=os.path.join(REPO_ROOT, "datasets", "happy_A_test_B_raw10_mg_logerrcols_soft5.npz"))
args = p.parse_args()
SRC = args.src
OUT = os.path.join(RUNS, "data", "happy")
SIZES = (1000, 5000, 10000, 25000, 74950)

z = np.load(SRC)
X_tr, y_tr, X_te, y_te = z["X_tr"], z["y_tr"], z["X_te"], z["y_te"]
perm = np.random.RandomState(0).permutation(len(y_tr))
te_index = np.sort(np.random.RandomState(1).choice(len(y_te), 10000, replace=False))
os.makedirs(OUT, exist_ok=True)
empty = dict(X_va=np.zeros((0, X_tr.shape[1])), y_va=np.zeros(0))
for n in SIZES:
    tr = np.sort(perm[:n])
    np.savez(os.path.join(OUT, f"happy_n{n}.npz"), X_tr=X_tr[tr], y_tr=y_tr[tr], X_te=X_te, y_te=y_te, train_index=tr, **empty)
    np.savez(os.path.join(OUT, f"happy_n{n}_t10k.npz"), X_tr=X_tr[tr], y_tr=y_tr[tr], X_te=X_te[te_index], y_te=y_te[te_index],
             train_index=tr, te_index=te_index, **empty)
    print(f"n={n}: train {len(tr)}, test {len(y_te)} (all of B) / 10,000 (subset)")
print(f"SLGP response support [0, {1.1 * y_tr.max():.4f}] (1.1 x the largest redshift of sample A, {y_tr.max():.4f}); "
      f"B rows above it: {int((y_te > 1.1 * y_tr.max()).sum())}")
