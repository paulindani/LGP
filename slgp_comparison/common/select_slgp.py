"""SLGP hyperparameter search of the comparison: a random --holdout_frac of the TRAINING rows (seed --seed) is held out, the MAP
is fitted on the rest at every grid point (ell_t, ell_x shared by the covariates, sigma2 = multiplier x the package heuristic) and
scored by its exact held-out NLL (common/select_slgp.R); the argmin is the selection. Test rows are never read.

Why held-out NLL and not SLGP's own profile objective: the published grid search minimises -log posterior at the MAP - log prior
over the length scales with sigma2 FIXED by the heuristic, which caps the latent field's range near 5 by design; on sharply
peaked densities that cap dominates (the sinusoid: held-out NLL +0.66 at the heuristic sigma2 vs +0.36 at 10x), and the profile
posterior is degenerate in sigma2 (it decreases without bound as sigma2 -> 0), so sigma2 can only be chosen on held-out data.
Writes --out JSON {selected: {ell, sigma2_mult, holdout_nll}, grid: [...], n_fit, n_hold, seconds}.
Usage: python select_slgp.py --target_npz split.npz --grid_t 0.03,0.05 --grid_x 0.05,0.1 --grid_s2 1,10,100 --out sel.json [SLGP opts]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXP = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_EXP, "vendor"))
from common_data import load_split  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--target_npz", required=True)
p.add_argument("--out", required=True)
p.add_argument("--holdout_frac", type=float, default=0.2)
p.add_argument("--seed", type=int, default=0, help="seed of the fit / held-out split of the training rows")
p.add_argument("--grid_t", default="0.03,0.05,0.075,0.1,0.15")
p.add_argument("--grid_x", default="0.05,0.075,0.1,0.15,0.2")
p.add_argument("--grid_s2", default="1,10,100")
for k, v in (("version", "cran"), ("n_freq", "250"), ("mat_param", "2.5"), ("interp", "nothing"), ("n_discret", "101"),
             ("y_lo", "nan"), ("y_hi", "nan"), ("y_margin", "0.05"), ("slgp_seed", "1")):
    p.add_argument(f"--{k}", default=v)
args = p.parse_args()
t0 = time.time()

X, y = load_split(args.target_npz)["train"]
perm = np.random.RandomState(args.seed).permutation(len(y))
n_hold = int(round(args.holdout_frac * len(y)))
hold, fit = perm[:n_hold], perm[n_hold:]
with tempfile.TemporaryDirectory(prefix="slgp_sel_") as tmp:
    hdr = ",".join(["y"] + [f"x{j + 1}" for j in range(X.shape[1])])
    for name, idx in (("fit", fit), ("hold", hold)):
        np.savetxt(os.path.join(tmp, f"{name}.csv"), np.column_stack([y[idx], X[idx]]), delimiter=",", header=hdr, comments="", fmt="%.17g")
    cmd = [os.path.join(_EXP, "slgp", "slgp_env.sh"), os.path.join(_HERE, "select_slgp.R"), "--dir", tmp]
    for k in ("version", "n_freq", "mat_param", "interp", "n_discret", "y_lo", "y_hi", "y_margin", "grid_t", "grid_x", "grid_s2"):
        cmd += [f"--{k}", str(getattr(args, k))]
    cmd += ["--seed", str(args.slgp_seed)]
    subprocess.run(cmd, check=True)
    rows = list(csv.DictReader(open(os.path.join(tmp, "grid.csv"))))
grid = [{k: (float(v) if v not in ("NA", "") else float("nan")) for k, v in r.items()} for r in rows]
ok = [g for g in grid if np.isfinite(g["holdout_nll"])]
best = min(ok, key=lambda g: g["holdout_nll"])
sel = {"ell": ",".join([f"{best['ell_t']:g}"] + [f"{best['ell_x']:g}"] * X.shape[1]),                # response, then each covariate
       "ell_t": best["ell_t"], "ell_x": best["ell_x"], "sigma2_mult": best["sigma2_mult"], "sigma2": best["sigma2"],
       "holdout_nll": best["holdout_nll"]}
json.dump({"selected": sel, "grid": grid, "n_fit": int(len(fit)), "n_hold": int(n_hold), "seconds": time.time() - t0,
           "n_failed": len(grid) - len(ok), "target_npz": args.target_npz, "settings": vars(args)}, open(args.out, "w"), indent=1)
print(f"selected ell_t {best['ell_t']:g} ell_x {best['ell_x']:g} sigma2 x{best['sigma2_mult']:g} (held-out NLL {best['holdout_nll']:.4f}; "
      f"{len(ok)}/{len(grid)} grid points fitted, {time.time() - t0:.0f} s)")
