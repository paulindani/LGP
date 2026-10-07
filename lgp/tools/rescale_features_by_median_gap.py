"""Supervised per-coordinate rescaling of a feature file (runner --target_npz format), as requested 2026-09-12:
for every feature coordinate j, split the TRAINING rows into x_ij below / above the median of x_j, take the median of the
KDE-CDF-transformed target u = F_KDE(y) (the runner's KDETransform, bandwidth_factor 0.5, fitted on the training y) in each
half, and multiply coordinate j (train, val, test) by s_j = |median(u | x_j above) - median(u | x_j below)|.  Uninformative
coordinates shrink towards 0, so an isotropic-ish ARD init already reflects marginal relevance.
Usage: python rescale_features_by_median_gap.py <in.npz> <out.npz> [--d_raw 0 (leading raw columns left untouched)] [--floor 0]
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(_HERE))   # repo root on the path (data.target_transform)
from data.target_transform import KDETransform  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("inp"); p.add_argument("out")
p.add_argument("--d_raw", type=int, default=0, help="number of leading raw-x columns to leave untouched")
p.add_argument("--floor", type=float, default=0.0, help="lower bound on s_j (0 = none; a coordinate with s_j = 0 becomes constant)")
args = p.parse_args()

z = np.load(args.inp)
X_tr, y_tr = z["X_tr"], z["y_tr"].reshape(-1)
u = KDETransform(bandwidth_factor=0.5).fit(y_tr).transform(y_tr)                       # the runner's target transform, same fit rule
F = X_tr[:, args.d_raw:]
med = np.median(F, axis=0)
s = np.zeros(F.shape[1])
for j in range(F.shape[1]):
    hi = F[:, j] > med[j]
    if hi.sum() == 0 or (~hi).sum() == 0:                                             # constant coordinate
        s[j] = 0.0
        continue
    s[j] = abs(np.median(u[hi]) - np.median(u[~hi]))
s = np.maximum(s, args.floor)
scale = np.concatenate([np.ones(args.d_raw), s])
out = {k: (z[k] * scale if k.startswith("X_") else z[k]) for k in z.files}
np.savez(args.out, **out)
q = np.quantile(s, [0, 0.1, 0.5, 0.9, 1.0])
print(f"{os.path.basename(args.inp)} -> {os.path.basename(args.out)}: {F.shape[1]} coords rescaled on {len(y_tr)} training rows; "
      f"s_j quantiles (0/10/50/90/100%) {np.round(q, 4).tolist()}; {int((s == 0).sum())} zero, {int((s < 0.01).sum())} below 0.01, {int((s > 0.1).sum())} above 0.1; "
      f"top-5 s_j {np.round(np.sort(s)[-5:][::-1], 4).tolist()}; sqrt(sum var) of rescaled features: before {np.sqrt(F.var(0).sum()):.4g} after {np.sqrt((F * s).var(0).sum()):.4g}", flush=True)
