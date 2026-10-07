"""Conditional calibration from per-row test scores: PIT Kolmogorov-Smirnov distance, coverage of the central 90% interval (PIT in
[0.05, 0.95]) and mean PIT within quantile bins of a covariate column of the split file or of the predicted median.
Rows: spectral_runner_nystrom.py / tabpfn_runner.py --save_rows (keys pit, median, and y or y_te).
Usage: python tools/conditional_calibration.py --rows run_rows.npz --split datasets/<split>.npz [--by col0 | --by median] [--bins 10]
"""
import argparse

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--rows", required=True); p.add_argument("--split", default="")
p.add_argument("--by", default="col0", help="colK = covariate column K of the split's X_te; median = predicted median")
p.add_argument("--bins", type=int, default=10)
a = p.parse_args()
r = np.load(a.rows); pit = np.clip(np.asarray(r["pit"], np.float64), 0.0, 1.0); n = len(pit)
if a.by == "median":
    v = np.asarray(r["median"], np.float64)
else:
    X = np.load(a.split)["X_te"]; assert len(X) == n, "split and rows differ in length"
    v = np.asarray(X[:, int(a.by[3:])], np.float64)


def ks(u):
    u = np.sort(u); m = len(u)
    return float(np.max(np.maximum(np.arange(1, m + 1) / m - u, u - np.arange(m) / m)))


edges = np.quantile(v, np.linspace(0, 1, a.bins + 1)); idx = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, a.bins - 1)
print(f"{a.rows}: {n} rows, overall PIT-KS {ks(pit):.4f}, 90% coverage {np.mean((pit >= 0.05) & (pit <= 0.95)):.4f}; bins of {a.by}")
print(f"{'bin':>4s} {'from':>9s} {'to':>9s} {'n':>7s} {'PIT-KS':>7s} {'cov90':>6s} {'meanPIT':>7s}")
for b in range(a.bins):
    u = pit[idx == b]
    print(f"{b:4d} {edges[b]:9.4f} {edges[b + 1]:9.4f} {len(u):7d} {ks(u):7.4f} {np.mean((u >= 0.05) & (u <= 0.95)):6.3f} {u.mean():7.3f}")
