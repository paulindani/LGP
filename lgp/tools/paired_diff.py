"""Paired test-NLL differences between two models scored on the same test rows (per-row files: spectral_runner_nystrom.py --save_rows
-> <out>_rows.npz with y, logp; tabpfn_runner.py --save_rows -> y_te, nll; any npz with (y | y_te) and (logp | nll)).
For each pair (one per seed) prints the mean NLL difference A - B (negative favours A) with a paired bootstrap interval over test rows,
then the mean and sample standard deviation of the per-seed differences.
Usage: python tools/paired_diff.py --a gp_seed0_rows.npz gp_seed1_rows.npz --b tabpfn_seed0_rows.npz tabpfn_seed1_rows.npz [--boot 2000]
"""
import argparse

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--a", nargs="+", required=True); p.add_argument("--b", nargs="+", required=True)
p.add_argument("--boot", type=int, default=2000); p.add_argument("--level", type=float, default=0.95); p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
assert len(args.a) == len(args.b), "one B file per A file"


def load(f):
    z = np.load(f)
    y = z["y"] if "y" in z.files else z["y_te"]
    nll = -z["logp"] if "logp" in z.files else z["nll"]
    return np.asarray(y, np.float64).reshape(-1), np.asarray(nll, np.float64).reshape(-1)


rng = np.random.default_rng(args.seed); diffs = []
for fa, fb in zip(args.a, args.b):
    ya, na = load(fa); yb, nb = load(fb)
    assert len(ya) == len(yb) and np.allclose(ya, yb, atol=1e-6), f"{fa} and {fb} are not on the same test rows in the same order"
    d = na - nb; n = len(d)
    boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(args.boot)])
    lo, hi = np.quantile(boot, [(1 - args.level) / 2, (1 + args.level) / 2])
    diffs.append(d.mean())
    print(f"{fa} - {fb}: mean NLL difference {d.mean():+.5f}  {100 * args.level:g}% paired bootstrap [{lo:+.5f}, {hi:+.5f}]  (se {d.std(ddof=1) / np.sqrt(n):.5f}, n {n})")
diffs = np.array(diffs)
if len(diffs) > 1:
    print(f"over {len(diffs)} seeds: mean {diffs.mean():+.5f}, sd {diffs.std(ddof=1):.5f}")
