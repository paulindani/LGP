"""Covariate-shift scores with the response support taken into account (Appendix I, 'Covariate shift').
The GP's response transform is tabulated on a bounded interval (Appendix E): a test response outside it has zero model density,
and the scorer gives it a finite, boundary-clipped score instead. From the saved per-row scores of the GP and TabPFN-3.5 on the same
test rows this prints, without refitting or rescoring:
  the rows outside the support, their clipped GP scores and TabPFN-3.5 NLLs, and their contribution to the GP's mean score;
  the paired GP minus TabPFN-3.5 NLL difference on all rows (clipped) and on the rows inside the support, with paired bootstrap
  intervals over test rows;
  the PIT-KS statistic with the clipped PIT values and with the exact value 1 above the support.
The support is read from the GP run's log ('[transform] LEARNABLE: ... knots on [lo, hi]').
Usage: python tools/shift_support.py --gp happyAD_gp_rows.npz --tab happyAD_tabpfn35_rows.npz --log happyAD_gp.log [--boot 1000]
"""
import argparse
import re

import numpy as np
from scipy.stats import kstest

p = argparse.ArgumentParser()
p.add_argument("--gp", required=True); p.add_argument("--tab", required=True); p.add_argument("--log", required=True)
p.add_argument("--boot", type=int, default=1000); p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

m = re.search(r"knots on \[([-0-9.eE+]+), ([-0-9.eE+]+)\]", open(args.log).read())
assert m, f"no transform support found in {args.log}"
lo, hi = float(m.group(1)), float(m.group(2))
g, t = np.load(args.gp), np.load(args.tab)
y = np.asarray(g["y"], np.float64)
assert np.allclose(y, t["y_te"], atol=1e-6), "the two files are not on the same test rows in the same order"
gn, tn = -np.asarray(g["logp"], np.float64), np.asarray(t["nll"], np.float64)
out = (y < lo) | (y > hi); ins = ~out; n = len(y); d = gn - tn
rng = np.random.default_rng(args.seed)


def boot(v):
    b = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(args.boot)])
    return v.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975)


print(f"support [{lo:g}, {hi:g}]: {int(out.sum())} of {n} test rows outside")
if out.any():
    print(f"  outside: GP clipped score {gn[out].mean():.2f}, TabPFN-3.5 NLL {tn[out].mean():.2f}; "
          f"contribution to the GP mean score {gn[out].sum() / n:.4f}")
print("  GP - TabPFN-3.5, all rows (clipped):  %+.4f [%+.4f, %+.4f]" % boot(d))
print("  GP - TabPFN-3.5, rows in the support: %+.4f [%+.4f, %+.4f]" % boot(d[ins]))
print(f"  in-support means: GP {gn[ins].mean():.4f}, TabPFN-3.5 {tn[ins].mean():.4f}")
pit = np.asarray(g["pit"], np.float64); exact = pit.copy(); exact[y > hi] = 1.0; exact[y < lo] = 0.0
print(f"  GP PIT-KS: clipped {kstest(pit, 'uniform').statistic:.4f}, exact boundary values {kstest(exact, 'uniform').statistic:.4f}; "
      f"largest change of a PIT value {np.abs(pit - exact).max():.1e}")
