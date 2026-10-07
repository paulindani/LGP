"""Which objective produced the published length-scale grid (data/resultsMeteo.RData, re-evaluated by grid_objective.R)?
Prints, for every candidate objective, its rank correlation with the published values and its argmin, plus the test-station NLL
at each argmin. Usage: python meteo/analyze_grid.py [--version dev]"""
import argparse
import glob
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

p = argparse.ArgumentParser()
p.add_argument("--version", default="dev")
args = p.parse_args()
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "meteo")
files = sorted(glob.glob(os.path.join(R, f"grid_{args.version}_*.csv")))
tab = np.concatenate([np.genfromtxt(f, delimiter=",", names=True) for f in files])
tab = tab[np.argsort(tab["row"])]
assert len(tab) == 1100 and len(np.unique(tab["row"])) == 1100, f"{len(tab)} rows from {files}"
ell = lambda r: "/".join(f"{r[k]:g}" for k in ("l_t", "l_lat", "l_long", "l_alt"))  # noqa: E731
cands = {"A: test NLL sum - log prior (vignette code)": tab["A"],
         "B: -train log posterior - log prior": tab["B"],
         "B + log prior: -train log posterior": tab["B"] + tab["log_prior"],
         "exact test NLL (mean, deg C)": tab["nll_te"],
         "exact train NLL (mean, deg C)": tab["nll_tr"]}
pub = tab["published"]
i_pub = int(np.argmin(pub))
print(f"published argmin: row {int(tab['row'][i_pub])} ell {ell(tab[i_pub])} value {pub[i_pub]:.3f}  (test NLL there {tab['nll_te'][i_pub]:.4f})")
for name, v in cands.items():
    i = int(np.argmin(v))
    print(f"  {name:48s} Spearman {spearmanr(pub, v)[0]:+.4f}  Pearson {pearsonr(pub, v)[0]:+.4f}  argmin row {int(tab['row'][i]):4d} "
          f"ell {ell(tab[i]):22s} test NLL there {tab['nll_te'][i]:.4f}  rank of published argmin {int(np.sum(v < v[i_pub])) + 1}")
d = pub - tab["B"]
print(f"published - B: mean {d.mean():+.1f}, sd {d.std():.1f}, range [{d.min():+.1f}, {d.max():+.1f}]")
