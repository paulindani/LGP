"""Mean and sample standard deviation over seeds of the results written by scripts/run_seeds.sh (results/seeds/<ds>_<model>_seed<s>.json).
Usage: python tools/summarize_seeds.py [results/seeds]  (prints one row per dataset x model; --csv out.csv also writes the table)
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("dir", nargs="?", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "seeds"))
p.add_argument("--csv", default="")
a = p.parse_args()
METRICS = ["nll", "rmse", "crps", "cde", "pit_ks", "pz_nmad", "pz_outlier"]
groups = defaultdict(dict)
for f in sorted(glob.glob(os.path.join(a.dir, "*_seed*.json"))):
    m = re.match(r"(.+)_(gp|tabpfn35|tabicl2|flow|crps)_seed(\d+)\.json$", os.path.basename(f))
    if not m:
        continue
    r = json.load(open(f))
    if "nll" in r:
        groups[(m.group(1), m.group(2))][int(m.group(3))] = r
ORDER = ["sinus400", "sinus2000", "sinus10000", "happyAB", "teddyAB", "sdss", "desi"]
rows = []
print(f"{'dataset':11s} {'model':9s} {'seeds':9s} " + " ".join(f"{k:>19s}" for k in METRICS))
for (ds, mo) in sorted(groups, key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else 99, k[1])):
    rs = groups[(ds, mo)]; seeds = sorted(rs)
    cells, row = [], {"dataset": ds, "model": mo, "seeds": " ".join(map(str, seeds))}
    for k in METRICS:
        v = np.array([rs[s][k] for s in seeds], np.float64)
        mu, sd = v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))
        row[k], row[k + "_sd"] = mu, sd
        cells.append(f"{mu:+.4f} +- {sd:.4f}" if k in ("nll", "cde") else f"{mu:.5f} +- {sd:.5f}")
    rows.append(row)
    print(f"{ds:11s} {mo:9s} {row['seeds']:9s} " + " ".join(f"{c:>19s}" for c in cells))
if a.csv:
    import csv
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
