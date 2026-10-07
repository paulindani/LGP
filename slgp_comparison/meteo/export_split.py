"""The published meteo split (arXiv 2110.02876, Section 4.3) as GP split files: train = the 26 stations outside canton Bern, test =
the 3 Bern stations; x = (Latitude, Longitude, Altitude) z-scored by the training rows, y = daily mean temperature tre200d0 (deg C).
The val arrays are empty; st_tr / st_te hold the station names. Writes runs/data/meteo/meteo_bern_raw3.npz (the stationary GP) and,
with ../lgp/tools/rescale_features_by_median_gap.py, its median-gap copy
meteo_bern_raw3_mg.npz (the full model without early stopping). Needs meteo/fetch_data.sh first.
Usage: python meteo/export_split.py
"""
import csv
import os
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "common"))
from paths import REPO_ROOT, RUNS  # noqa: E402

rows = list(csv.DictReader(open(os.path.join(_HERE, "data", "data_meteo.txt"), encoding="latin1")))
X = np.array([[float(r["Latitude"]), float(r["Longitude"]), float(r["Station.height.m..a..sea.level"])] for r in rows])
y = np.array([float(r["tre200d0"]) for r in rows])
st = np.array([r["Station"] for r in rows])
te = np.array([r["Canton"] == "BE" for r in rows])
mu, sd = X[~te].mean(0), X[~te].std(0)
z = lambda a: (a - mu) / sd  # noqa: E731
os.makedirs(os.path.join(RUNS, "data", "meteo"), exist_ok=True)
out = os.path.join(RUNS, "data", "meteo", "meteo_bern_raw3.npz")
np.savez(out, X_tr=z(X[~te]), y_tr=y[~te], X_va=np.zeros((0, 3)), y_va=np.zeros(0), X_te=z(X[te]), y_te=y[te], st_tr=st[~te], st_te=st[te])
print(f"meteo: train {int((~te).sum())} rows / {len(set(st[~te]))} stations, test {int(te.sum())} rows / {sorted(set(st[te]))} -> {out}")
subprocess.run([sys.executable, os.path.join(REPO_ROOT, "tools", "rescale_features_by_median_gap.py"), out, out.replace(".npz", "_mg.npz")],
               check=True)
