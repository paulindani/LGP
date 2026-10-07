"""Predictive densities at the 3 Bern test stations of the SLGP paper's meteo split, over a histogram of each station's 365 observed
daily means (2019): the paper's SLGP (saved MAP, published length scales), SLGP with station-CV length scales, and our GP, stationary
(seed mixture, runs/meteo/gp/stationary_s*) and full with early stopping (mixture of the 15 runs runs/meteo/gp/full_es_split*_s*). Each model predicts one density per station (the inputs are its coordinates). The NLL key in each panel is the exact per-row
NLL (reported/meteo_rows.npz, written by meteo/compare.py).
Usage: python meteo/plot.py  -> reported/figures/meteo_densities.{png,pdf}
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "common"))
from paths import REPORTED as REP, RUNS  # noqa: E402

R = os.path.join(RUNS, "meteo")
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # categorical slots 1-4, fixed order; line styles as 2nd encoding
INK, MUTED, GRID, BAR = "#0b0b0b", "#52514e", "#e4e3df", "#d3d2cc"
ALT = {"Bern / Zollikofen": 553, "Grimsel Hospiz": 1980, "Meiringen": 589}  # station altitudes (m), data_meteo.txt

rows = np.load(os.path.join(REP, "meteo_rows.npz"), allow_pickle=True)
y, st = rows["y"], rows["station"]
stations = sorted(set(st))
u = np.arange(-30.0, 40.0001, 0.25)                                    # GP density = the slope of the CDF on a uniform 0.25 C grid


def slgp_grid(name):
    g = {}
    for r in csv.DictReader(open(os.path.join(R, name))):
        g.setdefault(r["group"], []).append((float(r["y"]), float(r["density"])))
    return {s: np.array(v).T for s, v in g.items()}


def gp_density(files, cdf_key, grid_key):
    qs = [np.load(f) for f in files]
    out = {}
    for s in stations:
        i = np.flatnonzero(st == s)[0]
        F = np.mean([np.interp(u, q[grid_key], q[cdf_key][i].astype(np.float64), left=0.0, right=1.0) for q in qs], axis=0)
        out[s] = (0.5 * (u[1:] + u[:-1]), np.diff(F) / np.diff(u))
    return out


stat_files = sorted(glob.glob(os.path.join(R, "gp", "stationary_s*_pred.npz")))
es_files = sorted(glob.glob(os.path.join(R, "gp", "full_es_split*_s*_pred.npz")))
models = [("SLGP, paper's model", slgp_grid("density_grid_published_MAP_dev.csv"), "lp_slgp_paper_map", ORANGE, "--"),
          ("SLGP, station-CV length scales", slgp_grid("density_grid_cv_MAP_cran.csv"), "lp_slgp_cv_map", AQUA, ":"),
          (f"LGP, stationary ({len(stat_files)}-seed mixture)", gp_density(stat_files, "test_cdf", "y_grid"), "lp_stationary_mix", BLUE, "-"),
          (f"LGP, full model ({len(es_files)}-run mixture)", gp_density(es_files, "test_cdf", "y_grid"), "lp_full_es_mix", YELLOW, "-.")]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
for ax, s in zip(axs, stations):
    m = st == s
    ax.hist(y[m], bins=np.arange(-20, 32, 2.0), density=True, color=BAR, edgecolor="white", linewidth=0.8, label="observed days (2019)")
    for k, (label, d, lp_key, col, ls) in enumerate(models):
        gy, gd = d[s]
        ax.plot(gy, gd, color=col, ls=ls, lw=1.8, label=label)
        yy = 0.95 - 0.075 * k                                           # the NLL key: a line sample in the series style + ink text
        ax.plot([0.66, 0.73], [yy, yy], color=col, ls=ls, lw=1.8, transform=ax.transAxes, clip_on=False)
        ax.text(0.75, yy, f"NLL {-rows[lp_key][m].mean():.3f}", transform=ax.transAxes, ha="left", va="center", fontsize=7.5, color=INK)
    ax.set_title(f"{s} ({ALT[s]} m)", color=INK, fontsize=10)
    ax.set_xlim(-22, 32)
    ax.set_xlabel("daily mean temperature (°C)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_ylabel("density")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
os.makedirs(os.path.join(REP, "figures"), exist_ok=True)
for ext in ("png", "pdf"):
    f = os.path.join(REP, "figures", f"meteo_densities.{ext}")
    fig.savefig(f, dpi=200, bbox_inches="tight")
print(f"wrote {REP}/figures/meteo_densities.png ({len(stat_files)} stationary seeds, {len(es_files)} full-model runs)")
