"""Swiss temperatures (the SLGP paper's meteo application, arXiv 2110.02876 Section 4.3): SLGP vs our GP on the 3 Bern test stations
(1,095 daily means, deg C); train = the 26 stations outside canton Bern (9,490 rows, 26 distinct inputs).

Models (every one scored on the same 1,095 rows, per-row log densities in deg C):
  SLGP      the paper's saved MAP and NUTS models (its package build, published length scales; reproduce_published.R) and the
            station-CV length scales (2.0.0, MAP and NUTS; clean_select.R): log density from their exact density grids
            (0.05 deg C spacing, every target is a node), PIT / CRPS / RMSE from their JSON
  ours      stationary (run_gp.sh stationary, seeds 0-4, all 26 stations); full model with early stopping on held-out stations
            (run_gp.sh full_es, splits 0-4 x seeds 0-2); full model without early stopping (run_gp.sh full_noes, seed 0): the
            runner's --pred_out exports in runs/meteo/gp/. Several runs -> mean +- sd over the runs and their equal-weight mixture
            (common/metrics.py mixture)
Paired: per-row NLL(model) - NLL(SLGP, paper's MAP) and - NLL(SLGP, station-CV MAP), ISO-week block bootstrap (the 3 stations' days of a week form a block:
daily temperatures are autocorrelated), overall and per station.
Writes reported/meteo_summary.json (metrics, per-station NLL, paired differences, costs), reported/meteo_rows.npz (per-row log
density of every model) and reported/meteo_table.tex (LaTeX table rows).
Usage: python meteo/compare.py [--boot 4000]
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "common"))
from metrics import mixture, score  # noqa: E402
from paths import REPORTED as REP, RUNS  # noqa: E402

R = os.path.join(RUNS, "meteo")
KEYS = ("nll", "crps", "rmse", "pit_ks", "cov90")

p = argparse.ArgumentParser()
p.add_argument("--boot", type=int, default=4000)
args = p.parse_args()

# ---- test rows: the split file's order (CSV rows of canton BE), with dates for the week blocks ----
z = np.load(os.path.join(RUNS, "data", "meteo", "meteo_bern_raw3.npz"))
y, st = z["y_te"], z["st_te"]
rows = [r for r in csv.DictReader(open(os.path.join(_HERE, "data", "data_meteo.txt"), encoding="latin1")) if r["Canton"] == "BE"]
assert len(rows) == len(y) and np.allclose([float(r["tre200d0"]) for r in rows], y)
week = np.array([datetime.date.fromisoformat(r["date"]).isocalendar()[1] for r in rows])
stations = sorted(set(st))
models = {}                       # key -> {label, group, metrics, lp, pit, crps, runs, [per_run_nll], [costs]}


def slgp_rows(grid_csv):
    g = {}
    for r in csv.DictReader(open(os.path.join(R, grid_csv))):
        g.setdefault(r["group"], []).append((float(r["y"]), float(r["density"])))
    lp = np.empty(len(y))
    for s in stations:
        gy, gd = np.array(g[s]).T
        lp[st == s] = np.log(np.interp(y[st == s], gy, gd))
    return lp


pub = json.load(open(os.path.join(R, "reproduce_published_dev.json")))
pub_cran = json.load(open(os.path.join(R, "reproduce_published_cran.json")))
cv = json.load(open(os.path.join(R, "clean_select_cran_k6.json")))
for key, label, grid, js in (("slgp_paper_map", "SLGP, paper's model, MAP", "density_grid_published_MAP_dev.csv", pub["scores"]["published_MAP"]["test"]),
                             ("slgp_paper_nuts", "SLGP, paper's model, NUTS", "density_grid_published_MCMC_dev.csv", pub["scores"]["published_MCMC"]["test"]),
                             ("slgp_cv_map", "SLGP, station-CV length scales, MAP", "density_grid_cv_MAP_cran.csv", cv["scores"]["cv_MAP"]),
                             ("slgp_cv_nuts", "SLGP, station-CV length scales, NUTS", "density_grid_cv_MCMC_cran.csv", cv["scores"]["cv_MCMC"])):
    lp = slgp_rows(grid)
    assert abs(-lp.mean() - js["nll"]) < 2e-3, f"{key}: grid NLL {-lp.mean():.4f} vs exact {js['nll']:.4f}"
    models[key] = {"label": label, "group": "SLGP", "metrics": {k: js[k] for k in ("nll", "crps", "rmse", "pit_ks")} | {"cov90": js["coverage_90"]},
                   "lp": lp, "runs": 1}


def load_runner_pred(f):
    q = np.load(f)
    assert np.allclose(q["test_y"], y), f"{f}: test rows do not match the split"
    return {"row_id": np.arange(len(y)), "y": q["test_y"], "mean": q["test_mean"], "logpdf_y": q["test_logpdf"], "pit": q["test_pit"],
            "crps": q["test_crps"], "cdf": q["test_cdf"], "y_grid": q["y_grid"]}


def add_runs(key, label, preds, seconds, unit):
    per = [score(pr) for pr in preds]
    models[key] = {"label": f"{label}, single {unit}" if len(preds) > 1 else label, "group": "ours",
                   "metrics": {k: float(np.mean([m[k] for m in per])) for k in KEYS}
                   | {f"{k}_sd": float(np.std([m[k] for m in per], ddof=1)) if len(per) > 1 else 0.0 for k in KEYS},
                   "lp": np.mean([pr["logpdf_y"] for pr in preds], axis=0), "pit": None, "runs": len(per),
                   "per_run_nll": [m["nll"] for m in per], "wall_seconds": [float(s) for s in seconds]}
    if len(preds) > 1:
        mx = mixture(preds)
        models[key + "_mix"] = {"label": f"{label}, {len(preds)}-{unit} mixture", "group": "ours", "metrics": {k: score(mx)[k] for k in KEYS},
                                "lp": mx["logpdf_y"], "pit": mx["pit"], "crps": mx["crps"], "runs": len(preds)}


def numkey(f):
    return [int(v) for v in re.findall(r"\d+", os.path.basename(f))]


for variant, label, unit in (("stationary", "Ours, stationary (no encoder)", "seed"),
                             ("full_es", "Ours, full model, early stopping on 3 held-out stations", "run"),
                             ("full_noes", "Ours, full model, no early stopping", "seed")):
    files = sorted(glob.glob(os.path.join(R, "gp", f"{variant}_s*_pred.npz" if variant != "full_es" else "full_es_split*_s*_pred.npz")),
                   key=numkey)
    if files:
        add_runs(variant, label, [load_runner_pred(f) for f in files],
                 [json.load(open(f.replace("_pred.npz", ".json")))["wall_seconds"] for f in files], unit)

# ---- paired differences vs the paper's SLGP, week-block bootstrap ----
ref = models["slgp_paper_map"]["lp"]
uw = np.unique(week)
blocks = [np.flatnonzero(week == w) for w in uw]
boot_w = np.random.default_rng(0).choice(len(uw), size=(args.boot, len(uw)))


def paired(d, mask):
    sums = np.array([d[b[mask[b]]].sum() for b in blocks]); cnts = np.array([mask[b].sum() for b in blocks])
    bs = sums[boot_w].sum(1) / np.maximum(cnts[boot_w].sum(1), 1)
    return [float(d[mask].mean()), float(bs.std(ddof=1))]


out = {"n_test": int(len(y)), "n_train": 9490, "n_distinct_train_inputs": 26, "reference": "slgp_paper_map", "stations": stations,
       "boot": args.boot, "n_weeks": int(len(uw)), "models": {}}
for key, m in models.items():
    rec = {k: v for k, v in m.items() if k not in ("lp", "pit", "crps")}
    rec["per_station_nll"] = {s: float(-m["lp"][st == s].mean()) for s in stations}
    for rkey, tag in (("slgp_paper_map", "paired_vs_ref"), ("slgp_cv_map", "paired_vs_cv")):
        if key != rkey:
            d = models[rkey]["lp"] - m["lp"]                                             # NLL(model) - NLL(reference), per row
            rec[tag] = {"all": paired(d, np.ones(len(y), bool))} | {s: paired(d, st == s) for s in stations}
    out["models"][key] = rec
os.makedirs(REP, exist_ok=True)
json.dump(out, open(os.path.join(REP, "meteo_summary.json"), "w"), indent=1)
np.savez_compressed(os.path.join(REP, "meteo_rows.npz"), y=y, station=st, week=week,
                    **{f"lp_{k}": m["lp"].astype(np.float32) for k, m in models.items()})

# ---- tables ----
ORDER = ["slgp_paper_map", "slgp_paper_nuts", "slgp_cv_map", "slgp_cv_nuts", "stationary", "stationary_mix", "full_es", "full_es_mix",
         "full_noes"]
print(f"meteo: {len(y)} test rows (3 Bern stations), train 9,490 rows / 26 distinct inputs\n")
print(f"{'model':72s} {'NLL':>15s} {'CRPS':>7s} {'RMSE':>6s} {'PIT-KS':>7s} {'cov90':>6s}  " + "  ".join(f"{s[:10]:>10s}" for s in stations)
      + f"  {'vs SLGP paper':>18s}  {'vs SLGP CV':>18s}")
tex = []
for key in [k for k in ORDER if k in models]:
    m, r = models[key], out["models"][key]
    mt = m["metrics"]
    sd = f" +- {mt['nll_sd']:.4f}" if mt.get("nll_sd") else ""
    pv = r.get("paired_vs_ref", {}).get("all"); pc = r.get("paired_vs_cv", {}).get("all")
    print(f"{m['label']:72s} {mt['nll']:.4f}{sd:>9s} {mt['crps']:7.4f} {mt['rmse']:6.3f} {mt['pit_ks']:7.4f} {mt['cov90']:6.3f}  "
          + "  ".join(f"{r['per_station_nll'][s]:10.4f}" for s in stations) + (f"  {pv[0]:+.4f} +- {pv[1]:.4f}" if pv else " " * 18)
          + (f"  {pc[0]:+.4f} +- {pc[1]:.4f}" if pc else ""))
    nll = f"${mt['nll']:.4f}$" + (f" ($\\pm{mt['nll_sd']:.4f}$)" if mt.get("nll_sd") else "")
    tex.append(f"{m['label']} & {nll} & ${mt['crps']:.3f}$ & ${mt['rmse']:.2f}$ & ${mt['pit_ks']:.3f}$ & "
               + " & ".join(f"${r['per_station_nll'][s]:.3f}$" for s in stations)
               + (f" & ${pv[0]:+.4f}\\pm{pv[1]:.4f}$" if pv else " & ---") + (f" & ${pc[0]:+.4f}\\pm{pc[1]:.4f}$" if pc else " & ---") + r" \\")
open(os.path.join(REP, "meteo_table.tex"), "w").write("\n".join(tex) + "\n")

# ---- costs: SLGP fit with its published settings vs its tuning; our GP's wall time ----
def grid_minutes(pattern):
    tot = 0.0
    for f in glob.glob(os.path.join(R, pattern)):
        mins = [float(v) for v in re.findall(r"\(([\d.]+) min\)", open(f).read())]
        tot += max(mins) if mins else 0.0
    return tot


costs = {"slgp_map_paper_build_s": pub["map_fit_seconds"], "slgp_map_cran_s": pub_cran["map_fit_seconds"],
         "slgp_nuts_paper_build_s": pub["mcmc_fit_seconds"], "slgp_nuts_cran_s": pub_cran["mcmc_fit_seconds"],
         # the paper's tuning = one MAP fit per point of its 1,100-point length-scale grid (resultsMeteo.RData)
         "slgp_published_grid_estimate_cpu_min": 1100 * pub["map_fit_seconds"] / 60,
         # measured: 1,100 points x 6 station folds, MAP fit + held-out exact scoring (clean_select.R, 4 chunks on 1 core each)
         "slgp_station_cv_measured_cpu_min": grid_minutes("cv_cran_*.log")}
for key in ("stationary", "full_es", "full_noes"):
    if key in models:
        costs[f"ours_{key}_wall_min_mean"] = float(np.mean(models[key]["wall_seconds"]) / 60)
out["costs"] = costs
json.dump(out, open(os.path.join(REP, "meteo_summary.json"), "w"), indent=1)
print("\ncosts:", json.dumps(costs, indent=1))
print(f"wrote {REP}/meteo_summary.json, meteo_rows.npz, meteo_table.tex")
