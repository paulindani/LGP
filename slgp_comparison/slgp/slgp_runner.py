"""SLGP baseline (Spatial Logistic Gaussian Process, A. Gautier; R package SLGP, arXiv 2609.33827 / 2110.02876) on a split file
(../vendor/common_data.py). The model is fitted by the authors' R code (slgp_fit.R, run through slgp_env.sh in the conda env
slgp-r) and scored EXACTLY from its fitted coefficients: per test row the density of every coefficient draw on a --n_grid-point
response grid, trapezoid-normalised, draw-averaged -> NLL at y, PIT, CRPS, CDE loss, mean, median (slgp_common.R score_exact).
Their exact scheme costs (distinct training x) x 101 quadrature nodes x p basis functions per likelihood evaluation, so the
training rows are capped at --n_train_max (seed-0 subsample; the paper's timings stop at 1e4 rows). The response support is
bounded (train range widened by --y_margin on each side); covariates are scaled by the train min / max.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "vendor"))                       # common_data, algorithms: ../vendor
from common_data import load_split, pred_grid, report, save_pred  # noqa: E402
from algorithms.calibration_metrics import photoz_trio  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("dataset", help="label for the output")
p.add_argument("--target_npz", required=True, help="split file (X_tr, y_tr, X_va, y_va, X_te, y_te)")
p.add_argument("--n_train_max", type=int, default=10_000, help="cap on the training rows (seed-0 subsample); 0 = all rows")
p.add_argument("--version", default="cran", choices=["cran", "dev"], help="cran: SLGP 2.0.0; dev: the build the published paper ran")
p.add_argument("--method", default="MAP", choices=["MAP", "Laplace", "MCMC"])
p.add_argument("--n_freq", type=int, default=250, help="random Fourier frequencies (p = 2 n_freq basis functions)")
p.add_argument("--mat_param", type=float, default=2.5, help="Matern smoothness (0.5, 1.5, 2.5, inf)")
p.add_argument("--ell", default="0.15", help="length scale(s) on the [0, 1]-scaled coordinates: one value, or 1 + D values (response first)")
p.add_argument("--y_margin", type=float, default=0.05, help="response support = train range widened by this fraction of its width per side")
p.add_argument("--n_grid", type=int, default=1401, help="response grid of the exact scorer")
p.add_argument("--interp", default="nothing", choices=["nothing", "WNN", "NN"], help="basis evaluation of the fit: exact ('nothing'), or the "
               "package's grid scheme on --n_discret points per covariate (1-2 covariates); scoring is exact either way")
p.add_argument("--n_discret", type=int, default=101)
p.add_argument("--sigma2_mult", type=float, default=1.0, help="sigma2 = this x the package heuristic (1 = the heuristic itself)")
p.add_argument("--y_lo", type=float, default=float("nan"), help="response support lower end (default: train min - y_margin x range)")
p.add_argument("--y_hi", type=float, default=float("nan"), help="response support upper end (default: train max + y_margin x range)")
p.add_argument("--ndraws", type=int, default=1000, help="Laplace: posterior draws")
p.add_argument("--chains", type=int, default=2, help="MCMC: NUTS chains")
p.add_argument("--iter", type=int, default=1000, help="MCMC: iterations per chain (half warm-up)")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--rds", default="", help="save the fitted model (saveRDS) here")
p.add_argument("--grid_check", default="", help="also score on these response grids (e.g. 2801,5601): NLL and per-row changes")
p.add_argument("--checks", type=int, default=0, help="1: Laplace Hessian / whitening check, or NUTS diagnostics (slgp_checks.R)")
p.add_argument("--cores", default=os.environ.get("SLGP_CORES", "0-3"), help="CPU cores of the R process (thread count; pinned with taskset only when SLGP_PIN=1)")
p.add_argument("--pred_out", default="", help="export the test predictive (common_data.save_pred: exact header + CDF on the split's grid)")
p.add_argument("--out", default="", help="JSON summary file")
args = p.parse_args()
t_start = time.time()

_d = load_split(args.target_npz, n_train_max=args.n_train_max)
X_tr, y_tr = _d["train"]
X_te, y_te = _d["test"]
D = X_tr.shape[1]
print(f"{args.dataset}: train n={len(y_tr)} (of {_d['n_full_train']}), test n={len(y_te)}, D={D}", flush=True)

with tempfile.TemporaryDirectory(prefix="slgp_") as tmp:
    hdr = ",".join(["y"] + [f"x{j + 1}" for j in range(D)])
    np.savetxt(os.path.join(tmp, "train.csv"), np.column_stack([y_tr, X_tr]), delimiter=",", header=hdr, comments="", fmt="%.17g")
    np.savetxt(os.path.join(tmp, "test.csv"), np.column_stack([y_te, X_te]), delimiter=",", header=hdr, comments="", fmt="%.17g")
    cmd = [os.path.join(_HERE, "slgp_env.sh"), os.path.join(_HERE, "slgp_fit.R"), "--dir", tmp]
    for k in ("version", "method", "n_freq", "mat_param", "ell", "y_margin", "n_grid", "ndraws", "chains", "iter", "seed", "interp",
              "n_discret", "y_lo", "y_hi", "sigma2_mult", "grid_check", "checks"):
        cmd += [f"--{k}", str(getattr(args, k))]
    if args.pred_out:
        _grid = pred_grid(args.target_npz)
        np.savetxt(os.path.join(tmp, "grid.txt"), _grid, fmt="%.17g")
        cmd += ["--cdf_grid", os.path.join(tmp, "grid.txt")]
    if args.rds:
        cmd += ["--rds", os.path.abspath(args.rds)]
    subprocess.run(cmd, check=True, env={**os.environ, "SLGP_CORES": args.cores})
    _chk = json.load(open(os.path.join(tmp, "checks.json"))) if os.path.exists(os.path.join(tmp, "checks.json")) else None
    sc = np.genfromtxt(os.path.join(tmp, "scores.csv"), delimiter=",", names=True)
    fit = json.load(open(os.path.join(tmp, "fit.json")))
    _cdf = np.fromfile(os.path.join(tmp, "cdf.f32"), np.float32).reshape(len(y_te), -1) if args.pred_out else None

assert np.allclose(sc["y"], y_te), "scores.csv rows are not in test order"
logp, pit = sc["logp"], sc["pit"]
_n_zero = int(np.sum(~np.isfinite(logp)))
if _n_zero:
    print(f"  [warn] {_n_zero} of {len(y_te)} test points have ZERO density (outside the response range): density clipped to 1e-300", flush=True)
nll = float(np.mean(-np.maximum(logp, np.log(1e-300))))
rmse = float(np.sqrt(np.mean((sc["mean"] - y_te) ** 2)))
crps, cde = float(np.mean(sc["crps"])), float(np.mean(sc["cde"]))
ks = float(np.max(np.abs(np.sort(pit) - np.arange(1, len(pit) + 1) / len(pit))))
cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
pz = photoz_trio(sc["median"], y_te)
print(f"SLGP [{fit['slgp_version']}, {args.method}] on {args.dataset}:")
print(f"  RMSE {rmse:.4f}  NLL {nll:+.4f}  CRPS {crps:+.4f}  PIT_KS {ks:+.4f}  coverage_90 {cov90:+.4f}   [sigma2 {fit['sigma2']:.4g}, fit {fit['fit_seconds']:.0f}s, "
      f"{fit['n_test_outside_range']} test rows outside the response range]")
report(args.out, "slgp" if args.version == "cran" else "slgp_dev", args.dataset, len(y_tr), len(y_te),
       {"nll": nll, "rmse": rmse, "crps": crps, "cde": cde, "pit_ks": ks, "pz_bias": pz["pz_bias"], "pz_nmad": pz["pz_nmad"], "pz_outlier": pz["pz_outlier"]},
       time.time() - t_start, {"coverage_90": cov90, **{f"slgp_{k}": v for k, v in fit.items()}, **({"checks": _chk} if _chk else {})})
if args.pred_out:
    save_pred(args.pred_out, _grid, "slgp_grid", {"test": dict(y=y_te, mean=sc["mean"], logpdf=logp, pit=pit, crps=sc["crps"], cdf=_cdf)})
    print(f"  [saved] test predictive -> {args.pred_out} ({len(_grid)}-point grid)", flush=True)
print("done", flush=True)
