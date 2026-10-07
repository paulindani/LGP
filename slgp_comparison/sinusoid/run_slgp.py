"""SLGP on the bimodal sinusoid (seeds 42-45 of sinusoid/make_splits.sh; n = 400, 2,000, 10,000; the 2,000 test rows of each seed),
as a resumable job queue (common/jobs.py). Settings, fixed before any test evaluation (README.md):
  all      SLGP 2.0.0, RFF nFreq 250 (p = 500), Gaussian kernel (MatParam Inf, as our RBF GP), the EXACT basis scheme (interpolateBasisFun
           "nothing": the fitted model is the scored model), response support [-2.5, 2.5] (the generating process puts |y| <= 1 + 1 +
           5 x 0.1 with probability 1 - 6e-7; SLGP needs a bounded support; the number of test rows outside is recorded), RFF seed
           1 + (seed - 42); scored from the coefficients (slgp_common.R score_exact: basis evaluated directly, normaliser by the trapezoid
           rule on 1,401 response points), re-scored on 2,801 and 5,601 points (--grid_check)
  heur     package defaults: length scales 0.15, sigma2 by the heuristic, MAP
  select   common/select_slgp.py on the training rows of n = 400 and 2,000: 80 / 20 split, MAP per grid point, held-out NLL; grid
           ell_t {0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3} x ell_x {0.025, 0.035, 0.05, 0.075, 0.1, 0.15} x sigma2 {1, 10, 100, 1000, 3000,
           10000} x heuristic, run as one job per sigma2 multiplier and merged (common/merge_selection.py; selections on the grid
           boundary are flagged)
  tuned    MAP and Laplace (1000 draws; --checks: the package's Hessian against an independent analytic one, the draws whitened by it)
           at the selection, refitted on all training rows; n = 10,000 uses the n = 2,000 selection; NUTS (2 chains x 1000 iterations,
           the paper's setting; --checks: divergences, treedepth, E-BFMI, rank-normalised R-hat and bulk / tail ESS, the NLL of each chain)
           at n = 400. Fitted models are saved (.rds).
Limits: 1 h per MAP / Laplace / heuristic fit, 1.5 h per search part, 5 h per NUTS fit (timeouts are recorded as results).
Usage: python sinusoid/run_slgp.py --workers "0,1 2,3 4,5" [--seeds 42,43,44,45] [--retry_failed]
       (a second process with other --workers joins the same queue; cores are not pinned unless SLGP_PIN=1)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import jobs as J  # noqa: E402
from paths import EXP as _EXP, SLGP_RUNNER  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--workers", required=True, help="space-separated core lists, e.g. '10,11 12,13' (NUTS jobs need a 2-core slot)")
p.add_argument("--seeds", default="42,43,44,45")
p.add_argument("--retry_failed", action="store_true")
args = p.parse_args()

PY = sys.executable
SPL = os.path.join(_EXP, "runs", "data", "sinusoid", "seed{s}", "sinus{n}_test0.1_noval_raw1.npz")
OUT = os.path.join(_EXP, "runs", "sinusoid", "slgp")
os.makedirs(OUT, exist_ok=True)
H = 3600
COMMON = ["--n_train_max", "0", "--version", "cran", "--mat_param", "inf", "--interp", "nothing", "--y_lo", "-2.5", "--y_hi", "2.5"]
GRID_T, GRID_X, GRID_S2 = "0.03,0.05,0.075,0.1,0.15,0.2,0.3", "0.025,0.035,0.05,0.075,0.1,0.15", ("1", "10", "100", "1000", "3000", "10000")


def fit(name, s, n, method, ell="0.15", s2="1", extra=()):
    return [PY, SLGP_RUNNER, f"sinus{n}_s{s}", "--target_npz", SPL.format(s=s, n=n), *COMMON,
            "--seed", str(1 + s - 42), "--method", method, "--ell", ell, "--sigma2_mult", s2, "--grid_check", "2801,5601", *extra,
            "--rds", os.path.join(OUT, f"{name}.rds"), "--pred_out", os.path.join(OUT, f"{name}_pred.npz"), "--out", os.path.join(OUT, f"{name}.json")]


def tuned(name, s, n, n_sel, method, extra=()):
    def cmd():
        sel = json.load(open(os.path.join(OUT, f"select_s{s}_n{n_sel}.json")))["selected"]
        return fit(name, s, n, method, sel["ell"], f"{sel['sigma2_mult']:g}", extra)
    return cmd


seeds = [int(v) for v in args.seeds.split(",")]
jobs = []
for n in (2000, 400):                                                                    # the searches gate everything tuned
    for s in seeds:
        parts = []
        for v in GRID_S2:
            nm = f"select_s{s}_n{n}_x{v}"; parts.append(nm)
            jobs.append(dict(name=nm, timeout=1.5 * H, cmd=[
                PY, os.path.join(_EXP, "common", "select_slgp.py"), "--target_npz", SPL.format(s=s, n=n), "--seed", "0", "--version", "cran",
                "--mat_param", "inf", "--interp", "nothing", "--y_lo", "-2.5", "--y_hi", "2.5", "--slgp_seed", str(1 + s - 42),
                "--grid_t", GRID_T, "--grid_x", GRID_X, "--grid_s2", v, "--out", os.path.join(OUT, f"{nm}.json")]))
        jobs.append(dict(name=f"select_s{s}_n{n}", timeout=600, deps=tuple(parts), cmd=[
            PY, os.path.join(_EXP, "common", "merge_selection.py"), "--out", os.path.join(OUT, f"select_s{s}_n{n}.json"),
            *[os.path.join(OUT, f"{nm}.json") for nm in parts]]))
for s in seeds:
    jobs.append(dict(name=f"tuned_mcmc_s{s}_n400", timeout=5 * H, slots=2, deps=(f"select_s{s}_n400",),
                     cmd=tuned(f"tuned_mcmc_s{s}_n400", s, 400, 400, "MCMC", ("--chains", "2", "--iter", "1000", "--checks", "1"))))
for method, tag, extra in (("MAP", "map", ()), ("Laplace", "laplace", ("--checks", "1"))):
    for n in (10000, 2000, 400):
        for s in seeds:
            n_sel = min(n, 2000)
            jobs.append(dict(name=f"tuned_{tag}_s{s}_n{n}", timeout=H, deps=(f"select_s{s}_n{n_sel}",),
                             cmd=tuned(f"tuned_{tag}_s{s}_n{n}", s, n, n_sel, method, extra)))
for n in (10000, 2000, 400):
    for s in seeds:
        jobs.append(dict(name=f"heur_map_s{s}_n{n}", timeout=H, cmd=fit(f"heur_map_s{s}_n{n}", s, n, "MAP")))
state = J.run(jobs, J.parse_workers(args.workers), os.path.join(OUT, "jobs"), _EXP, retry_failed=args.retry_failed,
              log=lambda m: print(m, flush=True))
print("SLGP_SINUS_DONE " + " ".join(f"{k}={v}" for k, v in sorted(state.items()) if v != "ok"), flush=True)
