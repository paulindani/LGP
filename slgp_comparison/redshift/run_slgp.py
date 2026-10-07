"""SLGP on the Happy A -> B scaling splits (redshift/make_subsets.py; n = 1k, 5k, 10k; the shared 10,000-row test subset of B), as a
resumable job queue (common/jobs.py). Settings, fixed before any test evaluation (README.md):
  all      SLGP 2.0.0, RFF nFreq 250 (p = 500), the exact basis scheme (the package's WNN / NN grids cover every covariate and do
           not apply to 10 inputs), response support [0, 1.6192] (1.1 x the largest redshift of sample A), RFF seed 1, scored
           exactly from the coefficients
  heur     package defaults: Matern-5/2, length scales 0.15, sigma2 by the heuristic; MAP and Laplace (1000 draws)
  select   common/select_slgp.py on the n = 1k training rows (80 / 20, MAP per grid point, held-out NLL), Matern-3/2 like our GP:
           ell_t {0.01, 0.02, 0.04, 0.08, 0.16, 0.32} x one shared ell_x {0.1, 0.2, 0.4, 0.8} x sigma2 {1, 10, 100, 1000} x heuristic, one
           job per sigma2 multiplier, merged by common/merge_selection.py (selections on the grid boundary are flagged)
  tuned    MAP and Laplace at the 1k selection for n = 1k, 5k, 10k (the curve is conditional on that selection; its cost is
           reported separately), NUTS 2 chains x 1000 at 1k; at 1k the fits are re-scored on 2,801 and 5,601 response points and the
           Laplace / NUTS fits carry the checks of slgp/slgp_checks.R (--checks 1)
  rank     tuned MAP with nFreq 500 (1,000 basis functions) at n = 5k and 10k: is the curve limited by the basis?
Limits: 1 h per MAP / Laplace fit (2 h with the 1k checks), 2 h per search part, 5 h for NUTS (timeouts are recorded as results).
Usage: python experiments/slgp_comparison/redshift/run_slgp.py --workers "4,5 6,7 8,9"
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import jobs as J  # noqa: E402
from paths import EXP as _EXP, SLGP_RUNNER  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--workers", required=True, help="space-separated core lists (NUTS needs a 2-core slot)")
p.add_argument("--retry_failed", action="store_true")
args = p.parse_args()

PY = sys.executable
SPL = os.path.join(_EXP, "runs", "data", "happy", "happy_n{n}_t10k.npz")
OUT = os.path.join(_EXP, "runs", "happy", "slgp")
os.makedirs(OUT, exist_ok=True)
H = 3600
SUPPORT = ["--y_lo", "0", "--y_hi", "1.6192"]


def fit(name, n, method, mat, ell="0.15", s2="1", extra=()):
    return [PY, SLGP_RUNNER, f"happy_n{n}", "--target_npz", SPL.format(n=n), "--n_train_max", "0",
            "--version", "cran", "--mat_param", mat, *SUPPORT, "--seed", "1", "--method", method, "--ell", ell, "--sigma2_mult", s2,
            *extra, "--pred_out", os.path.join(OUT, f"{name}_pred.npz"), "--out", os.path.join(OUT, f"{name}.json")]


def tuned(name, n, method, extra=()):
    def cmd():
        sel = json.load(open(os.path.join(OUT, "select_n1000.json")))["selected"]
        return fit(name, n, method, "1.5", sel["ell"], f"{sel['sigma2_mult']:g}", extra)
    return cmd


jobs = [dict(name=f"select_n1000_x{v}", timeout=2 * H, cmd=[
    PY, os.path.join(_EXP, "common", "select_slgp.py"), "--target_npz", SPL.format(n=1000), "--seed", "0", "--version", "cran",
    "--mat_param", "1.5", *SUPPORT, "--slgp_seed", "1", "--grid_t", "0.01,0.02,0.04,0.08,0.16,0.32", "--grid_x", "0.1,0.2,0.4,0.8",
    "--grid_s2", v, "--out", os.path.join(OUT, f"select_n1000_x{v}.json")]) for v in ("1", "10", "100", "1000")]
jobs.append(dict(name="select_n1000", timeout=600, deps=tuple(f"select_n1000_x{v}" for v in ("1", "10", "100", "1000")), cmd=[
    PY, os.path.join(_EXP, "common", "merge_selection.py"), "--out", os.path.join(OUT, "select_n1000.json"),
    *[os.path.join(OUT, f"select_n1000_x{v}.json") for v in ("1", "10", "100", "1000")]]))
CHK = {1000: ("--grid_check", "2801,5601")}
for n in (1000, 5000, 10000):
    jobs.append(dict(name=f"heur_map_n{n}", timeout=H, cmd=fit(f"heur_map_n{n}", n, "MAP", "2.5")))
for n in (1000, 5000, 10000):
    jobs.append(dict(name=f"tuned_map_n{n}", timeout=H, deps=("select_n1000",), cmd=tuned(f"tuned_map_n{n}", n, "MAP", CHK.get(n, ()))))
jobs.append(dict(name="tuned_mcmc_n1000", timeout=5 * H, slots=2, deps=("select_n1000",),
                 cmd=tuned("tuned_mcmc_n1000", 1000, "MCMC", ("--chains", "2", "--iter", "1000", "--checks", "1"))))
for n in (1000, 5000, 10000):
    jobs.append(dict(name=f"tuned_laplace_n{n}", timeout=2 * H if n == 1000 else H, deps=("select_n1000",),
                     cmd=tuned(f"tuned_laplace_n{n}", n, "Laplace", CHK.get(n, ()) + ("--checks", "1"))))
for n in (5000, 10000):
    jobs.append(dict(name=f"rank_map_nfreq500_n{n}", timeout=H, deps=("select_n1000",),
                     cmd=tuned(f"rank_map_nfreq500_n{n}", n, "MAP", ("--n_freq", "500"))))
for n in (1000, 5000, 10000):
    jobs.append(dict(name=f"heur_laplace_n{n}", timeout=H, cmd=fit(f"heur_laplace_n{n}", n, "Laplace", "2.5")))

state = J.run(jobs, J.parse_workers(args.workers), os.path.join(OUT, "jobs"), _EXP, retry_failed=args.retry_failed,
              log=lambda m: print(m, flush=True))
print("SLGP_HAPPY_DONE " + " ".join(f"{k}={v}" for k, v in sorted(state.items()) if v != "ok"), flush=True)
