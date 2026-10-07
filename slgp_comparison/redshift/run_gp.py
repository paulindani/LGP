"""Our GP on the Happy A -> B scaling splits (redshift/make_subsets.py: nested training subsets n = 1k, 5k, 10k, 25k, 74,950 of A;
test = all 74,900 rows of B, of which the shared 10,000-row subset is compared with SLGP), as a resumable job queue on GPU workers
(common/jobs.py). Two models, one seed each:
  stationary  the vanilla model: no encoder, ARD Matern-3/2 on the 10 inputs (length scales learned), Matern-3/2 on the response,
              fixed KDE transform reflected at z = 0, K = 100, J = 1000 k-means anchors (900 at n = 1k), 10 batches with 2 burn-in
              + 4 collection sweeps, no validation set: 1000 cosine steps on all n rows
  full        the paper's Happy recipe (scripts/run_nystrom_happyAB.sh): 3x32 encoder, Gibbs-Matern-3/2, u-warp 6, ell_y head, full
              bandwidth, learnable transform, J = 1000 (850 at n = 1k), early stopping on 5% of the n rows
--pred_out exports the exact per-row log density, PIT, CRPS and the CDF on the split's shared grid. Limit 1 h per run.
Usage: python experiments/slgp_comparison/redshift/run_gp.py --workers "2:4,5 3:6,7 4:8,9"
       --mem_rerun 10000,74950 reruns those sizes into runs/happy/gp_mem/ only to record peak GPU memory (the first runs' job
       records lack it: nvidia-smi's per-process PIDs come from another PID namespace on this machine)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import jobs as J  # noqa: E402
from paths import EXP as _EXP, GP_RUNNER, JAX_PY  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--workers", required=True, help="space-separated gpu:cores items, e.g. '2:4,5 3:6,7'")
p.add_argument("--retry_failed", action="store_true")
p.add_argument("--mem_rerun", default="", help="comma-separated sizes: rerun them into runs/happy/gp_mem/ to record GPU memory")
args = p.parse_args()

PY = JAX_PY
SPL = os.path.join(_EXP, "runs", "data", "happy", "happy_n{n}.npz")
OUT = os.path.join(_EXP, "runs", "happy", "gp_mem" if args.mem_rerun else "gp")
os.makedirs(OUT, exist_ok=True)
SAMPLER = ["--m_modes", "100", "--n_batches", "10", "--burn", "2", "--collect", "4", "--chains", "4", "--b_steps", "1000", "--y_lower_bound", "0"]
MODELS = {
    "stationary": lambda n: ["--no_enc", "--learn_ell_x", "--fixed_transform", "--nu_x", "1.5", "--nu_m", "1.5", "--val_frac", "0",
                             "--j_feat", "900" if n == 1000 else "1000"],
    "full": lambda n: ["--val_frac", "0.05", "--width", "32", "--depth", "3", "--elly_head", "--bw_full", "--gibbs", "--u_warp", "6",
                       "--refresh_velocity", "resample", "--j_feat", "850" if n == 1000 else "1000"],
}
jobs = []
for n in ([int(v) for v in args.mem_rerun.split(",")] if args.mem_rerun else (74950, 25000, 10000, 5000, 1000)):   # longest first
    for m, extra in MODELS.items():
        name = f"{m}_n{n}"
        jobs.append(dict(name=name, gpu=True, timeout=3600, cmd=[
            PY, "-u", GP_RUNNER, "--dataset", f"happy_n{n}", "--target_npz", SPL.format(n=n),
            *SAMPLER, *extra(n), "--pred_out", os.path.join(OUT, f"{name}_pred.npz"), "--out", os.path.join(OUT, f"{name}.json")]))
state = J.run(jobs, J.parse_workers(args.workers, gpu=True), os.path.join(OUT, "jobs"), _EXP, retry_failed=args.retry_failed,
              log=lambda m: print(m, flush=True))
print("GP_HAPPY_DONE " + " ".join(f"{k}={v}" for k, v in sorted(state.items()) if v != "ok"), flush=True)
