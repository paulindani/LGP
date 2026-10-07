"""Our vanilla GP on the bimodal sinusoid splits of the comparison (seeds 42-45, n = 400, 2,000, 10,000; sinusoid/make_splits.sh),
as a resumable job queue (common/jobs.py) on GPU workers. The recipe is Table 1's (scripts/run_sinusoid.sh gp): no encoder, RBF
kernels on both axes, only (variance, ell_x, ell_y) learned (ell_x init 0.3), fixed KDE transform, K = 200, Nystrom features on
J = 1000 k-means anchors (360 at n = 400), one batch, 2 burn-in + 4 collection sweeps, 4 chains, Muon cosine 1000 steps on all
training rows, no validation set; init_seed 101, nys_seed 0 for every split (the seed changes the data). --pred_out exports the
exact per-row log density, PIT, CRPS and the CDF on the split's shared grid. Limit 1 h per run.
Usage: python experiments/slgp_comparison/sinusoid/run_gp.py --workers "2:4,5 3:6,7 4:8,9" [--seeds 42,43,44,45]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import jobs as J  # noqa: E402
from paths import EXP as _EXP, GP_RUNNER, JAX_PY  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--workers", required=True, help="space-separated gpu:cores items, e.g. '2:4,5 3:6,7'")
p.add_argument("--seeds", default="42,43,44,45")
p.add_argument("--retry_failed", action="store_true")
args = p.parse_args()

PY = JAX_PY
SPL = os.path.join(_EXP, "runs", "data", "sinusoid", "seed{s}", "sinus{n}_test0.1_noval_raw1.npz")
OUT = os.path.join(_EXP, "runs", "sinusoid", "gp")
os.makedirs(OUT, exist_ok=True)
jobs = []
for n in (10000, 2000, 400):                                                              # longest first
    for s in (int(v) for v in args.seeds.split(",")):
        name = f"vanilla_s{s}_n{n}"
        jobs.append(dict(name=name, gpu=True, timeout=3600, cmd=[
            PY, "-u", GP_RUNNER, "--dataset", f"sinus{n}_s{s}", "--target_npz", SPL.format(s=s, n=n),
            "--b_steps", "1000", "--val_frac", "0", "--m_modes", "200", "--j_feat", "360" if n == 400 else "1000", "--fixed_transform",
            "--n_batches", "1", "--burn", "2", "--collect", "4", "--no_enc", "--learn_ell_x", "--ell_x0", "0.3", "--nu_x", "inf",
            "--nu_m", "inf", "--pred_out", os.path.join(OUT, f"{name}_pred.npz"), "--out", os.path.join(OUT, f"{name}.json")]))
state = J.run(jobs, J.parse_workers(args.workers, gpu=True), os.path.join(OUT, "jobs"), _EXP, retry_failed=args.retry_failed,
              log=lambda m: print(m, flush=True))
print("GP_SINUS_DONE " + " ".join(f"{k}={v}" for k, v in sorted(state.items()) if v != "ok"), flush=True)
