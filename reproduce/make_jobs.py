"""Job files for every GPU experiment of the paper, for lgp/scripts/gpu_queue.py (one job per GPU at a time; `after=` orders dependent
jobs). Run from the repository root:

    python reproduce/make_jobs.py                  # writes reproduce/jobs/{main,review,slgp_gpu}.txt
    python lgp/scripts/gpu_queue.py reproduce/jobs/main.txt      # every GPU nvidia-smi lists, or --gpus "0 1"
    python lgp/scripts/gpu_queue.py reproduce/jobs/review.txt
    python lgp/scripts/gpu_queue.py reproduce/jobs/slgp_gpu.txt

Every job runs from lgp/ and writes results/<group>/<name>.{json,log}; the queue keeps its own record in reproduce/jobs/<file>_state/.
Interpreters: JAX_PY (jax / equinox / optax; also used for TabPFN, TabICL, Flow-Spline when TORCH_PY is unset), TORCH_PY (torch +
tabpfn + tabicl). THREADS caps the CPU thread pools of every job (default 16).
--smoke writes reproduce/jobs/smoke.txt instead: one short job per model family (minutes in total), used to check an installation.
"""
import argparse
import os

p = argparse.ArgumentParser()
p.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobs"))
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LGP, SLGP = os.path.join(ROOT, "lgp"), os.path.join(ROOT, "slgp_comparison")

ENV = ('export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false T=${THREADS:-16}; export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T '
       'MKL_NUM_THREADS=$T NUMEXPR_NUM_THREADS=$T XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=$T"; '
       'JPY=${JAX_PY:-python}; TPY=${TORCH_PY:-$JPY};')
D = "datasets"
HAPPY, TEDDY = f"{D}/happy_A_test_B_raw10_mg_logerrcols_soft5.npz", f"{D}/teddy_A_test_B_raw10_mg_logerrcols_soft5.npz"


def sfx(s):
    return "" if s == 0 else f"_seed{s}"


def sdss(s):
    return f"{D}/sdss_test0.1_noval{sfx(s)}_raw10_mg_logerrcols_soft5.npz"


def desi(s):
    return f"{D}/desi_bgs_test0.1_noval{sfx(s)}_raw10_mg_logerrcols_soft5.npz"


def sinus(n, s):
    return f"{D}/sinus{n}_test0.1_noval{sfx(s)}_raw1.npz"


def pz(s):
    return f"--elly_head --bw_full --gibbs --j_feat 1000 --m_modes 100 --chains 4 --refresh_velocity resample --b_steps 1000 --es_seed {s}"


def HT(s):    # Happy / Teddy recipe
    return f"--y_lower_bound 0 --val_frac 0.05 --width 32 --depth 3 --u_warp 6 --n_batches 10 --burn 2 --collect 4 {pz(s)}"


def SD(s):    # SDSS recipe
    return f"--y_lower_bound 0 --val_frac 0.02 --width 64 --depth 6 --u_warp 6 --n_batches 20 --burn 1 --collect 2 --refresh_early_every 1 --refresh_early_until 10 {pz(s)}"


def DE(s, width=128):    # DESI recipe
    return (f"--y_lower_bound 0 --val_frac 0.005 --width {width} --depth 10 --u_warp 10 --n_batches 40 --burn 1 --collect 2 --grad_batch_rows 24000 "
            f"--refresh_early_every 1 --refresh_early_until 10 {pz(s)}")


def SIN(n):   # the vanilla model on the sinusoid (Table 1)
    return (f"--b_steps 1000 --val_frac 0 --m_modes 200 --j_feat {360 if n == 400 else 1000} --fixed_transform --n_batches 1 --burn 2 --collect 4 "
            f"--no_enc --learn_ell_x --ell_x0 0.3 --nu_x inf --nu_m inf")


TP = "--model_version v3.5 --fit_mode fit_with_cache --kv_cache_precision int8"


class Jobs:
    def __init__(self):
        self.lines = []

    def add(self, name, cmd, after=(), where=LGP):
        dep = f" after={','.join(after)}" if after else ""
        self.lines.append(f"{name}{dep} cd {where} && {ENV} {cmd}")

    def gp(self, grp, name, ds, npz, extra, after=()):
        o = f"results/{grp}/{name}"
        self.add(name, f"mkdir -p results/{grp} && $JPY spectral_runner_nystrom.py --dataset {ds} --target_npz {npz} {extra} --out {o}.json > {o}.log 2>&1", after)

    def tabpfn(self, grp, name, ds, npz, ctx, extra="", after=()):
        o = f"results/{grp}/{name}"
        self.add(name, f"mkdir -p results/{grp} && $TPY tabpfn_runner.py {ds} --target_npz {npz} --n_train_max {ctx} {TP} {extra} --out {o}.json > {o}.log 2>&1", after)

    def run(self, grp, name, cmd, after=()):
        o = f"results/{grp}/{name}"
        self.add(name, f"mkdir -p results/{grp} && {cmd.format(o=o)} > {o}.log 2>&1", after)

    def write(self, fn):
        open(os.path.join(args.out_dir, fn), "w").write("\n".join(self.lines) + "\n")
        print(f"wrote {os.path.join(args.out_dir, fn)}: {len(self.lines)} jobs")


if args.smoke:
    J = Jobs()
    J.gp("smoke", "smoke_gp_vanilla", "sinus400", sinus(400, 0), SIN(400).replace("--b_steps 1000", "--b_steps 20"))
    J.gp("smoke", "smoke_gp_deep", "happy", HAPPY, HT(0).replace("--b_steps 1000", "--b_steps 10") + " --quad_prod --quad_audit --eval_budgets 6,13 --eval_sweeps 6")
    J.tabpfn("smoke", "smoke_tabpfn", "sinus400", sinus(400, 0), 0, "--stable_obs")
    J.run("smoke", "smoke_tabicl", "$TPY tabicl_runner.py sinus400 --target_npz " + sinus(400, 0) + " --n_train_max 0 --out {o}.json")
    J.run("smoke", "smoke_flow", "$TPY flow_spline_runner.py sinus400 --target_npz " + sinus(400, 0) + " --n_configs 0 --n_epochs 5 --out {o}.json")
    J.run("smoke", "smoke_crps", "$JPY crps_ensemble_runner.py --dataset sinus400 --target_npz " + sinus(400, 0) + " --epochs 5 --val_frac 0.1 --out {o}.json")
    for nm, f in (("smoke_small_lgp_h1", 1), ("smoke_small_lgp_h2", 0.5)):
        J.run("smoke", nm, "$JPY tools/small_lgp_study.py --target_npz " + sinus(2000, 0) + " --J 10 --K 10 --parts hcompare,sigma "
              f"--theta 4.34,-1.92,-2.21 --h_factor {f} --hc_chains 2 --hc_sweeps 200 --hc_burn 20 --traces 50 --out {{o}}.json")
    J.run("smoke", "smoke_small_lgp_diag", "$JPY tools/small_lgp_study.py --target_npz " + sinus(2000, 0) + " --J 10 --K 10 --parts diag "
          "--diag_inputs results/smoke/smoke_small_lgp_h1_traces.npz,results/smoke/smoke_small_lgp_h2_traces.npz --out {o}.json",
          after=("smoke_small_lgp_h1", "smoke_small_lgp_h2"))
    J.write("smoke.txt")
    raise SystemExit

# ---------------- main: Tables 1 and 2 (four seeds) ----------------
J = Jobs()
for s in range(4):
    J.gp("seeds", f"desi_gp_seed{s}", "desi", desi(s), DE(s))                     # longest first
for s in range(4):
    J.tabpfn("seeds", f"desi_tabpfn35_seed{s}", "desi", desi(s), 500000)
    J.gp("seeds", f"sdss_gp_seed{s}", "sdss", sdss(s), SD(s))
    J.tabpfn("seeds", f"sdss_tabpfn35_seed{s}", "sdss", sdss(s), 0)
    J.gp("seeds", f"happyAB_gp_seed{s}", "happy", HAPPY, HT(s))
    J.gp("seeds", f"teddyAB_gp_seed{s}", "teddy", TEDDY, HT(s))
    for n in (400, 2000, 10000):
        J.gp("seeds", f"sinus{n}_gp_seed{s}", f"sinus{n}", sinus(n, s), SIN(n))
        J.tabpfn("seeds", f"sinus{n}_tabpfn35_seed{s}", f"sinus{n}", sinus(n, s), 0)
J.tabpfn("seeds", "happyAB_tabpfn35_seed0", "happy", HAPPY, 0)                  # context and test rows do not depend on the seed
J.tabpfn("seeds", "teddyAB_tabpfn35_seed0", "teddy", TEDDY, 0)
# baselines: TabICL-2, Flow-Spline, CRPS ensemble (scripts of the release: the same settings)
for s in range(4):
    for lbl, npz, val in (("happyAB", HAPPY, 0.05), ("teddyAB", TEDDY, 0.05), ("sdss", sdss(s), 0.02)):
        ds = lbl.replace("AB", "")
        J.run("seeds", f"{lbl}_flow_seed{s}", f"$TPY flow_spline_runner.py {ds} --target_npz {npz} --seed {42 + s} --out {{o}}.json")
        J.run("seeds", f"{lbl}_crps_seed{s}", f"$JPY crps_ensemble_runner.py --dataset {ds} --target_npz {npz} --val_frac {val} --seed {s} --out {{o}}.json")
    J.run("seeds", f"sdss_tabicl2_seed{s}", f"$TPY tabicl_runner.py sdss --target_npz {sdss(s)} --n_train_max 0 --out {{o}}.json")
    for n in (400, 2000, 10000):
        J.run("seeds", f"sinus{n}_tabicl2_seed{s}", f"$TPY tabicl_runner.py sinus{n} --target_npz {sinus(n, s)} --n_train_max 0 --out {{o}}.json")
        J.run("seeds", f"sinus{n}_flow_seed{s}", f"$TPY flow_spline_runner.py sinus{n} --target_npz {sinus(n, s)} --out {{o}}.json")
        J.run("seeds", f"sinus{n}_crps_seed{s}", f"$JPY crps_ensemble_runner.py --dataset sinus{n} --target_npz {sinus(n, s)} --val_frac 0.1 "
              f"--batch_size 32 --patience 200 --out {{o}}.json")
J.run("seeds", "happyAB_tabicl2_seed0", f"$TPY tabicl_runner.py happy --target_npz {HAPPY} --n_train_max 0 --out {{o}}.json")
J.run("seeds", "teddyAB_tabicl2_seed0", f"$TPY tabicl_runner.py teddy --target_npz {TEDDY} --n_train_max 0 --out {{o}}.json")
J.run("seeds", "desi_tabicl2_seed0", f"$TPY tabicl_runner.py desi --target_npz {desi(0)} --n_train_max 500000 --out {{o}}.json")
J.run("seeds", "desi_flow_seed0", f"$TPY flow_spline_runner.py desi --target_npz {desi(0)} --out {{o}}.json")
for r, s in enumerate((0, 0, 1, 2, 3)):                  # five CRPS-ensemble runs on the seed-0 DESI split (summarised like seeds)
    J.run("seeds", f"desi_crps_seed{r}", f"$JPY crps_ensemble_runner.py --dataset desi --target_npz {desi(0)} --val_frac 0.005 --seed {s} --out {{o}}.json")
J.write("main.txt")

# ---------------- review: the checks and ablations of Appendix I (seed-0 splits) ----------------
J = Jobs()
R = "review"
J.gp(R, "desi_gp_audit", "desi", desi(0), DE(0) + " --eval_budgets 20,100,200 --quad_audit --quad_prod --save_rows")
J.gp(R, "desi_zero_field", "desi", desi(0), DE(0) + " --zero_field --save_rows")
for nm, extra in (("desi_gp_n100k", "--n_train_max 100000"), ("desi_gp_n500k", "--n_train_max 500000 --save_rows"), ("desi_gp_n1000k", "--n_train_max 1000000")):
    J.gp(R, nm, "desi", desi(0), f"{DE(0)} {extra}")
J.gp(R, "desi_gp_n500k_10x64", "desi", desi(0), DE(0, 64) + " --n_train_max 500000 --save_rows")
J.tabpfn(R, "desi_tabpfn35", "desi", desi(0), 500000, "--save_rows --stable_obs")
for s in range(1, 4):
    J.tabpfn(R, f"desi_tabpfn35_stable_seed{s}", "desi", desi(s), 500000, "--stable_obs")
J.gp(R, "sdss_gp_audit", "sdss", sdss(0), SD(0) + " --eval_budgets 20,100,200 --quad_audit --save_rows")
J.gp(R, "sdss_zero_field", "sdss", sdss(0), SD(0) + " --zero_field --save_rows")
J.tabpfn(R, "sdss_tabpfn35", "sdss", sdss(0), 0, "--save_rows --stable_obs")
for s in range(1, 4):
    J.tabpfn(R, f"sdss_tabpfn35_stable_seed{s}", "sdss", sdss(s), 0, "--stable_obs")
for lbl, npz in (("happyAB", HAPPY), ("teddyAB", TEDDY)):
    ds = lbl.replace("AB", "")
    J.gp(R, f"{lbl}_gp_audit", ds, npz, HT(0) + " --eval_budgets 20,100,200 --quad_audit --save_rows")
    J.gp(R, f"{lbl}_zero_field", ds, npz, HT(0) + " --zero_field --save_rows")
    J.tabpfn(R, f"{lbl}_tabpfn35", ds, npz, 0, "--save_rows --stable_obs")
    for t in "CD":
        S = f"{D}/{ds}_A_test_{t}_raw10_mg_logerrcols_soft5.npz"
        J.gp(R, f"{ds}A{t}_gp", ds, S, HT(0) + " --save_rows --quad_audit")
        J.tabpfn(R, f"{ds}A{t}_tabpfn35", ds, S, 0, "--save_rows")
for nm, extra in (("happyAB_K50", "--m_modes 50"), ("happyAB_K200", "--m_modes 200"), ("happyAB_cells200", "--spec_cells 200"),
                  ("happyAB_J500", "--j_feat 500"), ("happyAB_J2000", "--j_feat 2000")):
    J.gp(R, nm, "happy", HAPPY, f"{HT(0)} {extra}")                                 # the later value of a repeated flag wins
J.run(R, "desi_crps_norange", f"$JPY crps_ensemble_runner.py --dataset desi --target_npz {desi(0)} --val_frac 0.005 --no_range --out {{o}}.json")
J.run(R, "sdss_flow_spline_exact", f"$TPY flow_spline_runner.py sdss --target_npz {sdss(0)} --tune_exact --out {{o}}.json")
# the controlled problem (Appendix I, Table 4): float64 study of the vanilla model, J = 100, K = 50, sinusoid N = 2,000
ST = f"$JPY tools/small_lgp_study.py --target_npz {sinus(2000, 0)}"
TH = "--theta 4.3406,-1.92,-2.2051"
J.run(R, "small_lgp_seed0", f"{ST} --parts learn,quadrature --out {{o}}.json")
for s in range(1, 4):
    J.run(R, f"small_lgp_seed{s}", f"$JPY tools/small_lgp_study.py --target_npz {sinus(2000, s)} --parts learn --seed {s} --out {{o}}.json")
for s in range(4):
    J.run(R, f"small_lgp_h2_seed{s}", f"$JPY tools/small_lgp_study.py --target_npz {sinus(2000, s)} --parts learn --methods sampling --learn_h_factor 0.5 "
          f"--seed {s} --out {{o}}.json")
HC = f"{ST} --parts hcompare {TH} --hc_chains 16 --hc_sweeps 20000 --hc_burn 2000 --traces 2000"
for f, nm in ((1, "hc_h1"), (0.5, "hc_h2"), (0.25, "hc_h4")):
    J.run(R, nm, f"{HC} --h_factor {f} --out {{o}}.json")
J.run(R, "hc_h1_prior", f"{HC} --h_factor 1 --hc_init prior --seed 23 --out {{o}}.json")
GH = f"{ST} --parts ghmc {TH} --ghmc_chains 16 --ghmc_steps 240000 --ghmc_burn 24000 --ghmc_every 10 --traces 2000"
J.run(R, "ghmc_mode", f"{GH} --hc_init mode --seed 21 --out {{o}}.json")
J.run(R, "ghmc_prior", f"{GH} --hc_init prior --seed 22 --out {{o}}.json")
O = "results/review"
J.run(R, "hc_summary", f"{ST} --parts hsummary --h_inputs {O}/hc_h1.npz,{O}/hc_h2.npz,{O}/hc_h4.npz --h_ref {O}/ghmc_mode.npz,{O}/ghmc_prior.npz --out {{o}}.json",
      after=("hc_h1", "hc_h2", "hc_h4", "ghmc_mode", "ghmc_prior"))
J.run(R, "init_summary", f"{ST} --parts hsummary --h_inputs {O}/hc_h1_prior.npz --h_ref {O}/hc_h1.npz --out {{o}}.json", after=("hc_h1", "hc_h1_prior"))
J.run(R, "ghmc_init_summary", f"{ST} --parts hsummary --h_inputs {O}/ghmc_prior.npz --h_ref {O}/ghmc_mode.npz --out {{o}}.json", after=("ghmc_mode", "ghmc_prior"))
J.run(R, "sampler_diag", f"{ST} --parts diag --diag_inputs {O}/ghmc_mode_traces.npz,{O}/ghmc_prior_traces.npz,{O}/hc_h1_traces.npz,{O}/hc_h2_traces.npz,"
      f"{O}/hc_h4_traces.npz --out {{o}}.json", after=("hc_h1", "hc_h2", "hc_h4", "ghmc_mode", "ghmc_prior"))
J.run(R, "sigma_bound", f"{ST} {TH} --parts sigma --out {{o}}.json")
SM = f"{ST} --J 10 --K 10"
J.run(R, "small10", f"{SM} --parts learn --methods sampling --out {O}/small10_learn.json > {O}/small10_learn.log 2>&1 && "
      f"TS=$($JPY -c \"import json;print(','.join('%.6f' % v for v in json.load(open('{O}/small10_learn.json'))['learn']['sampling']['theta']))\") && "
      f"{SM} --parts ghmc --ghmc_chains 16 --ghmc_steps 240000 --ghmc_burn 24000 --ghmc_every 10 --theta $TS --hc_init mode --seed 31 --out {O}/small10_ghmc.json && "
      f"for f in 1 0.5 0.25; do {SM} --parts hcompare --theta $TS --hc_chains 16 --hc_sweeps 20000 --hc_burn 2000 --h_factor $f --seed 32 "
      f"--out {O}/small10_hc_$f.json || exit 1; done && {SM} --parts hsummary --h_inputs {O}/small10_hc_1.npz,{O}/small10_hc_0.5.npz,{O}/small10_hc_0.25.npz "
      f"--h_ref {O}/small10_ghmc.npz --out {{o}}.json")
J.write("review.txt")

# ---------------- the LGP side of the SLGP comparison (Appendix L; slgp_comparison/, its own vendored runner) ----------------
J = Jobs()
W = '"$CUDA_VISIBLE_DEVICES:0,1"'                       # the comparison's job runner on this job's GPU (no core pinning unless SLGP_PIN=1)
J.add("slgp_sinus_gp", f"JAX_PY=$JPY $JPY sinusoid/run_gp.py --workers {W}", where=SLGP)
J.add("slgp_happy_gp", f"JAX_PY=$JPY $JPY redshift/run_gp.py --workers {W}", where=SLGP)
for part in ("stationary", "full_es", "full_noes"):
    J.add(f"slgp_meteo_gp_{part}", f"JAX_PY=$JPY GPU=$CUDA_VISIBLE_DEVICES sh meteo/run_gp.sh {part}", where=SLGP)
J.write("slgp_gpu.txt")
