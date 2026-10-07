# Scalable Logistic Gaussian Process Density Regression with Kinetic Langevin Sampling: code

This repository reproduces every number, table and figure of the paper. It contains the model, the baselines, the data pipelines, the
experiment definitions and the scripts that turn the outputs into the paper's tables.

```
lgp/                     the model and everything around it
  spectral_runner_nystrom.py   the logistic-GP density regression (Nystrom features, spectral response axis, SMS-UBU latent sampling,
                               Fisher-identity hyperparameter gradients; the vanilla model with --no_enc --learn_ell_x)
  tabpfn_runner.py             TabPFN-3.5 baseline (exact bar-distribution scoring; --stable_obs: float64 re-scoring of the observation's bar)
  tabicl_runner.py             TabICL-2 baseline
  flow_spline_runner.py        Flow-Spline baseline (conditional neural spline flow of the Izbicki & Rodrigues benchmark)
  crps_ensemble_runner.py      CRPS-ensemble baseline
  common_data.py, data/, algorithms/   split loader, target transform, metrics, the Flow-Spline model
  tools/                       data set builders, the small controlled-problem study (tools/small_lgp_study.py), analysis scripts
  scripts/gpu_queue.py         the job runner: one job per GPU at a time, every available GPU, resumable
  scripts/make_seed_splits.sh  split files of one split seed
slgp_comparison/         Appendix L: comparison with spatial logistic Gaussian processes (R package SLGP); see its own README.md
reproduce/
  prepare_data.sh        downloads the data and builds every split file
  make_jobs.py           writes the job files: jobs/main.txt (Tables 1-2), jobs/review.txt (Appendix I), jobs/slgp_gpu.txt (Appendix L,
                         our model), jobs/smoke.txt (installation check)
  slgp_cpu.sh            Appendix L, the SLGP side (R / Stan on CPU cores)
  summarize.sh           the tables and numbers of the paper from the outputs
  smoke_test.sh          a few-minute end-to-end check of an installation
```

## 1. Installation

**Hardware.** One NVIDIA GPU with 32 GB is enough for every experiment (the paper used an RTX 5090; the DESI runs peak at about 21 GB). With
several GPUs the job runner uses all of them, one job per GPU; jobs on the same GPU always run one after the other. Host memory: 64 GB
(DESI); disk: about 30 GB (the DESI catalogue is 9.4 GB). The SLGP comparison needs CPU cores (two per job) and up to 44 GB per job.

**Python** (3.11 or later) with JAX on CUDA, and PyTorch for the transformer baselines:

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions we used: `jax[cuda13]` 0.11, equinox, optax, numpy, scipy, fitsio (DESI), and torch 2.14 with
`tabpfn` 9.0 and `tabicl` for the baselines. JAX and PyTorch may live in different environments: set `JAX_PY` and `TORCH_PY` to the two
interpreters (default: `python` for both).

**R** (only for Appendix L, the SLGP baseline): R 4.5 with rstan and the CRAN package `SLGP` 2.0.0. With conda:

```bash
conda create -p ./slgp-r -c conda-forge --override-channels r-base=4.5 r-rstan r-rstantools r-stanheaders r-bh r-rcppeigen \
    r-rcppparallel r-mvnfast r-dicedesign r-goftest r-remotes r-jsonlite r-truncnorm r-codetools compilers make
curl -LO https://cran.r-project.org/src/contrib/SLGP_2.0.0.tar.gz && ./slgp-r/bin/R CMD INSTALL SLGP_2.0.0.tar.gz
export SLGP_ENV=$PWD/slgp-r
```

**CPU threads.** Every job caps its thread pools at `THREADS` (default 16); set it lower on a shared machine.

## 2. Smoke test (about 15 minutes)

```bash
PARTS="sinus photoz" sh reproduce/prepare_data.sh      # the small data sets only
sh reproduce/smoke_test.sh
```

The smoke test runs each code path for a few steps (about 15 minutes on one GPU, most of it the deep model on the 75,000 Happy
galaxies): the vanilla and the deep model, with the prediction-budget, quadrature and
production-state checks; TabPFN-3.5 with the stable re-scoring; TabICL-2; Flow-Spline; the CRPS ensemble; and the sampler study with
retained draws and the rank-normalised diagnostics. It also runs one SLGP fit when `SLGP_ENV` is set. It uses every visible GPU, one job per
GPU, and works with one GPU.

## 3. Data

```bash
sh reproduce/prepare_data.sh
```

The script builds:
- **Happy and Teddy** (Beck et al. 2017): from `github.com/COINtoolbox/photoz_catalogues`, with sample A as the training set and samples B,
  C and D as test sets.
- **SDSS DR18**: the 500,000-galaxy sample of Izbicki & Rodrigues, in four 90/10 splits.
- **DESI DR1 BGS Bright**: built from the public `zpix-main-bright.fits` catalogue, in four 90/10 splits.
- **Bimodal sinusoid**: four splits of one 20,000-row sample.
- **TabPFN-3.5 weights.**
- **Appendix L data**: the sinusoid samples of seeds 42-45, nested Happy subsets, and the MeteoSwiss data of the SLGP paper.

Every input is prepared with training statistics only: one magnitude and four colours, median-gap scaled, with five log per-feature error
columns, soft-clipped (paper, Appendix F). `PARTS` selects steps, and finished outputs are skipped.

## 4. Running the experiments

```bash
python reproduce/make_jobs.py
python lgp/scripts/gpu_queue.py reproduce/jobs/main.txt        # Tables 1 and 2: four seeds of our model, TabPFN-3.5 and the baselines
python lgp/scripts/gpu_queue.py reproduce/jobs/review.txt      # Appendix I: sampler validation, ablations, audits
python lgp/scripts/gpu_queue.py reproduce/jobs/slgp_gpu.txt    # Appendix L, our model
sh reproduce/slgp_cpu.sh                                       # Appendix L, SLGP (R / Stan on CPU cores; SLGP_SLOTS parallel jobs)
sh reproduce/summarize.sh                                      # the tables -> reproduce/output/
```

`gpu_queue.py` takes the GPUs from `nvidia-smi`, or `--gpus "0 2"`. Each GPU runs one job at a time, and jobs with `after=` wait for their
dependencies. A job's output goes to `lgp/results/<group>/<name>.{json,log}`, and its queue record to `reproduce/jobs/<file>_state/`.
Rerunning a queue skips finished jobs (`--retry_failed` reruns failed ones). The three GPU queues can share the GPUs only if they are given
disjoint `--gpus`; otherwise run them one after the other.

**Cost on one RTX 5090.** These are the measured times; with several GPUs they divide by the GPU count.

| job file | jobs | GPU time | the longest jobs |
|---|---|---|---|
| `main.txt` | 123 | about 45 h | DESI GP (2.2-2.5 h each), DESI TabICL-2 (3.4 h), DESI Flow-Spline (4.1 h), DESI TabPFN-3.5 (30-40 min each) |
| `review.txt` | 57 | about 35 h | DESI audit and ablations (2-3 h each), h/4 sampler run (2.6 h), GHMC references (0.5-1 h each) |
| `slgp_gpu.txt` | 5 | about 6 h | the 12 sinusoid and 10 Happy fits (7-19 min each) |
| `slgp_cpu.sh` | | about 100 CPU-core-h (2 cores per job) | the sinusoid searches at N = 2,000 (about 9 CPU-h each), NUTS on the sinusoid (about 7 h per fit) |

## 5. From outputs to the paper

`sh reproduce/summarize.sh` prints and saves each table to `reproduce/output/`:

| paper | source |
|---|---|
| Table 1 (sinusoid, four seeds) | `lgp/results/seeds/sinus*_*_seed*.json`, via `tools/summarize_seeds.py` |
| Table 2 (photo-z, four seeds) | `lgp/results/seeds/{happyAB,teddyAB,sdss,desi}_*_seed*.json`, via `tools/summarize_seeds.py`; DESI CRPS ensemble: `desi_crps_run{0..4}` |
| Section 7 paired GP minus TabPFN differences, bootstrap intervals | `tools/paired_diff.py` on the `*_rows.npz` of `results/review` |
| Table 3 (cost) | the `seconds` field of the seed-0 JSONs |
| App. I, sampler validation (h, h/2, h/4, GHMC; R-hat, ESS) | `results/review/hc_summary.json`, `sampler_diag.json`, `init_summary.json`, `ghmc_init_summary.json`, `small10*.json`, `sigma_bound.json` |
| App. I, Table 4 (sampling vs MAP vs Laplace) | `results/review/small_lgp_seed*.json` (`learn`), `small_lgp_h2_seed*.json` (learning at h/2) |
| App. I, transform-only, matched DESI, learning curve | `results/review/*_zero_field.json`, `desi_gp_n*.json` |
| App. I, prediction budget, quadrature audit, field norms | the `eval_budgets`, `quad_audit`, `quad_prod` and `field_norm` entries of `results/review/*_gp_audit.json`, `*A{C,D}_gp.json` |
| App. I, TabPFN-3.5 scoring audit | the `stable_obs` entries of `results/review/*tabpfn35*.json` |
| App. I, conditional calibration | `tools/conditional_calibration.py` on the `*_rows.npz` |
| App. I, covariate shift | `results/review/{happy,teddy}A{C,D}_*.json`; support counts, in-support differences and PIT check: `tools/shift_support.py` on the `*_rows.npz` (run by `summarize.sh`) |
| App. I, representation checks | `results/review/happyAB_{K50,K200,cells200,J500,J2000}.json` |
| App. I, evaluation audit (CRPS ensemble, Flow-Spline) | `results/seeds/desi_crps_run*.json`, `results/review/desi_crps_norange.json`, `sdss_flow_spline_exact.json` |
| App. J (training curves, warps) | the `trajectory` and `hyper` entries of the seed JSONs |
| App. L (Tables 5-6, Figures 2-3) | `slgp_comparison/reported/`, written by `slgp_comparison/{meteo,sinusoid,redshift}/compare.py` and `meteo/plot.py` |
| Figure 1 | an illustration of the vanilla model on the sinusoid (`sinus400_gp_seed0` with `--save_pred`); its plotting script is not part of this repository |

## 6. Notes

- **Determinism.** The runs are seeded, but GPU reductions are not bit-reproducible. Repeated runs agree to the reported seed standard
  deviations; on DESI, two of five CRPS-ensemble runs with identical settings diverge (paper, Appendix I).
- **Precision.** Our model runs in single precision on the GPU. The controlled-problem study runs in double precision.
- **TabPFN-3.5.** Its weights are released for research and evaluation use only (see the model card). With `--stable_obs`, the runner also
  reports the stable float64 re-scoring of the bar that holds each observation (Appendix I).
- **SLGP comparison.** `slgp_comparison/` is self-contained. It has its own copy of our runner (`vendor/`) and its own job runner, and does
  not pin cores unless `SLGP_PIN=1`. Its README documents the protocol and every deviation.
