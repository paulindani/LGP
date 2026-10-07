# Comparison with Spatial Logistic Gaussian Processes (SLGP)

Supplementary code for the appendix section "Comparison with spatial logistic Gaussian processes". It compares our logistic-GP
density regression ("LGP") with the SLGP of Gautier and Ginsbourger, run with the authors' own R package, on three problems:

1. **Swiss temperatures**: the SLGP paper's application (arXiv 2110.02876, Section 4.3), with its station split.
2. **Bimodal sinusoid**: the synthetic problem of the paper's Table 1, where the true conditional density is known.
3. **Happy A→B scaling curve**: one photometric-redshift benchmark on nested training subsets, under a declared compute budget.

The folder is self-contained, except for three files of the repository's `lgp/` folder (see [Dependencies](#dependencies)).
In the submission it is driven by `../reproduce/slgp_cpu.sh` (SLGP) and `../reproduce/jobs/slgp_gpu.txt` (our model). Every number in the appendix section comes from a file in `reported/`; the commands below
regenerate them.

| appendix item | script | output |
|---|---|---|
| Swiss temperatures: table (NLL, CRPS, RMSE, per-station NLL, paired Δ) and the costs in the text | `meteo/compare.py` | `reported/meteo_summary.json`, `reported/meteo_table.tex`, `reported/meteo_rows.npz` |
| Swiss temperatures: figure of the predictive densities | `meteo/plot.py` | `reported/figures/meteo_densities.{pdf,png}` |
| Swiss temperatures: reproduction of the paper's saved model; station-CV length scales | `meteo/reproduce_published.R`, `meteo/clean_select.R` | `runs/meteo/reproduce_published_*.json`, `clean_select_cran_k6.json` |
| Swiss temperatures: "the saved grid objective follows the training posterior at the MAP (Spearman 0.96)" | `meteo/grid_objective.R`, `meteo/analyze_grid.py` | printed |
| Bimodal sinusoid: table (NLL, excess NLL, H², CRPS, PIT-KS, paired Δ, times) | `sinusoid/compare.py` | `reported/sinusoid_summary.json`, `reported/sinusoid_table.tex` |
| Happy: scaling figure and the numbers in the text | `redshift/compare.py` | `reported/redshift_summary.json`, `reported/redshift_table.tex`, `reported/figures/redshift_scaling.{pdf,png}` |

## Layout

```
README.md     this file
vendor/       the GP code the runs used: spectral_runner_nystrom.py, common_data.py and the two helpers they import: an earlier
              version of ../lgp/spectral_runner_nystrom.py with two extra options (--pred_out, --keep_val) and the same model.
              See vendor/README.md
slgp/         SLGP: slgp_runner.py (split file in, exact scores + export out), slgp_fit.R, slgp_common.R (fit, exact scoring from
              the coefficients), slgp_env.sh + slgp_Makevars.runtime (runs R in the slgp-r env), check_install.R (install check)
common/       paths.py (paths and environment variables), jobs.py (resumable job queue: core pinning, time limits, peak memory),
              select_slgp.py/.R (SLGP search on held-out training rows), metrics.py (scores and seed mixtures)
meteo/        Swiss temperatures: fetch_data.sh, export_split.py, make_es_splits.py, run_gp.sh, reproduce_published.R,
              clean_select.R, grid_objective.R, analyze_grid.py, meteo_common.R, compare.py, plot.py
sinusoid/     make_splits.sh, run_gp.py, run_slgp.py, compare.py
redshift/     make_subsets.py, run_gp.py, run_slgp.py, compare.py
reported/     the numbers and figures of the appendix section
runs/         (created when run, not distributed) split files, runner outputs, job records
```

## Dependencies

**Inside this folder.** Everything the experiments run: `vendor/` (our GP), `slgp/` (SLGP), `common/` and the per-experiment
scripts. Our GP runs from `vendor/`; to use another copy of `spectral_runner_nystrom.py` instead, set `GP_RUNNER`; it must have
the options `--pred_out` and `--keep_val`.

**From `../lgp/`**, found under `REPO_ROOT` (default: the `lgp/` folder next to this one; `../reproduce/prepare_data.sh` builds the
split file below).

| file | used by |
|---|---|
| `tools/make_sinusoid_dataset.py` (the generator of Table 1) | `sinusoid/make_splits.sh` |
| `tools/rescale_features_by_median_gap.py` (imports `data/target_transform.py`) | `meteo/export_split.py`, `meteo/make_es_splits.py` |
| `datasets/happy_A_test_B_raw10_mg_logerrcols_soft5.npz` (the Happy A→B split of Table 2; built by `tools/make_photoz_ab_split.py`) | `redshift/make_subsets.py` (or `--src`) |

**Downloaded.** `meteo/fetch_data.sh` fetches the SLGP paper's data and saved models from its repository
(`github.com/AthenaisGautier/ContinuousLogisticGaussianRandomFields`, commit `fcd93e4`) into `meteo/data/`.

**Environments.**

- **Python with JAX**, set as `JAX_PY` (default `python`), for our GP: the environment of the project's GP runner (used here: jax
  0.11.1, equinox 0.13.8, optax, numpy, scipy).
- **Any Python 3** with numpy, scipy, matplotlib and psutil for everything else: the drivers, the job queue, the SLGP runner's
  Python side and the comparison scripts.
- **R in the conda env `slgp-r`** (`SLGP_ENV`, default `~/anaconda3/envs/slgp-r`). It holds two builds of the authors' package:
  CRAN `SLGP` 2.0.0 (the package paper, arXiv 2609.33827), and the build the published paper ran (`SLGP-package@bcbc19f`,
  0.0.0.9000) in `<R.home>/slgp-dev`. One-time set-up (conda-forge, R 4.5):

  ```bash
  conda create -n slgp-r -c conda-forge --override-channels --strict-channel-priority r-base=4.5 r-rstan r-rstantools r-stanheaders \
    r-bh r-rcppeigen r-rcppparallel r-mvnfast r-dicedesign r-goftest r-remotes r-jsonlite r-truncnorm r-codetools \
    r-tidyverse r-viridis r-ggrepel r-cowplot r-gridextra r-maps r-scales compilers make
  E=~/anaconda3/envs/slgp-r; export PATH=$E/bin:$PATH        # the conda compilers must be on PATH (also at run time)
  R CMD INSTALL SLGP_2.0.0.tar.gz                            # https://cran.r-project.org/src/contrib/SLGP_2.0.0.tar.gz
  # paper build: github.com/AthenaisGautier/SLGP-package at bcbc19f3a7, with src/*.o *.dll removed, the Windows-only "-Wa,-mbig-obj"
  # lines dropped from ./configure, and the two old-syntax arrays of inst/stan/likelihoodComposed.stan written as array[...] int
  R CMD INSTALL --library=$E/lib/R/slgp-dev SLGP-package-bcbc19f3a7
  slgp/slgp_env.sh slgp/check_install.R                      # reproduces the package paper's quakes example
  ```

  Every R script runs through `slgp/slgp_env.sh <script.R> [--key value ...]`. It puts the env's toolchain on `PATH`, unsets
  `LD_LIBRARY_PATH`, caps BLAS / OpenMP threads, pins to `SLGP_CORES` (default 0-3) and supplies `slgp_Makevars.runtime` for
  rstan's run-time Stan compilation.

Hardware of the reported runs: the temperature and Happy runs (2026-10-05/06) on NVIDIA A100-SXM4-40GB GPUs and AMD EPYC 7F72 CPUs,
shared with other users; the sinusoid runs and the Happy search and checks of the 2026-10-06 revision on one RTX 5090 and Intel Xeon
Gold 6530 cores (two per SLGP job). The paper's main tables used one RTX 5090. The timings compare R/Stan on CPU cores with JAX on a
GPU: they are system-level costs, not algorithmic speed-ups.

## Reproducing

Run from this folder. Outputs go to `runs/`; the `compare.py` and `plot.py` scripts write `reported/`. The job queues
(`run_gp.py`, `run_slgp.py`) skip finished jobs, so a stopped run resumes with the same command. Several processes can share one
queue: start another one with other `--workers`. Worker specs:
- GPU queues: `gpu:cores` items, e.g. `"0:0,1 1:2,3"`.
- CPU queues: core lists, e.g. `"4,5 6"`. NUTS jobs need a 2-core slot.

**1. Swiss temperatures** (train on the 26 stations outside canton Bern: 9,490 days but only 26 distinct inputs; test on the 3 Bern
stations: 1,095 days):

```bash
sh meteo/fetch_data.sh
python meteo/export_split.py        # runs/data/meteo/meteo_bern_raw3.npz (+ _mg): all 26 stations
python meteo/make_es_splits.py      # runs/data/meteo/split{0..4}_mg.npz: split k holds out its own 3 training stations as val

# SLGP: the paper's saved models with its package build, refits, NUTS; length scales by station-grouped 6-fold CV
slgp/slgp_env.sh meteo/reproduce_published.R --version dev --mcmc 1
slgp/slgp_env.sh meteo/reproduce_published.R --version cran --mcmc 1
for r in 1:275 276:550 551:825 826:1100; do slgp/slgp_env.sh meteo/clean_select.R --version cran --rows $r; done
slgp/slgp_env.sh meteo/clean_select.R --version cran --final 1 --mcmc 1
slgp/slgp_env.sh meteo/grid_objective.R --version dev --rows 1:550; slgp/slgp_env.sh meteo/grid_objective.R --version dev --rows 551:1100
python meteo/analyze_grid.py

# LGP: stationary (5 seeds), full model with early stopping (5 splits x 3 seeds), full model without early stopping (seed 0)
JAX_PY=... GPU=0 meteo/run_gp.sh stationary
JAX_PY=... GPU=0 meteo/run_gp.sh full_es
JAX_PY=... GPU=0 meteo/run_gp.sh full_noes

python meteo/compare.py && python meteo/plot.py
```

**2. Bimodal sinusoid** (x ~ U(−1, 1), y = x ± sin(x/0.15) + N(0, 0.1²); seeds 42–45 each draw a new 20,000-row pool; nested
training sets of 400 / 2,000 / 10,000 rows, 2,000 test rows per seed; seed 42 is Table 1's split):

```bash
sh sinusoid/make_splits.sh
JAX_PY=... python sinusoid/run_gp.py --workers "0:0,1"
python sinusoid/run_slgp.py --workers "2,3 4,5 6,7"
python sinusoid/compare.py
```

- **LGP:** Table 1's vanilla recipe on every split.
- **SLGP:** Gaussian kernel, the exact basis scheme (the model that is fitted is the model that is scored), response support [−2.5, 2.5].
  - Package-default MAP at every n.
  - Search at n = 400 and 2,000 (n = 10,000 reuses the 2,000 selection): ℓ_t {0.03 … 0.3} × ℓ_x {0.025 … 0.15} × σ² {1 … 10,000} × the
    heuristic, one job per σ² multiplier, merged by `common/merge_selection.py` (which flags a selection on the grid boundary).
  - Tuned MAP and Laplace at every n, NUTS at n = 400; every fit re-scored on 2,801 and 5,601 response points; the Laplace and NUTS fits
    carry the checks of `slgp/slgp_checks.R` (`--checks 1`).
- **Metrics:** the scores; the held-out excess NLL over the true density on the same rows (a finite-sample score: against the
  bounded-support SLGP the population KL divergence from the Gaussian-mixture truth is infinite); the number of test rows outside the
  SLGP support; the binned squared Hellinger distance H²_bin = 1 − Σ_b √(P_b Q_b) over the bins of the split's shared grid plus the two
  tails (convention ½∫(√p − √q)²; binning can only lower it), with the same quantity on every 2nd and 4th grid point as a coarsening
  check.

**3. Happy A→B scaling** (10 inputs; A trains, 74,950 galaxies; B tests, 74,900):

```bash
python redshift/make_subsets.py     # nested subsets of A: 1k, 5k, 10k (both models), 25k and all of A (LGP); a fixed 10,000-row subset of B
JAX_PY=... python redshift/run_gp.py --workers "0:0,1"
python redshift/run_slgp.py --workers "2,3 4,5"
python redshift/compare.py
```

- **LGP:** stationary (ARD Matérn-3/2, fixed transform) and full (the paper's Happy recipe), at every n, scored on all of B and
  compared on the shared 10,000 rows.
- **SLGP:** exact basis scheme (the WNN grids do not apply to 10 inputs), support [0, 1.1 × max redshift of A].
  - Package-default MAP and Laplace.
  - Search at 1k, reused at 5k and 10k (that curve is conditional on the 1k selection; its cost is reported separately).
  - Tuned MAP and Laplace at every n; NUTS at 1k; 1,000 basis functions at 5k and 10k.
- **Records:** every run records its wall time and peak memory (`runs/happy/*/jobs/*.json`). Our GP's GPU memory was measured by
  `redshift/run_gp.py --mem_rerun 10000,74950`.

## Protocol (fixed before any test evaluation)

- **Shared rows.** Both methods see the same training rows and are scored on the same test rows. Test rows never enter preprocessing, tuning, stopping or the choice of response support.
- **Scoring.** Densities are in the target's original units, all Jacobians included. The predictive averages densities over posterior draws before taking the log. Metrics: NLL, CRPS, RMSE of the predictive mean, PIT Kolmogorov–Smirnov distance, 90% coverage, plus the CDE loss on the sinusoid.
- **SLGP scoring.** SLGP is scored from its fitted coefficients (`score_exact`): the package's basis functions are evaluated directly and each draw's normaliser numerically, by the trapezoid rule on a 1,401-point response grid; `--grid_check` re-scores on finer grids. This avoids the package's `predict()`: in 2.0.0 it errors off the quadrature grid, and in the paper's build it overstates densities by ~1%.
- **Checks** (`slgp/slgp_checks.R`, `slgp_runner.py --checks 1`): for Laplace, the package's Hessian at the mode against an independent analytic Hessian of the negative log posterior (validated by central differences) and the draws whitened by it; for NUTS, divergences, maximal trees, E-BFMI, rank-normalised R̂ and bulk / tail ESS of every coefficient and of the per-draw mean test log-density, and the test NLL of each chain; `meteo/nuts_diag.R` does the same for the temperature fits. Fitted models are saved (`--rds`: coefficients or draws and the basis).
- **SLGP configurations.**
  - **Heuristic:** the package defaults. Length scale 0.15 on every [0,1]-scaled coordinate, σ² by its heuristic, RFF with nFreq 250 (p = 500).
  - **Tuned:** a search on held-out training rows (`common/select_slgp.py`), then MAP, Laplace (1,000 draws) and NUTS (2 chains × 1,000 iterations, the paper's setting) at the selected values.
- **Why the tuned search includes σ².** SLGP's σ² heuristic sets the prior variance so that the expected prior range of the latent field is about 5; it is a prior choice, not a constraint on the fitted field. On the sinusoid (seed 42, n = 400) the best held-out NLL on training rows is +0.47 at the heuristic σ², +0.00 at 10× and −0.13 at 100×: the default prior regularises this problem too strongly. The search therefore selects (ℓ_t, ℓ_x, σ² multiplier) jointly by held-out NLL on training rows, which targets predictive density accuracy.
- **Our GP.**
  - **Stationary:** the vanilla model (`--no_enc --learn_ell_x`, fixed transform), no validation set, 1,000 cosine steps on all training rows.
  - **Full:** the paper's deep recipe for the dataset, with its early stopping.
- **Per-run limits.** SLGP MAP / Laplace: 1 h (2 h with the checks at n = 1k on Happy). SLGP search: 1.5–2 h per part. SLGP NUTS: 5 h. GP: 1 h. A run over its limit is reported as a timeout, with its stage. It is not extrapolated into a claim about what the model cannot do.
- **Uncertainty.**
  - Paired per-row differences, with a block bootstrap: ISO weeks for the temperatures, whose days are autocorrelated.
  - Seed mean ± sd.
  - Equal-weight seed mixtures.

### Deviations, recorded as they happened

- **Revision after review (2026-10-06).** Four changes, all made before the new runs were scored:
  - **Sinusoid on the exact basis scheme.** The first sinusoid runs fitted SLGP with the package's WNN grid basis and then scored the
    fitted coefficients with the exact basis functions, so the scored density was not the one the package had optimised. Every
    sinusoid fit, the search included, now uses the exact scheme. The WNN runs are superseded.
  - **Extended grids.** Six of the eight sinusoid searches had selected σ² ×1,000, the largest value of their grid, and three of the
    four n = 400 searches had selected ℓ_t = 0.15, also the largest. The grids now reach σ² ×10,000 and ℓ_t 0.3. The Happy search had
    selected ℓ_t = 0.08, the largest value of its grid; extended to ℓ_t 0.32, it selects the same point, now in the interior.
  - **Boundary selections repeated.** On the extended grid two sinusoid selections still fell on its boundary.
    - Seed 45, n = 400: ℓ_t 0.3 with σ² ×10,000. It was repeated on ℓ_t {0.3, 0.4, 0.5, 0.75} × ℓ_x {0.05 … 0.15} × σ²
      {10⁴, 3·10⁴, 10⁵} and selects ℓ_t 0.3 with σ² ×3·10⁴, now interior; the held-out NLL differs from that of ×10⁴ by 5·10⁻⁴.
    - Seed 44, n = 2,000: σ² ×10⁴. It was repeated at σ² ×3·10⁴ and ×10⁵ on the 3 × 3 neighbourhood of the selected length scales,
      because each MAP fit at these variances takes minutes.
    - The tuned fits of the affected splits were redone at the new selections (`common/merge_selection.py` over all parts).
  - **Checks.** Scorer refinement, the Laplace Hessian and whitening check, and NUTS diagnostics (`slgp/slgp_checks.R`,
    `meteo/nuts_diag.R`).
  - **No core pinning by default** (`SLGP_PIN=1` restores it).

- **Probe fits scored on test rows (2026-10-05, 15:57).** While setting up the SLGP search space, I scored four probe fits on seed 42's 2,000 test rows (n = 400, WNN): ℓ = (0.05, 0.075) at σ² ×1, and at ×10; ℓ = (0.02, 0.075) at ×1, and at ×10. They showed the σ² cap and led to adding σ² to the search. No probe score was used for any selection; the selections use held-out training rows only.

- **Sinusoid SLGP search grid widened once (2026-10-05, 16:06).**
  - The first search (seed 42, n = 400) selected the boundary of the initial grid: ℓ_x = 0.05 and σ² ×100. That grid was ℓ_t {0.03 … 0.15} × ℓ_x {0.05 … 0.2} × σ² {1, 10, 100}.
  - New grid: ℓ_x {0.025, 0.035, 0.05, 0.075, 0.1, 0.15} × σ² {1, 10, 100, 1000}. The Happy grid got σ² ×1000 as well.
  - Only held-out training rows had been used.

- **Sinusoid NUTS at n = 2,000 run for seed 42 only, and not at n = 10,000 (2026-10-05, 20:05).** At 20:05 the seed-42 fit at
  n = 2,000 had reached 300 of 1,000 warm-up iterations in 53 min. I projected about 3 h, over the 2.5 h limit, and marked the other
  three seeds and the n = 10,000 fit `skipped`. The projection was wrong: sampling ran faster than warm-up, and the seed-42 fit finished
  in 2.1 h (NLL −0.159, against −0.158 for its MAP). The skipped fits would probably have finished. To run them, delete their `skipped`
  records in `runs/sinusoid/slgp/jobs/` and rerun `sinusoid/run_slgp.py`.

### Provenance of the reported runs

- **Where they ran.** The temperature and Happy runs of 2026-10-05/06 ran in the project's development tree with the code now in
  `vendor/` and `slgp/`, on A100 GPUs and EPYC 7F72 cores; the sinusoid runs of the 2026-10-06 revision ran from this folder on one
  RTX 5090 and two Xeon Gold 6530 cores per SLGP job.
- **The full meteo model with early stopping.** Its 15 runs went through the development tree's benchmark harness, with the same command as
  `meteo/run_gp.sh full_es`. The split files `meteo/make_es_splits.py` writes are bit-identical to the harness's before the
  median-gap step, and within 3e-16 after it: that tool's KDE sums through multithreaded BLAS, so the last bit varies between runs.
  The GP computes in float32.
- **Copied, not recomputed.** The SLGP reproduction and the station CV of 2026-09-30.

## Results

All runs finished 2026-10-05/07. Full tables: `reported/*_summary.json` and `reported/*_table.tex`.
Lower NLL is better; Δ is a paired difference (block bootstrap over weeks for meteo, seed mean ± sd for the sinusoid).

**Swiss temperatures** (test NLL on the 3 Bern stations, 1,095 days):

| model | NLL | Δ vs SLGP, paper's ℓ | Δ vs SLGP, CV ℓ |
|---|---|---|---|
| SLGP, paper's ℓ, MAP (its saved model) | 3.4000 | — | +0.016 ± 0.009 |
| SLGP, station-CV ℓ, MAP | 3.3838 | −0.016 ± 0.009 | — |
| LGP, stationary (5 seeds) | **3.3812** ± 0.0001 | −0.019 ± 0.014 | −0.003 ± 0.011 |
| LGP, full, early stopping (15 runs) | 3.3949 ± 0.0154 | −0.005 ± 0.007 | +0.011 ± 0.004 |
| LGP, full, mixture of the 15 runs | 3.3826 | −0.017 ± 0.008 | −0.001 ± 0.004 |
| LGP, full, no early stopping | 3.4128 | +0.013 ± 0.019 | +0.029 ± 0.015 |

**Bimodal sinusoid** (2026-10-06 revision, exact basis scheme; mean over 4 seeds; paired NLL difference SLGP − LGP, positive = SLGP
worse; H²_bin of SLGP vs LGP in brackets):

| n | LGP excess NLL | SLGP defaults | SLGP tuned MAP | SLGP tuned NUTS | SLGP tuned Laplace |
|---|---|---|---|---|---|
| 400 | 0.233 | +0.640 ± 0.081 | −0.016 ± 0.040 (0.049 vs 0.062) | −0.008 ± 0.041 (seeds 42–44, 5–8 h/fit) | +0.652 ± 0.195 |
| 2,000 | 0.069 | +0.525 ± 0.115 | +0.008 ± 0.009 (0.019 vs 0.018) | not run | +0.537 ± 0.302 |
| 10,000 | 0.027 | +0.359 ± 0.110 | +0.008 ± 0.001 (0.009 vs 0.0065) | not run | +0.301 ± 0.194 |

- NUTS on seed 45 (σ² = 8,499) did not converge: coefficient R̂ up to 1.14, bulk ESS 12. `sinusoid/compare.py` excludes NUTS fits
  with R̂ > 1.05 and lists them under `unconverged_nuts`.
- On seeds 42–44 NUTS equals the MAP within −0.001 ± 0.005 nats. Two of those three fits reach the maximal tree depth on nearly
  every iteration.
- Laplace checks: the package's Hessian equals an independent analytic one to 3·10⁻¹⁶ in all twelve fits, and its draws whiten to
  N(0, I). The smallest eigenvalue equals the prior precision 1/σ².
- Grid refinement to 2,801 and 5,601 response points changes per-row log p by at most 7·10⁻⁴.

**Happy A→B** (test NLL on 10,000 galaxies of B; one run each):

| n | LGP full | LGP stationary | SLGP tuned MAP | SLGP tuned, 1,000 basis functions | SLGP defaults MAP |
|---|---|---|---|---|---|
| 1,000 | −1.919 | −1.893 | −1.703 | | −0.931 |
| 5,000 | −2.026 | −2.023 | −1.798 | −1.828 | −1.249 |
| 10,000 | −2.109 | −2.058 | −1.821 | −1.860 | −1.324 |
| 74,950 | −2.161 | −2.117 | | | |

Costs at 10,000 galaxies:

- SLGP MAP: 7 min of fit time and 22 GB on 2 CPU cores; with 1,000 basis functions, 24 min and 44 GB.
- SLGP NUTS at 1,000 galaxies did not finish in 2.5 h (900 of 1,000 iterations).
- LGP: 10–19 min per fit on one A100 at any n, with 4–5 GB of GPU memory.
