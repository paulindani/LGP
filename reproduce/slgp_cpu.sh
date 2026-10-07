#!/bin/sh
# Appendix L, the SLGP side: the authors' R package (CRAN SLGP 2.0.0) on CPU cores, as resumable job queues of slgp_comparison/
# (common/jobs.py: wall-clock limits and peak memory recorded; no core pinning unless SLGP_PIN=1).
#   SLGP_ENV     the R environment with rstan and SLGP (required)
#   SLGP_SLOTS   parallel R jobs of two cores each (default 4); JAX_PY: python with numpy / scipy / psutil
# The published paper's own package build (meteo: reproduction of its saved model and grid objective) is optional: install it as
# described in slgp_comparison/README.md; the steps that need it are skipped when it is absent.
set -e
: "${SLGP_ENV:?set SLGP_ENV to the R environment with rstan and SLGP 2.0.0}"
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT/slgp_comparison"
PY=${JAX_PY:-python}; export SLGP_ENV
W=""; i=0; while [ $i -lt ${SLGP_SLOTS:-4} ]; do W="$W $((2 * i)),$((2 * i + 1))"; i=$((i + 1)); done; W=${W# }
$PY sinusoid/run_slgp.py --workers "$W"
$PY redshift/run_slgp.py --workers "$W"
# meteo: the paper's saved models and their refits (CRAN build), the station-grouped CV of the length scales, NUTS diagnostics
SLGP_CORES=0,1 slgp/slgp_env.sh meteo/reproduce_published.R --version cran --mcmc 1
for r in 1:275 276:550 551:825 826:1100; do SLGP_CORES=0,1 slgp/slgp_env.sh meteo/clean_select.R --version cran --rows $r; done
SLGP_CORES=0,1 slgp/slgp_env.sh meteo/clean_select.R --version cran --final 1 --mcmc 1
SLGP_CORES=0,1 slgp/slgp_env.sh meteo/nuts_diag.R --iter 1000 --chains 2
if [ -d "$($SLGP_ENV/bin/Rscript -e 'cat(R.home())')/slgp-dev" ]; then
  SLGP_CORES=0,1 slgp/slgp_env.sh meteo/reproduce_published.R --version dev --mcmc 1
  SLGP_CORES=0,1 slgp/slgp_env.sh meteo/grid_objective.R --version dev --rows 1:550
  SLGP_CORES=0,1 slgp/slgp_env.sh meteo/grid_objective.R --version dev --rows 551:1100
  $PY meteo/analyze_grid.py
fi
echo SLGP_CPU_DONE
