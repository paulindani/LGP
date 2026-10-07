#!/bin/sh
# Few-minute check of an installation: every model family and every check of the paper on tiny budgets, through the same job runner
# (every visible GPU, one job per GPU; one GPU is enough), then one SLGP fit when SLGP_ENV points at the R environment.
# Needs the small data sets: PARTS="sinus photoz" sh reproduce/prepare_data.sh, and the TabPFN-3.5 weights (PARTS=tabpfn).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
PY=${JAX_PY:-python}
rm -rf reproduce/jobs/smoke_state lgp/results/smoke
$PY reproduce/make_jobs.py --smoke
$PY lgp/scripts/gpu_queue.py reproduce/jobs/smoke.txt ${GPUS:+--gpus "$GPUS"}
fail=0
for f in reproduce/jobs/smoke_state/*.done reproduce/jobs/smoke_state/*.fail; do [ -e "$f" ] || continue
  n=$(basename "$f"); case $n in *.fail) echo "FAILED: ${n%.fail} (log: reproduce/jobs/smoke_state/${n%.fail}.log)"; fail=1 ;; esac; done
grep -h "^RESULT" lgp/results/smoke/*.log 2>/dev/null | cut -c1-160
grep -h "^\[quad prod\] test NLL\|^\[budget\]\|stable obs\|^\[diag\].*vs\|^\[sigma\]" lgp/results/smoke/*.log 2>/dev/null | cut -c1-200
if [ -n "$SLGP_ENV" ]; then
  cd slgp_comparison
  [ -f runs/data/sinusoid/seed42/sinus400_test0.1_noval_raw1.npz ] || REPO_ROOT="$ROOT/lgp" sh sinusoid/make_splits.sh
  mkdir -p runs/smoke
  SLGP_CORES=0,1 $PY slgp/slgp_runner.py smoke --target_npz runs/data/sinusoid/seed42/sinus400_test0.1_noval_raw1.npz --n_train_max 0 \
      --version cran --mat_param inf --interp nothing --y_lo -2.5 --y_hi 2.5 --ell 0.15,0.075 --sigma2_mult 100 --method Laplace --ndraws 50 \
      --checks 1 --grid_check 2801 --out runs/smoke/slgp_laplace.json > runs/smoke/slgp_laplace.log 2>&1 || { echo "FAILED: SLGP (runs/smoke/slgp_laplace.log)"; fail=1; }
  grep -h "^RESULT" runs/smoke/slgp_laplace.log | cut -c1-160
  cd "$ROOT"
fi
[ $fail = 0 ] && echo "SMOKE TEST PASSED" || { echo "SMOKE TEST FAILED"; exit 1; }
