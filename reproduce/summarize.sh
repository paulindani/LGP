#!/bin/sh
# The tables and numbers of the paper from the outputs of the job files and of reproduce/slgp_cpu.sh -> reproduce/output/ (and stdout).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
PY=${JAX_PY:-python}; O=reproduce/output; mkdir -p $O
R=lgp/results/review
echo "== Tables 1 and 2: mean and sd over seeds"
$PY lgp/tools/summarize_seeds.py lgp/results/seeds --csv $O/tables_1_2.csv | tee $O/tables_1_2.txt
echo "== Section 7 and Appendix I"
$PY reproduce/summarize_review.py --results lgp/results | tee $O/appendix_I.txt
echo "== paired bootstrap intervals over test objects, seed-0 splits (GP minus TabPFN-3.5)"
for ds in happyAB teddyAB sdss desi; do
  [ -f $R/${ds}_gp_audit_rows.npz ] && [ -f $R/${ds}_tabpfn35_rows.npz ] && \
    $PY lgp/tools/paired_diff.py --a $R/${ds}_gp_audit_rows.npz --b $R/${ds}_tabpfn35_rows.npz | sed "s/^/$ds: /"
done | tee $O/paired_bootstrap.txt
echo "== covariate shift: response support, clipped and in-support scores (GP minus TabPFN-3.5)"
for ds in happyAC happyAD teddyAC teddyAD; do
  [ -f $R/${ds}_gp_rows.npz ] && [ -f $R/${ds}_tabpfn35_rows.npz ] && \
    $PY lgp/tools/shift_support.py --gp $R/${ds}_gp_rows.npz --tab $R/${ds}_tabpfn35_rows.npz --log $R/${ds}_gp.log | sed "s/^/$ds: /"
done | tee $O/covariate_shift.txt
echo "== conditional calibration within deciles of the magnitude column"
for p in "happyAB happy_A_test_B" "teddyAB teddy_A_test_B" "sdss sdss_test0.1_noval" "desi desi_bgs_test0.1_noval"; do
  set -- $p
  for m in gp_audit tabpfn35; do
    [ -f $R/$1_${m}_rows.npz ] && $PY lgp/tools/conditional_calibration.py --rows $R/$1_${m}_rows.npz \
        --split lgp/datasets/$2_raw10_mg_logerrcols_soft5.npz --by col0 | tail -3 | sed "s/^/$1 $m: /"
  done
done | tee $O/conditional_calibration.txt
echo "== Appendix L (SLGP comparison)"
cd slgp_comparison
for s in meteo/compare.py meteo/plot.py sinusoid/compare.py redshift/compare.py; do $PY $s || echo "($s: outputs missing)"; done | tee "$ROOT/$O/appendix_L.txt"
echo "wrote $O/"
