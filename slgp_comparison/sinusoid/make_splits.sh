#!/bin/sh
# Bimodal sinusoid splits of the comparison: seeds 42-45 of ../lgp/tools/make_sinusoid_dataset.py (the generator of Table 1),
# seed = the generating process: each seed a new 20,000-row pool with its own 2,000 test rows,
# and nested training subsets of 400 / 2,000 / 10,000 rows. Seed 42 is the repository's Table-1 split (datasets/sinus<n>_test0.1_
# noval_raw1.npz; identical up to 4e-16 with a newer numpy). Each run prints the NLL of the true density on its test rows (seed 42:
# -0.2658).
# Output: runs/data/sinusoid/seed<s>/sinus<n>_test0.1_noval_raw1.npz
# Usage: [REPO_ROOT=...] [JAX_PY=python] sinusoid/make_splits.sh      (REPO_ROOT default: ../lgp next to this folder; any python with numpy)
set -e
EXP=$(cd "$(dirname "$0")/.." && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd "$EXP/../lgp" && pwd)}
for s in 42 43 44 45; do
  ${JAX_PY:-python} "$REPO_ROOT/tools/make_sinusoid_dataset.py" --seed $s --subsets 400,2000,10000 --out_dir "$EXP/runs/data/sinusoid/seed$s"
done
