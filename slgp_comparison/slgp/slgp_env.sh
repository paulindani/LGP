#!/bin/sh
# Run an R script of the SLGP baseline in the slgp-r conda env: cd into the script's folder, conda toolchain on PATH (rstan
# compiles Stan models at run time), no system CUDA LD_LIBRARY_PATH, slgp_Makevars.runtime (next to this file) for that compilation, BLAS/OpenMP
# threads capped and the process pinned to SLGP_CORES (default 0-3; shared box).
# Usage: slgp/slgp_env.sh <path/to/script.R> [--key value ...]      env: SLGP_ENV (default ~/anaconda3/envs/slgp-r), SLGP_CORES
E=${SLGP_ENV:-$HOME/anaconda3/envs/slgp-r}
CORES=${SLGP_CORES:-0-3}
N=$(echo "$CORES" | awk -F'[-,]' '{ if (NF == 2 && index($0, "-")) print $2 - $1 + 1; else print NF }')
HERE=$(cd "$(dirname "$0")" && pwd)
S=$1; shift
cd "$(dirname "$S")" || exit 1
exec env -u LD_LIBRARY_PATH PATH="$E/bin:$PATH" OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N \
  MAKEFLAGS=-j$N SLGP_NCORES=$N R_MAKEVARS_USER="$HERE/slgp_Makevars.runtime" ${SLGP_PIN:+taskset -c "$CORES"} "$E/bin/Rscript" "$(basename "$S")" "$@"
