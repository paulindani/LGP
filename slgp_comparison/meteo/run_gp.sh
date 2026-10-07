#!/bin/sh
# Our GP on the SLGP paper's meteo split: train = the 26 stations outside canton Bern (9,490 daily means, 26 distinct inputs), test =
# the 3 Bern stations (1,095 rows). Split files: runs/data/meteo/ (meteo/export_split.py, meteo/make_es_splits.py).
#   stationary  the vanilla model of the paper's Section 4: no encoder, ARD Matern-5/2 on the three z-scored inputs (length scales
#               learned) and Matern-5/2 on the response (SLGP's smoothness), fixed KDE transform, K = 100 modes, J = 1000 k-means
#               anchors (only 26 distinct inputs: the other anchors sit on duplicates), one batch, 2 burn-in + 4 collection sweeps,
#               no validation set: 1000 cosine steps on all 9,490 training rows, the rows SLGP sees. Seeds s: init_seed 101+s,
#               nys_seed s. File meteo_bern_raw3.npz.
#   full_es     the deep model (SDSS configuration of the paper's Table 3: 6x64 encoder, Gibbs kernel, u-warp 6, ell_y head, full
#               bandwidth, J = 1000, K = 100) with early stopping on the 3 held-out training stations of split k (--keep_val);
#               splits k = 0..4 x seeds s = 0..2, init_seed 101+s, enc_seed 1101+s, nys_seed s. Files split<k>_mg.npz.
#   full_noes   ablation: the same deep model on all 26 stations, NO early stopping (1000 steps, final point scored), seed 0.
#               File meteo_bern_raw3_mg.npz (the median-gap step sets longitude's scale to exactly 0 there: equal median
#               temperature on both sides of the median longitude).
# Outputs: runs/meteo/gp/<variant>[_split<k>]_s<seed>.{json,log} and _pred.npz (the runner's --pred_out export).
# Env: JAX_PY (python with jax, default python), GP_RUNNER (default vendor/spectral_runner_nystrom.py), GPU (CUDA device, default 0),
#      PIN_CORES (default 2*GPU,2*GPU+1; pinned only with SLGP_PIN=1), SEEDS (default: 0-4 stationary, 0-2 full_es, 0 full_noes), SPLITS (full_es, default 0-4).
# Usage: [GPU=0] meteo/run_gp.sh stationary|full_es|full_noes
set -e
EXP=$(cd "$(dirname "$0")/.." && pwd)
PY=${JAX_PY:-python}
RUNNER=${GP_RUNNER:-$EXP/vendor/spectral_runner_nystrom.py}
GPU=${GPU:-0}; CORES=${PIN_CORES:-$((2 * GPU)),$((2 * GPU + 1))}; T=$(echo "$CORES" | awk -F, '{print NF}')
unset LD_LIBRARY_PATH                                                                     # a system CUDA path can break the pip CUDA wheels
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T \
       MKL_NUM_THREADS=$T NUMEXPR_NUM_THREADS=$T
V=${1:?usage: run_gp.sh stationary|full_es|full_noes}
D=$EXP/runs/data/meteo
O=$EXP/runs/meteo/gp; mkdir -p "$O"
DEEP="--width 64 --depth 6 --elly_head --bw_full --gibbs --u_warp 6 --j_feat 1000 --m_modes 100 --burn 1 --collect 2 --chains 4
      --refresh_early_every 1 --refresh_early_until 10 --refresh_velocity resample --b_steps 1000"
run() {  # name, runner arguments
  N=$O/$1; shift
  [ -f "$N.json" ] && { echo "exists: $N.json"; return; }
  ${SLGP_PIN:+taskset -c "$CORES"} "$PY" -u "$RUNNER" --dataset meteo "$@" --pred_out "${N}_pred.npz" --out "$N.json" > "$N.log" 2>&1
  grep RESULT "$N.log"
}
case $V in
  stationary)
    for s in ${SEEDS:-0 1 2 3 4}; do
      run stationary_s$s --target_npz "$D/meteo_bern_raw3.npz" --no_enc --learn_ell_x --fixed_transform --nu_x 2.5 --nu_m 2.5 \
          --m_modes 100 --j_feat 1000 --n_batches 1 --burn 2 --collect 4 --chains 4 --b_steps 1000 --val_frac 0 \
          --init_seed $((101 + s)) --nys_seed $s
    done ;;
  full_es)
    for k in ${SPLITS:-0 1 2 3 4}; do for s in ${SEEDS:-0 1 2}; do
      run full_es_split${k}_s$s --target_npz "$D/split${k}_mg.npz" $DEEP --keep_val \
          --init_seed $((101 + s)) --enc_seed $((1101 + s)) --nys_seed $s
    done; done ;;
  full_noes)
    for s in ${SEEDS:-0}; do
      run full_noes_s$s --target_npz "$D/meteo_bern_raw3_mg.npz" $DEEP --val_frac 0 \
          --init_seed $((101 + s)) --enc_seed $((1101 + s)) --nys_seed $s
    done ;;
  *) echo "unknown variant $V"; exit 1 ;;
esac
