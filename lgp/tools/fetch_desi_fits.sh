#!/bin/sh
# Download the DESI DR1 main-survey bright-program HEALPix redshift catalogue (zpix-main-bright.fits, 9.4 GB, 11,020,470 rows; public, no
# account) that tools/make_desi_bgs_dataset.py --fits reads, and build the split files of the DESI benchmark from it.
# Usage: sh tools/fetch_desi_fits.sh [download dir, default datasets/uci_data/desi_bgs] [split seeds, default 0]
#   e.g. sh tools/fetch_desi_fits.sh /data/desi 0,1,2,3    (resumes an interrupted download; needs `pip install fitsio`)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
PY=${JAX_PY:-python}
DIR=${1:-datasets/uci_data/desi_bgs}; SEEDS=${2:-0}
URL=https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/zpix-main-bright.fits
mkdir -p "$DIR"
for i in 1 2 3 4 5; do curl -s -S -L -C - --retry 5 -o "$DIR/zpix-main-bright.fits" "$URL" && break; sleep 10; done
$PY tools/make_desi_bgs_dataset.py --fits "$DIR/zpix-main-bright.fits" --split_seed "$SEEDS"
for s in $(echo $SEEDS | tr , ' '); do
  SFX=""; [ "$s" != 0 ] && SFX="_seed$s"
  O=datasets/desi_bgs_test0.1_noval${SFX}_raw10_mg_logerrcols_soft5
  $PY tools/make_logerr_soft.py --inp datasets/desi_bgs_test0.1_noval${SFX}_raw10_mg_errcols.npz --out $O.part.npz && mv $O.part.npz $O.npz
done
