#!/bin/sh
# Split files of the paper's benchmarks for one split seed: SDSS (90/10 split of the 500k DR18 sample -> median-gap scaling -> per-feature error
# sds -> soft5 inputs), DESI BGS (90/10 split of the kept catalogue rows, datasets/uci_data/desi_bgs/catalogue.npz -> soft5) and the bimodal
# sinusoid (test split and nested 400 / 2,000 / 10,000 subsets). Seed 0 writes the default file names; seed s > 0 adds _seed<s>.
# Happy / Teddy A->B have a fixed test sample (B); their seed only moves the GP's validation split (the runner's --es_seed).
# Usage: scripts/make_seed_splits.sh <seed> [sdss] [desi] [sinus]   (default all three; JAX_PY: python with numpy / scipy; default python)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
PY=${JAX_PY:-python}; S=${1:?usage: make_seed_splits.sh <seed> [sdss] [desi] [sinus]}; shift
SFX=""; [ "$S" != 0 ] && SFX="_seed$S"
PARTS=${*:-sdss desi sinus}
case " $PARTS " in *" sdss "*)
[ -f datasets/uci_data/sdss/data.txt ] || $PY tools/make_sdss_dataset.py
$PY tools/make_raw_npz.py sdss --no_val --test_frac 0.1 --split_seed $S
R=datasets/sdss_test0.1_noval${SFX}_raw5
$PY tools/rescale_features_by_median_gap.py $R.npz ${R}_mg.npz
$PY tools/add_input_errors.py sdss ${R}_mg.npz datasets/uci_data/sdss/sdss_galaxies.csv --delimiter , --skiprows 2 --split_seed $S
$PY tools/make_errcols.py ${R}_mg_err.npz datasets/sdss_test0.1_noval${SFX}_raw10_mg_errcols.npz
O=datasets/sdss_test0.1_noval${SFX}_raw10_mg_logerrcols_soft5                                # written under a temporary name, then renamed
$PY tools/make_logerr_soft.py --inp datasets/sdss_test0.1_noval${SFX}_raw10_mg_errcols.npz --out $O.part.npz && mv $O.part.npz $O.npz ;;
esac
case " $PARTS " in *" desi "*)                                                                  # DESI BGS (an existing _mg_errcols file is kept)
[ -f datasets/desi_bgs_test0.1_noval${SFX}_raw10_mg_errcols.npz ] || $PY tools/make_desi_bgs_dataset.py --from_catalogue --split_seed $S
O=datasets/desi_bgs_test0.1_noval${SFX}_raw10_mg_logerrcols_soft5
$PY tools/make_logerr_soft.py --inp datasets/desi_bgs_test0.1_noval${SFX}_raw10_mg_errcols.npz --out $O.part.npz && mv $O.part.npz $O.npz ;;
esac
case " $PARTS " in *" sinus "*)                                                                 # bimodal sinusoid
$PY tools/make_sinusoid_dataset.py --subsets 400,2000,10000 --split_seed $S ;;
esac
echo "SPLITS_DONE seed $S"
