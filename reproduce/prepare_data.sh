#!/bin/sh
# Build every split file of the paper (CPU only; run once, from anywhere). Downloads: the Beck et al. (2017) Happy / Teddy catalogues
# (git), the SDSS DR18 sample of the Izbicki & Rodrigues benchmark (64 MB CSV), the DESI DR1 bright-program redshift catalogue
# (zpix-main-bright.fits, 9.4 GB; set DESI_DIR to keep it elsewhere), the TabPFN-3.5 weights (876 MB, ungated), and the data of the
# SLGP comparison (MeteoSwiss data of the SLGP paper's repository). Every step skips outputs that already exist.
#   PARTS="photoz sdss desi sinus tabpfn slgp" (default all)   JAX_PY: python with numpy / scipy / fitsio (default python)
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT/lgp"
PY=${JAX_PY:-python}
export PHOTOZ_DIR=${PHOTOZ_DIR:-$ROOT/data/photoz_catalogues}
PARTS=${PARTS:-photoz sdss desi sinus tabpfn slgp}
has() { case " $PARTS " in *" $1 "*) return 0 ;; esac; return 1; }
mkdir -p datasets
if has photoz; then                                            # Happy / Teddy: train on sample A, test on B (Table 2) and on C, D (shift)
  [ -d "$PHOTOZ_DIR/Happy" ] || git clone --depth 1 https://github.com/COINtoolbox/photoz_catalogues "$PHOTOZ_DIR"
  for ds in happy teddy; do for t in B C D; do
    [ -f datasets/${ds}_A_test_${t}_raw10_mg_logerrcols_soft5.npz ] || $PY tools/make_photoz_ab_split.py --dataset $ds --test $t
  done; done
fi
if has sdss; then                                              # SDSS DR18, four 90/10 split seeds
  [ -f datasets/uci_data/sdss/data.txt ] || $PY tools/make_sdss_dataset.py
  for s in 0 1 2 3; do SFX=""; [ $s != 0 ] && SFX="_seed$s"
    [ -f datasets/sdss_test0.1_noval${SFX}_raw10_mg_logerrcols_soft5.npz ] || sh scripts/make_seed_splits.sh $s sdss; done
fi
if has desi; then                                              # DESI DR1 BGS bright, four 90/10 split seeds
  [ -f datasets/desi_bgs_test0.1_noval_seed3_raw10_mg_logerrcols_soft5.npz ] || sh tools/fetch_desi_fits.sh "${DESI_DIR:-datasets/uci_data/desi_bgs}" 0,1,2,3
fi
if has sinus; then                                             # the bimodal sinusoid, four split seeds of one 20,000-row sample
  for s in 0 1 2 3; do SFX=""; [ $s != 0 ] && SFX="_seed$s"
    [ -f datasets/sinus10000_test0.1_noval${SFX}_raw1.npz ] || sh scripts/make_seed_splits.sh $s sinus; done
fi
if has tabpfn; then sh tools/download_tabpfn_weights.sh v3.5; fi
if has slgp; then                                              # Appendix L: sinusoid seeds 42-45, Happy subsets, MeteoSwiss data
  cd "$ROOT/slgp_comparison"
  [ -f runs/data/sinusoid/seed45/sinus10000_test0.1_noval_raw1.npz ] || REPO_ROOT="$ROOT/lgp" PATH="$(dirname "$(command -v $PY)"):$PATH" sh sinusoid/make_splits.sh
  [ -f runs/data/happy/happy_n74950_t10k.npz ] || REPO_ROOT="$ROOT/lgp" $PY redshift/make_subsets.py
  sh meteo/fetch_data.sh
  [ -f runs/data/meteo/split4_mg.npz ] || { REPO_ROOT="$ROOT/lgp" $PY meteo/export_split.py && REPO_ROOT="$ROOT/lgp" $PY meteo/make_es_splits.py; }
fi
echo "PREPARE_DATA_DONE ($PARTS)"
