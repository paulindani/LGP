#!/bin/sh
# Fetch the published meteo experiment's data and saved results from the paper's repository (Gautier & Ginsbourger,
# arXiv 2110.02876, https://github.com/AthenaisGautier/ContinuousLogisticGaussianRandomFields) into data/.
# Only the four small files the reproduction needs; not SavedData/ (141 x 44 MB of MCMC prediction grids).
set -e
cd "$(dirname "$0")"; mkdir -p data
B=https://raw.githubusercontent.com/AthenaisGautier/ContinuousLogisticGaussianRandomFields/fcd93e4
for f in data_meteo.txt topography.RData resultsMeteo.RData ModelOptimizedLen.RData vignetteMeteo.Rmd; do
  [ -s data/$f ] || curl -sfL -o data/$f $B/$f
done
ls -l data
