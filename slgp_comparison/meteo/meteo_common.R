# Shared code of the SLGP meteo reproduction (Gautier & Ginsbourger, arXiv 2110.02876, Section 4.3; vignetteMeteo.Rmd of
# github.com/AthenaisGautier/ContinuousLogisticGaussianRandomFields). Sourced by the scripts of this folder; the version loader
# and the exact scorer are in ../slgp/slgp_common.R. Outputs: ../runs/meteo (gitignored).
#   meteo_data()             the vignette's data preparation: 29 stations, train = outside canton Bern, test = the 3 Bern stations
#   fit_slgp(d, ell, method) the vignette's slgp() call (RFF nFreq 250, Matern 5/2, exact scheme, sigma2 heuristic, seed 1)
source(file.path("..", "slgp", "slgp_common.R"))

OUT_DIR <- normalizePath(file.path("..", "runs", "meteo"), mustWork = FALSE)
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

meteo_data <- function(data_dir = "data") {  # verbatim logic of the vignette's chunks 'dataset', 'startinit', 'SLGPtoobig'
  X <- read.csv(file.path(data_dir, "data_meteo.txt"), encoding = "latin1")
  stations <- unique(X[, c(1, 8:13)])
  load(file.path(data_dir, "topography.RData"))
  range_temp <- c(-30, 40); range_lat <- range(topography$lat); range_long <- range(topography$long); range_height <- c(0, 4810)
  samples <- X[, c("tre200d0", "Latitude", "Longitude", "Station.height.m..a..sea.level")]
  colnames(samples) <- c("Temperature", "Latitude", "Longitude", "Altitude")
  samples <- merge(samples, stations[, c(2, 4, 5, 7)])
  samples$inCantonBE <- samples$Canton == "BE"
  list(samples = samples, stations = stations,
       train = samples[!samples$inCantonBE, 1:4], test = samples[samples$inCantonBE, 1:4],
       train_station = samples$Station[!samples$inCantonBE], test_station = samples$Station[samples$inCantonBE],
       upper = c(range_lat[2], range_long[2], range_height[2]), lower = c(range_lat[1], range_long[1], range_height[1]),
       range_temp = range_temp)
}

fit_slgp <- function(d, ell, method, train = d$train, opts = list(), n_freq = 250) {
  slgp(Temperature ~ ., data = train, method = method,
       basisFunctionsUsed = "RFF", interpolateBasisFun = "nothing",
       hyperparams = list(lengthscale = ell, sigma2 = 1),
       predictorsUpper = d$upper, predictorsLower = d$lower, responseRange = d$range_temp,
       sigmaEstimationMethod = "heuristic", seed = 1,
       opts_BasisFun = list(nFreq = n_freq, MatParam = 5/2), opts = opts)
}

dinvgamma <- function(x, alpha = 3, beta = 0.3) ifelse(x <= 0, 0, (beta^alpha / gamma(alpha)) * x^(-alpha - 1) * exp(-beta / x))

save_result <- function(obj, name) {
  f <- file.path(OUT_DIR, name); write_json(obj, f, auto_unbox = TRUE, digits = NA, pretty = TRUE); cat("  wrote", f, "\n")
}
