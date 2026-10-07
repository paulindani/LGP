# SLGP baseline, R side (called by slgp_runner.py through slgp_env.sh): fit Gautier's SLGP (R package, CRAN 2.0.0 or the
# dev build of the published paper) on <dir>/train.csv and score it exactly on <dir>/test.csv (columns y, x1..xd; see
# slgp_common.R score_exact). Settings follow the package preprint's examples (arXiv 2609.33827): RFF with nFreq 250 (p = 500),
# Matern 5/2, length scales 0.15 of each [0, 1]-scaled coordinate (response first), sigma2 by the package heuristic, exact
# scheme (interpolateBasisFun = "nothing"; --interp WNN / NN grid every x coordinate at --n_discret points: the package's
# scheme for 1-2 covariates, whose cost does not grow with the number of distinct inputs; scoring stays exact either way).
# The response support is bounded: the train range widened by --y_margin of its width on each side, or --y_lo / --y_hi when
# given (test rows outside get density 0; their count is reported). Covariates are scaled by the train min / max (the package default).
# Writes <dir>/scores.csv (per test row: logp, pit, crps, cde, mean, median) and <dir>/fit.json.
source("slgp_common.R")
source("slgp_checks.R")
a <- get_args(list(dir = "", version = "cran", method = "MAP", n_freq = 250, mat_param = 2.5, ell = "0.15", y_margin = 0.05,
                   n_grid = 1401, seed = 1, ndraws = 1000, chains = 2, iter = 1000, cdf_grid = "", interp = "nothing",
                   n_discret = 101, y_lo = NaN, y_hi = NaN, sigma2_mult = 1, rds = "", grid_check = "", checks = 0))
V <- load_slgp(a$version)
tr <- read.csv(file.path(a$dir, "train.csv")); te <- read.csv(file.path(a$dir, "test.csv"))
xn <- setdiff(colnames(tr), "y"); d <- length(xn)
ell <- as.numeric(strsplit(a$ell, ",")[[1]]); if (length(ell) == 1) ell <- rep(ell, d + 1)
stopifnot(length(ell) == d + 1)
w <- diff(range(tr$y)); yr <- c(min(tr$y) - a$y_margin * w, max(tr$y) + a$y_margin * w)
if (!is.nan(a$y_lo)) yr[1] <- a$y_lo
if (!is.nan(a$y_hi)) yr[2] <- a$y_hi
opts <- switch(a$method, MCMC = list(stan_chains = a$chains, stan_iter = a$iter), Laplace = list(ndraws = a$ndraws), list())
cat(sprintf("SLGP %s %s: train %d x %d, test %d, nFreq %d, Matern %.1f, ell %s, response range [%.4g, %.4g], basis %s%s\n", V,
            a$method, nrow(tr), d, nrow(te), a$n_freq, a$mat_param, paste(ell, collapse = "/"), yr[1], yr[2], a$interp,
            if (a$interp == "nothing") "" else sprintf(" (nDiscret %d)", a$n_discret)))
if (a$checks == 1) capture_on()
t0 <- Sys.time()
mod <- slgp_fit_model(tr, ell, a$method, yr, n_freq = a$n_freq, mat_param = a$mat_param, seed = a$seed, interp = a$interp,
                      n_discret = a$n_discret, opts = opts, sigma2_mult = a$sigma2_mult)
t_fit <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
cat(sprintf("  fit %.1f s: sigma2 %.4g, %d coefficient draw(s)\n", t_fit, mod@hyperparams$sigma2, nrow(mod@coefficients)))
t0 <- Sys.time()
X <- te[, xn, drop = FALSE]
cg <- if (nzchar(a$cdf_grid)) scan(a$cdf_grid, quiet = TRUE) else NULL                    # optional export grid (y units)
sc <- score_exact(mod, X, te$y, do.call(paste, X), n_grid = a$n_grid, keep_grid = FALSE, cdf_grid = cg)
t_score <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
n_out <- sum(te$y < yr[1] | te$y > yr[2])
cat(sprintf("  scored %d test rows (%d distinct x) in %.1f s; %d outside the response range; max |mass - 1| %.2e\n",
            nrow(te), length(sc$mass), t_score, n_out, max(abs(sc$mass - 1))))
write.csv(sc$rows[, c("y", "logp", "pit", "crps", "cde", "mean", "median")], file.path(a$dir, "scores.csv"), row.names = FALSE)
if (nzchar(a$rds)) saveRDS(list(coefficients = mod@coefficients, BasisFunParam = mod@BasisFunParam, hyperparams = mod@hyperparams,
                               responseRange = mod@responseRange, predictorsRange = mod@predictorsRange, covariateName = mod@covariateName),
                          a$rds)                                       # coefficients / draws and the basis: enough to re-score (not the data)
chk <- list()
if (nzchar(a$grid_check)) chk$grid <- grid_check(mod, X, te$y, do.call(paste, X), sc, as.integer(strsplit(a$grid_check, ",")[[1]]))
if (a$checks == 1) {
  if (a$method == "Laplace") chk$laplace <- hessian_check(mod)
  if (a$method == "MCMC") chk$nuts <- nuts_check(mod, X, te$y, do.call(paste, X), a$n_grid)
}
if (length(chk)) write_json(chk, file.path(a$dir, "checks.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
if (!is.null(cg)) writeBin(as.numeric(t(sc$cdf)), file.path(a$dir, "cdf.f32"), size = 4)        # row-major (n_test, n_grid) float32
write_json(list(slgp_version = V, method = a$method, n_freq = a$n_freq, mat_param = a$mat_param, lengthscale = ell,
                interp = a$interp, n_discret = a$n_discret, sigma2_mult = a$sigma2_mult, n_train = nrow(tr), n_distinct_train = nrow(unique(tr[, xn, drop = FALSE])),
                sigma2 = mod@hyperparams$sigma2, response_range = yr, y_margin = a$y_margin, n_draws = nrow(mod@coefficients),
                fit_seconds = t_fit, score_seconds = t_score, n_test_outside_range = n_out, max_mass_error = max(abs(sc$mass - 1)),
                log_post = if (.hasSlot(mod, "logPost")) mod@logPost else NA),
           file.path(a$dir, "fit.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
