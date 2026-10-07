# Evaluate the published length-scale grid (data/resultsMeteo.RData, 1,100 rows) under candidate objectives, to find which one
# produced the saved values and whether the selection used the test stations:
#   A      = -sum log p(test stations) - log IG(3, 0.3) prior   (the vignette's eval=FALSE chunk, package predict, deg C)
#   B      = -log posterior of the training fit (Stan's '~' convention, the build's quadrature) - log prior
#   nll_tr / nll_te = exact mean NLL (deg C) on the 26 training / 3 test stations (score_exact)
# Usage: slgp/slgp_env.sh meteo/grid_objective.R --version dev --rows 1:550      -> runs/meteo/grid_<version>_<from>_<to>.csv
source("meteo_common.R")
a <- get_args(list(version = "dev", rows = "1:1100"))
V <- a$version; load_slgp(V); d <- meteo_data()
r <- new.env(); load("data/resultsMeteo.RData", envir = r); grid <- r$df_res
rng <- as.integer(strsplit(a$rows, ":")[[1]]); rows <- seq(rng[1], rng[2])
n_int <- if (V == "dev") 51 else 101
wq <- if (V == "dev") rep(1 / n_int, n_int) else c(1 / n_int / 2, rep(1 / (n_int - 1), n_int - 2), 1 / n_int / 2)
u <- seq(0, 1, length.out = n_int)
Xs <- d$train[, c("Latitude", "Longitude", "Altitude")]; groups <- split(seq_len(nrow(Xs)), do.call(paste, Xs))
train_log_post <- function(m) {
  eps <- as.numeric(m@coefficients)
  ll <- sum(.basis(m, .nodes(m, d$train$Temperature, Xs)) %*% eps)
  for (idx in groups) { Z <- .basis(m, .nodes(m, m@responseRange[1] + diff(m@responseRange) * u, Xs[rep(idx[1], n_int), ])) %*% eps
                        ll <- ll - length(idx) * (max(Z) + log(sum(exp(Z - max(Z)) * wq))) }
  ll - 0.5 * sum(eps^2) / m@hyperparams$sigma2
}
out <- data.frame(); t0 <- Sys.time()
for (i in rows) {
  l <- as.numeric(grid[i, 1:4]); lp <- sum(log(dinvgamma(l)))
  m <- fit_slgp(d, l, "MAP")
  A <- -sum(log(suppressWarnings(predictSLGP_newNode(SLGPmodel = m, newNodes = d$test))$pdf_1)) - lp
  out <- rbind(out, data.frame(row = i, l_t = l[1], l_lat = l[2], l_long = l[3], l_alt = l[4], published = grid$value[i],
                               A = A, B = -train_log_post(m) - lp, log_prior = lp, sigma2 = m@hyperparams$sigma2,
                               nll_tr = -mean(score_exact(m, d$train, d$train$Temperature, d$train_station)$rows$logp),
                               nll_te = -mean(score_exact(m, d$test, d$test$Temperature, d$test_station)$rows$logp)))
  if (i %% 25 == 0) cat(sprintf("row %d  (%.1f min)\n", i, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
f <- file.path(OUT_DIR, sprintf("grid_%s_%d_%d.csv", V, rng[1], rng[2])); write.csv(out, f, row.names = FALSE); cat("wrote", f, "\n")
