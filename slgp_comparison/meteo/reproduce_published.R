# Reproduce the published meteo experiment (arXiv 2110.02876, Section 4.3) with the build the paper ran.
#   (a) their saved models (data/ModelOptimizedLen.RData): sigma2 / length scales / frequencies vs a fresh set-up
#   (b) refit the MAP at the published length scales and compare coefficients and test densities with their model3MAP
#   (c) which objective produced their length-scale grid (data/resultsMeteo.RData): re-evaluate grid rows under
#       A = -sum log p(test stations) - log prior   (the vignette's eval=FALSE code)
#       B = -log posterior of the training fit - log prior   (the paper's text: "maximised the posterior")
#   (d) NUTS, 2 chains x 1000 iterations, as in the paper (--mcmc 1)
#   (e) exact scores on the 3 Bern test stations (and the 26 training stations) of every model above
# Usage: slgp/slgp_env.sh meteo/reproduce_published.R [--version dev|cran] [--grid_rows 948,1,100,...] [--mcmc 0|1]
source("meteo_common.R")
a <- get_args(list(version = "dev", grid_rows = "794,1,3,300,600,1100", mcmc = 0))
V <- a$version; load_slgp(V); d <- meteo_data()
res <- list(version = V)

# ---- (a) their saved models ----
e <- new.env(); load("data/ModelOptimizedLen.RData", envir = e)
theirMAP <- e$model3MAP; theirMCMC <- e$model3
ell <- theirMAP@hyperparams$lengthscale
t0 <- Sys.time(); fresh <- fit_slgp(d, ell, "none")
dfreq <- max(abs(unname(as.matrix(fresh@BasisFunParam$freq)) - unname(as.matrix(theirMAP@BasisFunParam$freq))))
cat(sprintf("(a) published model: sigma2 %.6f, ell (t, lat, long, alt) = %s; fresh set-up with %s: sigma2 %.6f, max |freq - freq_published| %.3g\n",
            theirMAP@hyperparams$sigma2, paste(ell, collapse = ", "), V, fresh@hyperparams$sigma2, dfreq))
res$sigma2_published <- theirMAP@hyperparams$sigma2; res$sigma2_fresh <- fresh@hyperparams$sigma2
res$freq_max_abs_diff <- dfreq

# ---- (b) refit the MAP ----
t0 <- Sys.time(); ourMAP <- fit_slgp(d, ell, "MAP"); tfit <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
de <- as.numeric(ourMAP@coefficients) - as.numeric(theirMAP@coefficients)
cat(sprintf("(b) MAP refit (%.1f s): max |eps - eps_published| %.3g (max |eps_published| %.3g), correlation %.8f\n",
            tfit, max(abs(de)), max(abs(theirMAP@coefficients)), cor(as.numeric(ourMAP@coefficients), as.numeric(theirMAP@coefficients))))
res$map_fit_seconds <- tfit; res$map_max_abs_diff <- max(abs(de))
res$map_corr <- cor(as.numeric(ourMAP@coefficients), as.numeric(theirMAP@coefficients))

# ---- (c) the grid objective ----
r <- new.env(); load("data/resultsMeteo.RData", envir = r); grid <- r$df_res
train_log_post <- function(mod, train, n_int) {   # Stan's log density of the fit ('~' drops constants), dev quadrature
  u <- seq(0, 1, length.out = n_int); wq <- if (V == "dev") rep(1 / n_int, n_int) else c(1 / n_int / 2, rep(1 / (n_int - 1), n_int - 2), 1 / n_int / 2)
  eps <- as.numeric(mod@coefficients); Xs <- train[, mod@covariateName]
  key <- do.call(paste, Xs); g <- split(seq_len(nrow(train)), key)
  ll <- sum(.basis(mod, .nodes(mod, train$Temperature, Xs)) %*% eps)
  for (idx in g) { Z <- .basis(mod, .nodes(mod, mod@responseRange[1] + diff(mod@responseRange) * u, Xs[rep(idx[1], n_int), ])) %*% eps
                   ll <- ll - length(idx) * (max(Z) + log(sum(exp(Z - max(Z)) * wq))) }
  ll - 0.5 * sum(eps^2) / mod@hyperparams$sigma2
}
rows <- as.integer(strsplit(a$grid_rows, ",")[[1]]); n_int <- if (V == "dev") 51 else 101
cat(sprintf("(c) grid rows re-evaluated (published value vs objective A = test NLL - log prior, B = -train log posterior - log prior):\n"))
gout <- data.frame()
for (i in rows) {
  l <- as.numeric(grid[i, 1:4]); lp <- sum(log(dinvgamma(l)))
  m <- fit_slgp(d, l, "MAP")
  A <- -sum(log(suppressWarnings(predictSLGP_newNode(SLGPmodel = m, newNodes = d$test))$pdf_1)) - lp
  B <- -train_log_post(m, d$train, n_int) - lp
  gout <- rbind(gout, data.frame(row = i, l_t = l[1], l_lat = l[2], l_long = l[3], l_alt = l[4], published = grid$value[i], A = A, B = B))
  cat(sprintf("    row %4d  ell %s  published %10.3f   A %10.3f   B %10.3f\n", i, paste(l, collapse = "/"), grid$value[i], A, B))
}
res$grid_check <- gout
cat(sprintf("    grid argmin: row %d, ell %s, value %.3f\n", which.min(grid$value), paste(grid[which.min(grid$value), 1:4], collapse = "/"), min(grid$value)))

# ---- (d) NUTS as in the paper ----
models <- list(published_MAP = theirMAP, published_MCMC = theirMCMC, refit_MAP = ourMAP)
if (a$mcmc == 1) {
  t0 <- Sys.time(); ourMCMC <- fit_slgp(d, ell, "MCMC", opts = list(stan_chains = 2, stan_iter = 1000))
  res$mcmc_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs")); models$refit_MCMC <- ourMCMC
  saveRDS(ourMCMC, file.path(OUT_DIR, sprintf("refit_MCMC_%s.rds", V)))
}
saveRDS(ourMAP, file.path(OUT_DIR, sprintf("refit_MAP_%s.rds", V)))

# ---- (e) exact scores ----
cat("(e) exact scores (deg C), test = 3 Bern stations, train = 26 stations:\n")
res$scores <- list()
for (nm in names(models)) {
  m <- models[[nm]]
  st <- summarise_scores(sc <- score_exact(m, d$test, d$test$Temperature, d$test_station), paste(nm, "test"))
  sr <- summarise_scores(score_exact(m, d$train, d$train$Temperature, d$train_station), paste(nm, "train"))
  st$pkg_predict_nll <- pkg_predict_nll(m, d$test)
  print_summary(st); cat(sprintf("      package predictSLGP_newNode (WNN) test NLL %.4f\n", st$pkg_predict_nll)); print_summary(sr)
  res$scores[[nm]] <- list(test = st, train = sr[names(sr) != "per_station"])
  write.csv(sc$grid, file.path(OUT_DIR, sprintf("density_grid_%s_%s.csv", nm, V)), row.names = FALSE)
}
save_result(res, sprintf("reproduce_published_%s.json", V))
