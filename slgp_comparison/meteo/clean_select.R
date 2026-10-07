# Clean length-scale selection for the meteo experiment: the published grid (data/resultsMeteo.RData, 1,100 rows) scored by
# station-grouped K-fold CV on the 26 TRAINING stations only (the 3 Bern test stations are never used), objective as in the
# vignette: sum of held-out -log p (exact, deg C) - log IG(3, 0.3) prior. Folds: the training stations in a seed-1 random
# order, dealt into K groups.
# Usage: slgp/slgp_env.sh meteo/clean_select.R --version cran --rows 1:275 [--k 6]   -> runs/meteo/cv_<version>_k<K>_<from>_<to>.csv
#        slgp/slgp_env.sh meteo/clean_select.R --version cran --final 1               -> argmin over all chunks, refit on 26 stations, test scores
source("meteo_common.R")
a <- get_args(list(version = "cran", rows = "1:1100", k = 6, final = 0, mcmc = 0))
V <- a$version; load_slgp(V); d <- meteo_data()
r <- new.env(); load("data/resultsMeteo.RData", envir = r); grid <- r$df_res
st <- sort(unique(d$train_station)); set.seed(1); st <- st[sample(length(st))]
fold_of <- setNames(rep(seq_len(a$k), length.out = length(st)), st)
if (a$final == 0) {
  rng <- as.integer(strsplit(a$rows, ":")[[1]]); out <- data.frame(); t0 <- Sys.time()
  for (i in seq(rng[1], rng[2])) {
    l <- as.numeric(grid[i, 1:4]); nll <- numeric(a$k)
    for (f in seq_len(a$k)) {
      ho <- fold_of[d$train_station] == f
      m <- fit_slgp(d, l, "MAP", train = d$train[!ho, ])
      nll[f] <- -sum(score_exact(m, d$train[ho, ], d$train$Temperature[ho], d$train_station[ho])$rows$logp)
    }
    out <- rbind(out, data.frame(row = i, l_t = l[1], l_lat = l[2], l_long = l[3], l_alt = l[4], cv_nll_sum = sum(nll),
                                 log_prior = sum(log(dinvgamma(l))), t(setNames(nll, paste0("fold", seq_len(a$k))))))
    if (i %% 10 == 0) cat(sprintf("row %d  (%.1f min)\n", i, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  }
  f <- file.path(OUT_DIR, sprintf("cv_%s_k%d_%d_%d.csv", V, a$k, rng[1], rng[2])); write.csv(out, f, row.names = FALSE); cat("wrote", f, "\n")
} else {
  cv <- do.call(rbind, lapply(Sys.glob(file.path(OUT_DIR, sprintf("cv_%s_k%d_*.csv", V, a$k))), read.csv))
  stopifnot(nrow(cv) == nrow(grid), !anyDuplicated(cv$row))
  cv$objective <- cv$cv_nll_sum - cv$log_prior; best <- cv[which.min(cv$objective), ]
  ell <- as.numeric(best[c("l_t", "l_lat", "l_long", "l_alt")])
  cat(sprintf("CV-selected ell (t, lat, long, alt) = %s  (objective %.2f; published grid choice 0.075/0.4/0.4/0.15)\n", paste(ell, collapse = "/"), best$objective))
  res <- list(version = V, k = a$k, folds = as.list(fold_of), ell = ell, objective = best$objective, scores = list())
  models <- list(cv_MAP = fit_slgp(d, ell, "MAP"))
  if (a$mcmc == 1) models$cv_MCMC <- fit_slgp(d, ell, "MCMC", opts = list(stan_chains = 2, stan_iter = 1000))
  for (nm in names(models)) {
    sc <- score_exact(models[[nm]], d$test, d$test$Temperature, d$test_station); s <- summarise_scores(sc, paste(nm, "test"))
    print_summary(s); res$scores[[nm]] <- s
    write.csv(sc$grid, file.path(OUT_DIR, sprintf("density_grid_%s_%s.csv", nm, V)), row.names = FALSE)
  }
  save_result(res, sprintf("clean_select_%s_k%d.json", V, a$k))
}
