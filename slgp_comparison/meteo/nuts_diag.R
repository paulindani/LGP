# NUTS diagnostics of the meteo SLGP fits (review check): SLGP 2.0.0 refits by NUTS, 2 chains x 1000 iterations (the paper's setting),
# at the paper's length scales (0.075 / 0.4 / 0.4 / 0.15) and at the station-CV ones (0.05 / 0.5 / 0.5 / 0.25), with the Stan fit
# captured (../slgp/slgp_checks.R): divergences, treedepth hits, E-BFMI, rank-normalised R-hat and bulk / tail ESS of every coefficient,
# of lp__ and of the per-draw mean test log-density, the test NLL of each chain, and the MAP's test NLL at the same length scales.
# Usage: slgp/slgp_env.sh meteo/nuts_diag.R [--iter 1000 --chains 2]   -> runs/meteo/nuts_diag_cran.json
source("meteo_common.R")
source(file.path("..", "slgp", "slgp_checks.R"))
a <- get_args(list(iter = 1000, chains = 2))
load_slgp("cran"); d <- meteo_data(); capture_on()
res <- list(iter = a$iter, chains = a$chains)
for (nm in c("paper", "cv")) {
  ell <- if (nm == "paper") c(0.075, 0.4, 0.4, 0.15) else c(0.05, 0.5, 0.5, 0.25)
  t0 <- Sys.time(); m <- fit_slgp(d, ell, "MCMC", opts = list(stan_chains = a$chains, stan_iter = a$iter))
  t_fit <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  sc <- score_exact(m, d$test, d$test$Temperature, d$test_station, keep_grid = FALSE)
  mp <- fit_slgp(d, ell, "MAP"); scm <- score_exact(mp, d$test, d$test$Temperature, d$test_station, keep_grid = FALSE)
  chk <- nuts_check(m, d$test, d$test$Temperature, d$test_station)
  res[[nm]] <- c(list(ell = ell, fit_seconds = t_fit, nll_nuts = -mean(sc$rows$logp), nll_map = -mean(scm$rows$logp)), chk)
  cat(sprintf("%s: NUTS NLL %.4f (chains %s), MAP %.4f; divergent %d, treedepth hits %d, E-BFMI %s; R-hat max %.4f, ESS bulk min %.0f, tail min %.0f; predictive functional R-hat %.4f, ESS bulk %.0f (%.0f s)\n",
              nm, res[[nm]]$nll_nuts, paste(sprintf("%.4f", chk$nll_per_chain), collapse = "/"), res[[nm]]$nll_map, chk$divergent,
              chk$max_treedepth_hits, paste(sprintf("%.2f", chk$ebfmi), collapse = "/"), chk$rhat_max, chk$ess_bulk_min, chk$ess_tail_min,
              chk$pred_functional_rhat, chk$pred_functional_ess_bulk, t_fit))
}
save_result(res, "nuts_diag_cran.json")
