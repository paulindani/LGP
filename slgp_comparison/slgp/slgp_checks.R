# Numerical checks of the SLGP baseline (sourced by slgp_fit.R): capture the package's Laplace Hessian and the NUTS fit while slgp()
# runs, then
#   hessian_check()   the package's Hessian at the mode against an independent analytic Hessian of the negative log posterior of the
#                     exact-scheme Stan model (likelihoodSimple), the analytic one validated by central differences of its gradient
#                     along random directions, and the Laplace draws whitened by the package's Hessian (should be N(0, I))
#   nuts_check()      divergences, max-treedepth hits, E-BFMI, rank-normalised R-hat and bulk / tail ESS (rstan) of lp__, of every
#                     coefficient and of the per-draw mean test log-density; the predictive NLL of each chain separately
#   grid_check()      the predictive re-scored on finer response grids
.CAP <- new.env()

capture_on <- function() {
  orig_h <- get(".slgp_hessian", envir = asNamespace("SLGP"))
  utils::assignInNamespace(".slgp_hessian", function(stan_data, epsilon, interpolateBasisFun, sigma2) {
    H <- orig_h(stan_data, epsilon, interpolateBasisFun, sigma2)
    assign("hess", list(sd = stan_data, eps = epsilon, interp = interpolateBasisFun, s2 = sigma2, H = H), envir = .CAP)
    H
  }, ns = "SLGP")
  orig_s <- rstan::sampling
  utils::assignInNamespace("sampling", function(object, ...) {
    fit <- orig_s(object, ...)
    assign("fit", fit, envir = .CAP)
    fit
  }, ns = "rstan")
}

.grad_nlp <- function(sd, eps, s2) {           # gradient of -log posterior of likelihoodSimple: -n meanF + sum_i m_i F_i' softmax_w(Z_i) + eps / s2
  Z <- as.vector(sd$functionValues %*% eps + sd$trendValues)
  nI <- sd$nIntegral; P <- length(sd$multiplicities)
  Zm <- matrix(Z, nrow = nI, ncol = P)
  mx <- apply(Zm, 2, max); W <- exp(sweep(Zm, 2, mx)) * sd$weightQuadrature; W <- sweep(W, 2, colSums(W), "/")
  W <- sweep(W, 2, sd$multiplicities, "*")
  as.vector(crossprod(sd$functionValues, as.vector(W))) - sd$n * sd$meanFvalues + eps / s2
}

.hess_nlp <- function(sd, eps, s2) {           # analytic Hessian: sum_i m_i F_i' (diag(s_i) - s_i s_i') F_i + I / s2
  Z <- as.vector(sd$functionValues %*% eps + sd$trendValues)
  nI <- sd$nIntegral; P <- length(sd$multiplicities); p <- length(eps)
  H <- diag(1 / s2, p)
  for (i in seq_len(P)) {
    rows <- (i - 1) * nI + seq_len(nI); Fi <- sd$functionValues[rows, , drop = FALSE]; z <- Z[rows]
    w <- exp(z - max(z)) * sd$weightQuadrature; w <- w / sum(w)
    m <- crossprod(Fi, w)
    H <- H + sd$multiplicities[i] * (crossprod(Fi * sqrt(w)) - tcrossprod(m))
  }
  H
}

hessian_check <- function(mod) {
  if (!exists("hess", envir = .CAP)) return(NULL)
  h <- get("hess", envir = .CAP)
  if (!identical(h$interp, "nothing")) return(list(note = "the analytic check covers the exact scheme only"))
  Ha <- .hess_nlp(h$sd, h$eps, h$s2)
  set.seed(7); fd <- numeric(3)
  for (k in 1:3) {
    v <- rnorm(length(h$eps)); v <- v / sqrt(sum(v^2)); d <- 1e-4
    g1 <- .grad_nlp(h$sd, h$eps + d * v, h$s2); g0 <- .grad_nlp(h$sd, h$eps - d * v, h$s2)
    fdv <- (g1 - g0) / (2 * d); fd[k] <- sqrt(sum((fdv - Ha %*% v)^2)) / sqrt(sum((Ha %*% v)^2))
  }
  rel <- sqrt(sum((h$H - Ha)^2)) / sqrt(sum(Ha^2))
  E <- mod@coefficients; L <- chol((h$H + t(h$H)) / 2)                    # draws ~ N(mode, H^-1)  =>  L (eps - mode) ~ N(0, I)
  Zw <- (sweep(E, 2, h$eps)) %*% t(L)
  ev <- eigen((Ha + t(Ha)) / 2, symmetric = TRUE, only.values = TRUE)$values
  list(rel_frob_pkg_vs_analytic = rel, fd_rel_err = fd, grad_norm_at_mode = sqrt(sum(.grad_nlp(h$sd, h$eps, h$s2)^2)),
       whitened_draws_mean_sq_norm_over_p = mean(rowSums(Zw^2)) / ncol(Zw), whitened_var_median = median(apply(Zw, 2, var)),
       whitened_var_range = range(apply(Zw, 2, var)), whitened_mean_abs_max = max(abs(colMeans(Zw))), n_draws = nrow(E),
       hess_eig_min = min(ev), hess_eig_max = max(ev), sigma2 = h$s2, prior_precision = 1 / h$s2)
}

per_draw_logp <- function(mod, E, X, y, group, n_grid = 1401) {   # (draws x rows) log p_s(y_n), the scorer's normalisation, bounded support
  R <- diff(mod@responseRange); lo_y <- mod@responseRange[1]
  tg <- seq(0, 1, length.out = n_grid); hh <- 1 / (n_grid - 1); w <- rep(hh, n_grid); w[c(1, n_grid)] <- hh / 2
  out <- matrix(NA_real_, nrow(E), length(y))
  for (g in unique(group)) {
    idx <- which(group == g); x0 <- X[idx[1], , drop = FALSE]
    Zg <- .basis(mod, .nodes(mod, lo_y + R * tg, x0[rep(1, n_grid), , drop = FALSE])) %*% t(E)
    m <- apply(Zg, 2, max); lnZ <- m + log(colSums(exp(sweep(Zg, 2, m)) * w))
    Zy <- .basis(mod, .nodes(mod, y[idx], x0[rep(1, length(idx)), , drop = FALSE])) %*% t(E)   # rows x draws
    out[, idx] <- t(sweep(Zy, 2, lnZ)) - log(R)
  }
  out
}

nuts_check <- function(mod, X, y, group, n_grid = 1401) {
  if (!exists("fit", envir = .CAP)) return(NULL)
  fit <- get("fit", envir = .CAP)
  A <- as.array(fit)                                                      # iterations x chains x parameters
  pe <- grep("^epsilon\\[", dimnames(A)[[3]])
  ch <- dim(A)[2]; it <- dim(A)[1]
  rh <- sapply(c(pe, which(dimnames(A)[[3]] == "lp__")), function(j) rstan::Rhat(A[, , j]))
  eb <- sapply(c(pe, which(dimnames(A)[[3]] == "lp__")), function(j) rstan::ess_bulk(A[, , j]))
  et <- sapply(c(pe, which(dimnames(A)[[3]] == "lp__")), function(j) rstan::ess_tail(A[, , j]))
  lp <- lapply(seq_len(ch), function(c) per_draw_logp(mod, A[, c, pe], X, y, group, n_grid))   # per chain: draws x rows
  fbar <- sapply(lp, function(M) rowMeans(M))                               # iterations x chains: mean test log-density per draw
  nll_c <- sapply(lp, function(M) -mean(apply(M, 2, function(v) max(v) + log(mean(exp(v - max(v)))))))
  sp <- rstan::get_sampler_params(fit, inc_warmup = FALSE)
  list(chains = ch, post_warmup_per_chain = it, warmup_per_chain = fit@sim$warmup,
       divergent = rstan::get_num_divergent(fit), max_treedepth_hits = rstan::get_num_max_treedepth(fit),
       max_treedepth = fit@stan_args[[1]]$control$max_treedepth %||% 10, ebfmi = as.numeric(rstan::get_bfmi(fit)),
       stepsize = sapply(sp, function(s) mean(s[, "stepsize__"])), mean_accept = sapply(sp, function(s) mean(s[, "accept_stat__"])),
       rhat_max = max(rh), rhat_frac_gt_1.01 = mean(rh > 1.01), ess_bulk_min = min(eb), ess_tail_min = min(et),
       lp_rhat = tail(rh, 1), lp_ess_bulk = tail(eb, 1),
       pred_functional_rhat = rstan::Rhat(fbar), pred_functional_ess_bulk = rstan::ess_bulk(fbar), pred_functional_ess_tail = rstan::ess_tail(fbar),
       nll_per_chain = nll_c)
}
`%||%` <- function(a, b) if (is.null(a)) b else a

grid_check <- function(mod, X, y, group, base, grids) {
  lapply(grids, function(g) {
    sc <- score_exact(mod, X, y, group, n_grid = g, keep_grid = FALSE)
    list(n_grid = g, nll = -mean(sc$rows$logp), max_abs_dlogp_vs_base = max(abs(sc$rows$logp - base$rows$logp)),
         mean_dlogp_vs_base = mean(sc$rows$logp - base$rows$logp), max_mass_error = max(abs(sc$mass - 1)))
  })
}
