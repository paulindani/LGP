# Shared R helpers for the SLGP baseline (Gautier's R package; slgp_fit.R, ../meteo/, ../common/select_slgp.R). Run R through
# slgp_env.sh (conda env slgp-r: toolchain on PATH, core cap, run-time Stan flags).
#   load_slgp(version)        "cran" = SLGP 2.0.0 (default library); "dev" = the build the published paper (arXiv 2110.02876) ran:
#                             SLGP-package@bcbc19f, 0.0.0.9000 (model code as at the paper's runs, 260640b, plus the argument fix
#                             that makes slgp() callable), installed in <R.home>/slgp-dev
#   slgp_fit_model(tr, ...)   the one slgp() call of slgp_fit.R and ../common/select_slgp.R: RFF, sigma2
#                             heuristic, response range yr, interpolateBasisFun "nothing" (exact scheme) or "WNN" / "NN" on an
#                             nDiscret grid per covariate (the package's low-dimensional scheme); sigma2_mult != 1 scales the
#                             package's sigma2 heuristic (computed by a method = "none" call) and fixes sigma2 at that multiple
#   score_exact(mod, X, y, g) exact predictive of a fitted model: every draw's density on an n_grid-point response grid per distinct
#                             x (group g), normalised by the trapezoid rule, averaged over draws -> per row log p (original units),
#                             PIT, CRPS, CDE term, predictive mean and median, in the input row order. Uses the package's own basis functions
#                             (SLGP:::evaluate_basis_functions) and coefficients, and avoids predict(), whose exact scheme fails
#                             off the quadrature grid in 2.0.0 and whose dev normaliser (mean rule) inflates densities by ~1%.
suppressPackageStartupMessages({ library(jsonlite) })

DEV_LIB <- file.path(R.home(), "slgp-dev")

get_args <- function(defaults) {            # --key value pairs over a list of defaults (values keep the default's type)
  a <- commandArgs(trailingOnly = TRUE)
  if (length(a) %% 2 != 0) stop("arguments come in --key value pairs")
  for (i in seq(1, length(a), by = 2)) {
    if (length(a) < 2) break
    k <- sub("^--", "", a[i]); if (!k %in% names(defaults)) stop("unknown argument ", a[i])
    defaults[[k]] <- methods::as(a[i + 1], class(defaults[[k]]))
  }
  defaults
}

load_slgp <- function(version) {
  if (version == "dev") suppressPackageStartupMessages(library(SLGP, lib.loc = DEV_LIB))
  else suppressPackageStartupMessages(library(SLGP))
  v <- as.character(utils::packageVersion("SLGP", lib.loc = if (version == "dev") DEV_LIB else NULL))
  stopifnot(v == if (version == "dev") "0.0.0.9000" else "2.0.0")
  rstan::rstan_options(auto_write = TRUE)   # the dev build compiles its Stan models at run time: cache them
  options(mc.cores = min(2L, as.integer(Sys.getenv("SLGP_NCORES", "2"))))
  cat(sprintf("SLGP %s (%s)\n", v, version))
  v
}

slgp_fit_model <- function(tr, ell, method, yr, n_freq = 250, mat_param = 2.5, seed = 1, interp = "nothing", n_discret = 101,
                           opts = list(), sigma2_mult = 1) {
  fit <- function(m, s2, est) slgp(y ~ ., data = tr, method = m, basisFunctionsUsed = "RFF", interpolateBasisFun = interp,
                                   nDiscret = n_discret, hyperparams = list(lengthscale = ell, sigma2 = s2), responseRange = yr,
                                   sigmaEstimationMethod = est, seed = seed, opts_BasisFun = list(nFreq = n_freq, MatParam = mat_param),
                                   opts = opts)
  if (sigma2_mult == 1) return(fit(method, 1, "heuristic"))
  fit(method, sigma2_mult * fit("none", 1, "heuristic")@hyperparams$sigma2, "none")
}

.nodes <- function(mod, t, X) {              # response + covariates -> the model's [0, 1] coordinates, columns (t, x_1..x_d)
  rr <- mod@responseRange; lo <- mod@predictorsRange$lower; up <- mod@predictorsRange$upper
  X <- as.matrix(X[, mod@covariateName, drop = FALSE])
  sc <- ifelse(abs(up - lo) <= 1e-10, 1, up - lo)
  cbind((t - rr[1]) / diff(rr), sweep(sweep(X, 2, lo), 2, sc, "/"))
}
.basis <- function(mod, nodes) SLGP:::evaluate_basis_functions(parameters = mod@BasisFunParam, X = nodes,
                                                               lengthscale = mod@hyperparams$lengthscale)

score_exact <- function(mod, X, y, group, n_grid = 1401, keep_grid = TRUE, cdf_grid = NULL) {   # cdf_grid: y values -> per-row CDF there
  E <- mod@coefficients; R <- diff(mod@responseRange); lo_y <- mod@responseRange[1]
  tg <- seq(0, 1, length.out = n_grid); h <- 1 / (n_grid - 1); w <- rep(h, n_grid); w[c(1, n_grid)] <- h / 2
  ug <- unique(group); rows <- vector("list", length(ug)); grids <- list(); mass <- numeric(length(ug)); names(rows) <- ug
  cdfm <- if (is.null(cdf_grid)) NULL else matrix(0, length(y), length(cdf_grid))
  for (j in seq_along(ug)) {
    g <- ug[j]; idx <- which(group == g); x0 <- X[idx[1], , drop = FALSE]
    Zg <- .basis(mod, .nodes(mod, lo_y + R * tg, x0[rep(1, n_grid), , drop = FALSE])) %*% t(E)           # n_grid x S
    m <- apply(Zg, 2, max); lnZ <- m + log(colSums(exp(sweep(Zg, 2, m)) * w))                            # per-draw normaliser
    pg <- rowMeans(exp(sweep(Zg, 2, lnZ)))                                                               # predictive on [0, 1]
    ty <- (y[idx] - lo_y) / R
    py <- rowMeans(exp(sweep(.basis(mod, .nodes(mod, y[idx], x0[rep(1, length(idx)), , drop = FALSE])) %*% t(E), 2, lnZ)))
    py[ty < 0 | ty > 1] <- 0                                                                             # bounded support
    Cg <- c(0, cumsum(h * (pg[-1] + pg[-n_grid]) / 2))                                                   # CDF at the nodes
    tyc <- pmin(pmax(ty, 0), 1); k <- pmin(floor(tyc / h) + 1, n_grid - 1); dd <- tyc - tg[k]
    Fy <- Cg[k] + pg[k] * dd + (pg[k + 1] - pg[k]) * dd^2 / (2 * h)                                      # PIT (linear density in a cell)
    A <- c(0, cumsum(h * (Cg[-1]^2 + Cg[-n_grid]^2) / 2))                                                # int_0^t F^2
    B <- rev(c(0, cumsum(rev(h * ((1 - Cg[-1])^2 + (1 - Cg[-n_grid])^2) / 2))))                         # int_t^1 (1 - F)^2
    crps <- R * (A[k] + dd / 2 * (Cg[k]^2 + Fy^2) + (h - dd) / 2 * ((1 - Fy)^2 + (1 - Cg[k + 1])^2) + B[k + 1] +
                 pmax(-ty, 0) + pmax(ty - 1, 0))                                                         # + distance outside the support
    med <- lo_y + R * approx(Cg, tg, xout = 0.5, ties = "ordered")$y
    rows[[j]] <- data.frame(row = idx, group = g, y = y[idx], logp = log(py / R), pit = Fy, crps = crps,
                            cde = sum(w * pg^2) / R - 2 * py / R, mean = lo_y + R * sum(w * tg * pg), median = med)
    mass[j] <- sum(w * pg)
    if (!is.null(cdf_grid)) cdfm[idx, ] <- matrix(approx(tg, Cg, xout = (cdf_grid - lo_y) / R, yleft = 0, yright = 1, ties = "ordered")$y,
                                                 length(idx), length(cdf_grid), byrow = TRUE)
    if (keep_grid) grids[[j]] <- data.frame(group = g, y = lo_y + R * tg, density = pg / R)
  }
  rows <- do.call(rbind, rows)
  list(rows = rows[order(rows$row), ], grid = if (keep_grid) do.call(rbind, grids) else NULL, mass = mass, cdf = cdfm)
}

summarise_scores <- function(sc, label) {
  r <- sc$rows; pit <- r$pit
  per <- do.call(rbind, lapply(split(r, r$group), function(s)
    data.frame(station = s$group[1], n = nrow(s), nll = -mean(s$logp), crps = mean(s$crps), rmse = sqrt(mean((s$mean - s$y)^2)),
               pit_ks = unname(suppressWarnings(ks.test(s$pit, "punif"))$statistic))))
  list(label = label, n = nrow(r), nll = -mean(r$logp), crps = mean(r$crps), rmse = sqrt(mean((r$mean - r$y)^2)), cde = mean(r$cde),
       pit_ks = unname(suppressWarnings(ks.test(pit, "punif"))$statistic), pit_cvm = unname(goftest::cvm.test(pit)$statistic),
       coverage_90 = mean(pit >= 0.05 & pit <= 0.95), max_mass_error = max(abs(sc$mass - 1)), per_station = per)
}

print_summary <- function(s, per_station = TRUE) {
  cat(sprintf("  %-28s n=%4d  NLL %.4f  CRPS %.4f  RMSE %.3f  CDE %+.4f  PIT-KS %.4f  CvM %.3f  cov90 %.3f\n",
              s$label, s$n, s$nll, s$crps, s$rmse, s$cde, s$pit_ks, s$pit_cvm, s$coverage_90))
  if (per_station) for (i in seq_len(nrow(s$per_station))) with(s$per_station[i, ],
    cat(sprintf("      %-26s n=%4d  NLL %.4f  CRPS %.4f  RMSE %.3f  PIT-KS %.4f\n", station, n, nll, crps, rmse, pit_ks)))
}

pkg_predict_nll <- function(mod, newdata) {   # the package's own predictSLGP_newNode (default WNN interpolation), draw-averaged;
  tryCatch({                                     # NA when the loaded build cannot predict from the object (2.0.0 on a dev-built model)
    pr <- suppressWarnings(predictSLGP_newNode(SLGPmodel = mod, newNodes = newdata))
    -mean(log(rowMeans(as.matrix(pr[, grep("^pdf_", colnames(pr)), drop = FALSE]))))
  }, error = function(e) NA_real_)
}
