# SLGP hyperparameter search of the comparison (called by common/select_slgp.py through slgp/slgp_env.sh): for every
# (ell_t, ell_x, sigma2 multiplier) of the grid, the MAP fit on <dir>/fit.csv (slgp_fit_model, the call of slgp_fit.R) and its
# exact held-out NLL on <dir>/hold.csv (score_exact). Both files hold TRAINING rows only (columns y, x1..xd); ell_x is shared by
# all covariates on their [0, 1] scale. Writes <dir>/grid.csv, one row per grid point, as it goes.
source(file.path("..", "slgp", "slgp_common.R"))
a <- get_args(list(dir = "", version = "cran", n_freq = 250, mat_param = 2.5, interp = "nothing", n_discret = 101, y_lo = NaN,
                   y_hi = NaN, y_margin = 0.05, seed = 1, grid_t = "0.05", grid_x = "0.15", grid_s2 = "1", n_grid = 1401))
load_slgp(a$version)
fit <- read.csv(file.path(a$dir, "fit.csv")); hold <- read.csv(file.path(a$dir, "hold.csv"))
xn <- setdiff(colnames(fit), "y"); d <- length(xn)
all_y <- c(fit$y, hold$y); w <- diff(range(all_y))                  # the support from all training rows, as slgp_fit.R does
yr <- c(min(all_y) - a$y_margin * w, max(all_y) + a$y_margin * w)
if (!is.nan(a$y_lo)) yr[1] <- a$y_lo
if (!is.nan(a$y_hi)) yr[2] <- a$y_hi
num <- function(s) as.numeric(strsplit(s, ",")[[1]])
grid <- expand.grid(ell_t = num(a$grid_t), ell_x = num(a$grid_x), sigma2_mult = num(a$grid_s2))
cat(sprintf("select: %d fit / %d held-out training rows, %d grid points, response range [%.4g, %.4g], basis %s\n",
            nrow(fit), nrow(hold), nrow(grid), yr[1], yr[2], a$interp))
X <- hold[, xn, drop = FALSE]; out <- file.path(a$dir, "grid.csv")
for (i in seq_len(nrow(grid))) {
  g <- grid[i, ]; ell <- c(g$ell_t, rep(g$ell_x, d))
  t0 <- Sys.time()
  m <- tryCatch(slgp_fit_model(fit, ell, "MAP", yr, n_freq = a$n_freq, mat_param = a$mat_param, seed = a$seed, interp = a$interp,
                               n_discret = a$n_discret, sigma2_mult = g$sigma2_mult), error = function(e) NULL)
  t_fit <- as.numeric(difftime(Sys.time(), t0, units = "secs")); t0 <- Sys.time()
  nll <- if (is.null(m)) NA else -mean(pmax(score_exact(m, X, hold$y, do.call(paste, X), n_grid = a$n_grid, keep_grid = FALSE)$rows$logp,
                                             log(1e-300)))
  row <- data.frame(g, sigma2 = if (is.null(m)) NA else m@hyperparams$sigma2, fit_seconds = t_fit,
                    score_seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")), holdout_nll = nll)
  write.table(row, out, sep = ",", row.names = FALSE, col.names = i == 1, append = i > 1)
  cat(sprintf("  ell_t %.3f ell_x %.3f s2 x%g: held-out NLL %.4f (fit %.1f s)\n", g$ell_t, g$ell_x, g$sigma2_mult, nll, t_fit))
}
