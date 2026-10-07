# Install check for SLGP 2.0.0: re-run the package preprint's quakes chunks (Gautier, arXiv 2609.33827; code from
# github.com/AthenaisGautier/SLGPImplementation, code_replication_SLGP.R, chunks 1, 6-8, 13-14) and compare with the
# values printed in the paper. Then test predict(type = "density") with interpolateBasisFun = "nothing" off the
# quadrature grid (suspected to return 0 there).
# Usage: slgp/slgp_env.sh slgp/check_install.R   (slgp_env.sh sets PATH and the core cap)
suppressPackageStartupMessages(library(SLGP))
cat("SLGP", as.character(packageVersion("SLGP")), "\n")
data("quakes"); df <- quakes
range_response <- c(40, 680); range_x <- c(165, 190)
check <- function(what, got, expected, digits) cat(sprintf("  %-34s got %-12s paper %-12s %s\n", what, format(round(got, digits), nsmall = digits),
                                                           format(expected, nsmall = digits), if (round(got, digits) == expected) "OK" else "DIFFERS"))

# chunk 1: 1-D prior
modelPrior <- slgp(depth ~ long, data = df, method = "Prior",
                   basisFunctionsUsed = "RFF", interpolateBasisFun = "WNN",
                   hyperparams = list(lengthscale = c(0.15, 0.15), sigma2 = 1),
                   sigmaEstimationMethod = "heuristic",
                   predictorsLower = range_x[1], predictorsUpper = range_x[2],
                   responseRange = c(40, 680), seed = 1, opts = list(ndraws = 3),
                   opts_BasisFun = list(nFreq = 200, MatParam = 5/2))
# chunks 6-8: MAP and Laplace
modelMAP <- update(modelPrior, newdata = df, method = "MAP")
modelLaplace <- update(modelMAP, newdata = df, method = "Laplace")
# chunks 13-14: 2-D index, 750 / 250 split, held-out PIT
set.seed(1); id_train <- sample(seq_len(nrow(df)), size = 750)
df_train <- df[id_train, ]; df_test <- df[-id_train, ]
modelMAP2D <- slgp(depth ~ long + lat, data = df_train, method = "MAP",
                   basisFunctionsUsed = "RFF", interpolateBasisFun = "WNN",
                   sigmaEstimationMethod = "heuristic", seed = 1,
                   predictorsLower = c(165, -40), predictorsUpper = c(190, -10),
                   responseRange = range_response,
                   opts_BasisFun = list(nFreq = 250, MatParam = 5/2))
pit <- predict(modelMAP2D, type = "cdf", newdata = df_test)$cdf_1
ks <- suppressWarnings(ks.test(pit, "punif", 0, 1)); cvm <- goftest::cvm.test(pit)

cat("Preprint values (1-D: depth ~ long; 2-D: depth ~ long + lat, 750/250 split):\n")
check("1-D prior: sigma2", modelPrior@hyperparams$sigma2, 1.124, 3)
check("1-D prior: rank p", modelPrior@p, 400, 0)
check("1-D MAP: log-posterior", modelMAP@logPost, 655.461, 3)
check("1-D Laplace: log-posterior", modelLaplace@logPost, 655.461, 3)
check("1-D Laplace: Hessian condition", modelLaplace@diagnostics$hessian_cond, 121.5, 1)
check("2-D: sigma2", modelMAP2D@hyperparams$sigma2, 0.6967, 4)
check("2-D: log-posterior", modelMAP2D@logPost, 634.894, 3)
check("2-D held-out PIT: KS D", unname(ks$statistic), 0.0625, 4)
check("2-D held-out PIT: KS p", ks$p.value, 0.282, 3)
check("2-D held-out PIT: CvM omega2", unname(cvm$statistic), 0.3467, 4)
check("2-D held-out PIT: CvM p", cvm$p.value, 0.100, 3)

# off-grid predict with the exact scheme: fit 1-D MAP with interpolateBasisFun = "nothing", then ask for the density at
# depths ON the nIntegral = 101 quadrature grid and half a grid step OFF it
modelNothing <- update(modelPrior, newdata = df, method = "MAP", interpolateBasisFun = "nothing")
u <- seq(range_response[1], range_response[2], length.out = 101)
on <- data.frame(long = 180, depth = u[40:42]); off <- data.frame(long = 180, depth = (u[40:42] + u[41:43]) / 2)
pd <- function(nd, scheme) tryCatch(sprintf("%.3e", predict(modelNothing, newdata = nd, type = "density", interpolateBasisFun = scheme)$pdf_1),
                                     error = function(e) paste("ERROR:", conditionMessage(e)))
cat("predict(type = 'density') at long = 180 after a MAP fit with interpolateBasisFun = 'nothing':\n")
cat("  depths on the quadrature grid ", sprintf("%.1f", on$depth), ": nothing ->", pd(on, "nothing"), "| WNN ->", pd(on, "WNN"), "\n")
cat("  depths between grid nodes     ", sprintf("%.1f", off$depth), ": nothing ->", pd(off, "nothing"), "| WNN ->", pd(off, "WNN"), "\n")
