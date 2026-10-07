"""Metrics and seed mixtures of the comparison: verbatim copies of four functions of the project's benchmark harness (bench/metrics.py:
pit_ks, score; bench/ensemble.py: grid_crps, mixture; the project's benchmark harness), so that the comparison scripts need nothing
outside this folder.
  score(pred)       NLL, RMSE, MAE, PIT-KS, 90% / 50% coverage (and mean CRPS) from per-row arrays y, mean, logpdf_y, pit (crps)
  mixture(preds)    equal-weight mixture of runs scored on the same rows: log-mean-exp of the densities, mean of the CDFs at y, mean
                    of the means, CRPS from the mixture CDF on the shared y grid (grid_crps)
"""
import numpy as np
from scipy.special import logsumexp


def pit_ks(pit: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between the PIT sample and U(0, 1)."""
    p = np.sort(np.clip(np.asarray(pit, dtype=np.float64), 0.0, 1.0))
    n = len(p)
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - p), np.max(p - (i - 1) / n)))


def score(pred) -> dict:
    y = np.asarray(pred["y"], dtype=np.float64)
    mean = np.asarray(pred["mean"], dtype=np.float64)
    lp = np.asarray(pred["logpdf_y"], dtype=np.float64)
    pit = np.asarray(pred["pit"], dtype=np.float64)
    n = len(y)
    if n == 0:
        return {"n": 0}
    finite = np.isfinite(lp)
    out = {
        "n": int(n),
        "nll": float(-lp.mean()) if finite.all() else float("inf"),
        "nll_finite": float(-lp[finite].mean()) if finite.any() else float("nan"),
        "n_nonfinite_logpdf": int((~finite).sum()),
        "rmse": float(np.sqrt(np.mean((mean - y) ** 2))),
        "mae": float(np.mean(np.abs(mean - y))),
        "pit_ks": pit_ks(pit),
        "cov90": float(np.mean((pit >= 0.05) & (pit <= 0.95))),
        "cov50": float(np.mean((pit >= 0.25) & (pit <= 0.75))),
    }
    if "crps" in pred:
        out["crps"] = float(np.mean(np.asarray(pred["crps"], dtype=np.float64)))
    return out


def grid_crps(cdf, grid, y):
    """CRPS(F, y) = int (F(t) - 1{t >= y})^2 dt with F known on the grid: trapezoid on [g_0, g_G] with the indicator split at y, plus
    the exact |y - g| beyond the grid ends (F = 0 below and 1 above them)."""
    g = np.asarray(grid, np.float64)
    F = np.asarray(cdf, np.float64)
    H = (g[None, :] >= y[:, None]).astype(np.float64)
    inner = np.trapezoid((F - H) ** 2, g, axis=1)
    j = np.clip(np.searchsorted(g, y), 1, len(g) - 1)                              # the cell holding y: replace its trapezoid by the exact split
    rows = np.arange(len(y))
    a, b = g[j - 1], g[j]
    inside = (y > g[0]) & (y < g[-1])
    Fa, Fb = F[rows, j - 1], F[rows, j]
    t = np.where(inside, (y - a) / np.maximum(b - a, 1e-300), 0.0)
    Fy = Fa + t * (Fb - Fa)
    exact = (y - a) * (Fa ** 2 + Fy ** 2) / 2 + (b - y) * ((1 - Fy) ** 2 + (1 - Fb) ** 2) / 2
    approx = (b - a) * ((Fa - H[rows, j - 1]) ** 2 + (Fb - H[rows, j]) ** 2) / 2
    inner = inner + np.where(inside, exact - approx, 0.0)
    return inner + np.maximum(g[0] - y, 0.0) + np.maximum(y - g[-1], 0.0)


def mixture(preds):
    """preds: list of dicts of member arrays (same rows, same grid) -> the mixture's header arrays."""
    M = len(preds)
    lp = logsumexp(np.stack([p["logpdf_y"] for p in preds]), axis=0) - np.log(M)
    cdf = np.mean([p["cdf"].astype(np.float64) for p in preds], axis=0)
    y = preds[0]["y"]
    return {"row_id": preds[0]["row_id"], "y": y, "mean": np.mean([p["mean"] for p in preds], axis=0), "logpdf_y": lp,
            "pit": np.mean([p["pit"] for p in preds], axis=0), "crps": grid_crps(cdf, preds[0]["y_grid"], y)}
