"""Target transforms: KDETransform maps y to u = F(y) in (0, 1) with a Gaussian-KDE CDF of the training targets (optionally reflected at a
hard lower bound). The spectral GP uses it as the fixed transform (--fixed_transform) and as the initialisation of its learnable transform.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid


def _gaussian_kde_density(grid: np.ndarray, y_train: np.ndarray, bandwidth: float, chunk: int = 200) -> np.ndarray:
    """(1/(n*h)) sum_i phi((grid - y_i)/h), chunked over `grid` so the (len(grid), n) pairwise
    matrix never fully materializes -- fine for the grid sizes here (thousands), but n_train can
    be tens of thousands."""

    n = len(y_train)
    inv_h = 1.0 / bandwidth
    norm = inv_h / (n * np.sqrt(2.0 * np.pi))
    density = np.empty(len(grid), dtype=np.float64)
    for start in range(0, len(grid), chunk):
        stop = min(start + chunk, len(grid))
        z = (grid[start:stop, None] - y_train[None, :]) * inv_h
        density[start:stop] = norm * np.sum(np.exp(-0.5 * z * z), axis=1)
    return density


_KDE_JAX = {}


def _gaussian_kde_density_jax(grid: np.ndarray, y_train: np.ndarray, bandwidth: float, max_elems: int = 2 ** 28) -> np.ndarray:
    """Same density as _gaussian_kde_density, on the default JAX device (the GPU) in FLOAT32: per grid point a log-sum-exp over the
    training targets (no fp32 underflow far from the data), chunked over the grid at a fixed chunk size (one compile); the
    normalisation and the final exp are done on the host in float64."""
    import jax
    import jax.numpy as jnp
    n = len(y_train)
    chunk = int(max(1, min(len(grid), max_elems // max(n, 1))))
    if "f" not in _KDE_JAX:
        _KDE_JAX["f"] = jax.jit(lambda g, y, ih: jax.nn.logsumexp(-0.5 * jnp.square((g[:, None] - y[None, :]) * ih), axis=1))
    f = _KDE_JAX["f"]
    c = float(np.mean(y_train))                                                          # centre before the fp32 cast
    yd = jnp.asarray(y_train - c, jnp.float32)
    gp = np.concatenate([grid - c, np.full((-len(grid)) % chunk, grid[-1] - c)])
    lse = np.concatenate([np.asarray(f(jnp.asarray(gp[s:s + chunk], jnp.float32), yd, jnp.float32(1.0 / bandwidth)), np.float64)
                          for s in range(0, len(gp), chunk)])[:len(grid)]
    return np.exp(lse - np.log(n * bandwidth * np.sqrt(2.0 * np.pi)))


class KDETransform:
    """Smooths with a fixed window in y-units (a Gaussian KDE), rather than binning by
    probability mass -- unlike QuantileSplineTransform, whose equal-probability bins are forced
    wide exactly where the data is sparse (the tails), silently averaging away any real structure
    there (see plot_transform_boundary_zoom.py). A KDE's window width doesn't grow in the tails,
    so it stays locally responsive there instead of collapsing to a near-flat density.

    `bandwidth_factor` multiplies a robust Silverman's-rule bandwidth (`0.9 * min(std, IQR/1.34) *
    n^(-1/5)`): 1.0 is the standard rule-of-thumb default, >1 smooths more aggressively, <1 tracks
    the sample more closely (approaching a noisy per-point estimate as it shrinks). The KDE is
    evaluated once on a fixed grid at fit time (density -> cumulative-trapezoid -> CDF); transform/
    inverse_transform/log_deriv all just interpolate that grid, so per-call cost doesn't depend on
    `n_train`.
    """

    def __init__(self, bandwidth_factor: float = 1.0, n_grid: int = 4000,
                 grid_margin_bandwidths: float = 6.0, eps: float = 1e-6, reflect_lower=None, use_jax: bool = False):
        """reflect_lower: if not None, a hard lower boundary b: the KDE is REFLECTED about b (density(y) = kde(y) + kde(2b - y) for
        y >= b, 0 below), so no probability mass leaks below the boundary and the density does not fall off towards it.
        use_jax: evaluate the KDE on the default JAX device (the GPU) in float32 (_gaussian_kde_density_jax) instead of numpy float64."""
        self.use_jax = use_jax
        self.bandwidth_factor = bandwidth_factor
        self.reflect_lower = reflect_lower
        self.n_grid = n_grid
        self.grid_margin_bandwidths = grid_margin_bandwidths
        self.eps = eps
        self.bandwidth = None
        self.grid_y = None
        self.grid_u = None
        self.grid_density = None

    def fit(self, y_train: np.ndarray) -> "KDETransform":
        y_train = np.asarray(y_train, dtype=np.float64).reshape(-1)
        n = len(y_train)

        std = np.std(y_train)
        q75, q25 = np.percentile(y_train, [75.0, 25.0])
        iqr = q75 - q25
        sigma_hat = min(std, iqr / 1.34) if iqr > 0 else std
        self.bandwidth = 0.9 * sigma_hat * n ** (-0.2) * self.bandwidth_factor

        margin = self.grid_margin_bandwidths * self.bandwidth
        kde = _gaussian_kde_density_jax if self.use_jax else _gaussian_kde_density
        if self.reflect_lower is not None:
            b = float(self.reflect_lower)
            assert y_train.min() >= b, "reflect_lower must not exceed the smallest training target"
            self.grid_y = np.linspace(b, y_train.max() + margin, self.n_grid)
            density = kde(self.grid_y, y_train, self.bandwidth) + kde(2.0 * b - self.grid_y, y_train, self.bandwidth)
        else:
            self.grid_y = np.linspace(y_train.min() - margin, y_train.max() + margin, self.n_grid)
            density = kde(self.grid_y, y_train, self.bandwidth)

        cdf = cumulative_trapezoid(density, self.grid_y, initial=0.0)
        total = cdf[-1]  # trapezoid integral over a finite grid, not exactly 1 -- renormalize both
        self.grid_u = cdf / total
        self.grid_density = density / total
        return self

    def transform(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        u = np.interp(y, self.grid_y, self.grid_u)  # clamps beyond the (generously margined) grid
        return np.clip(u, self.eps, 1.0 - self.eps)

    def inverse_transform(self, u) -> np.ndarray:
        u = np.clip(np.asarray(u, dtype=np.float64).reshape(-1), self.eps, 1.0 - self.eps)
        return np.interp(u, self.grid_u, self.grid_y)

    def log_deriv(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        density = np.interp(y, self.grid_y, self.grid_density)
        return np.log(np.maximum(density, 1e-300))

    def to_dict(self) -> dict:
        return {
            "grid_y": self.grid_y.tolist(),
            "grid_u": self.grid_u.tolist(),
            "grid_density": self.grid_density.tolist(),
            "bandwidth": self.bandwidth,
            "bandwidth_factor": self.bandwidth_factor,
            "n_grid": self.n_grid,
            "grid_margin_bandwidths": self.grid_margin_bandwidths,
            "eps": self.eps,
            "reflect_lower": self.reflect_lower,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KDETransform":
        transform = cls(bandwidth_factor=d["bandwidth_factor"], n_grid=d["n_grid"],
                         grid_margin_bandwidths=d["grid_margin_bandwidths"], eps=d["eps"], reflect_lower=d.get("reflect_lower"))
        transform.bandwidth = d["bandwidth"]
        transform.grid_y = np.asarray(d["grid_y"], dtype=np.float64)
        transform.grid_u = np.asarray(d["grid_u"], dtype=np.float64)
        transform.grid_density = np.asarray(d["grid_density"], dtype=np.float64)
        return transform
