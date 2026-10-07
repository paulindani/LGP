"""Metrics computed directly from the closed-form predictive distributions saved by
`algorithms/predictive_export.py` (test_nll, CRPS, and a Kolmogorov-Smirnov test for
PIT uniformity) -- no model reload needed, everything works off the exported `.npz`/
`.json` pairs in a `results/predictions_*` directory.

Two `distribution_type`s are supported (matching predictive_export.py):
  - "spline_mixture" (quinn, gp_laplace): mixture weights over an M-spline/I-spline
    basis in normalized z-space.
  - "gaussian_mixture_mc" / "gaussian_mixture_kde" (mdn_bnn, crps_ensemble): mixture-
    of-Gaussians, optionally with an extra "MC draw" axis (mdn_bnn) that gets folded
    into the mixture at 1/n_mc weight each.

Density and CDF are evaluated in closed form for both families -- no sampling. CRPS
is the one exception: no family here has a closed-form CRPS (spline mixtures have no
such formula at all; a Gaussian-mixture pairwise formula exists but would need a
separate code path just for that family), so it's estimated via numerical integration
of the CDF over a y-space grid -- CRPS(F, y) = integral (F(z) - 1{z>=y})^2 dz -- reusing
the same `*_cdf_grid` helpers for both families instead of a second, family-specific
implementation. The Gaussian-mixture `*_cdf_grid` (mdn_bnn, crps_ensemble) runs on GPU
via jax -- crps_ensemble's mixture size K (pooled KDE atoms, low thousands) makes its
(n_test, K, n_grid) `ndtr` evaluation a few billion transcendental calls, which ran
single-threaded on CPU (scipy's `ndtr` is a ufunc, not a BLAS call, so this process's
BLAS thread caps don't parallelize it). No jax import at module level -- as in
predictive_export.py, only imported inside the function that needs it, and GPU
selection is a no-op if a caller (e.g. analyze_predictions.py) already pinned one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import kstest


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@dataclass
class Run:
    run_id: str
    path: Path
    arrays: dict
    meta: dict

    @property
    def dataset(self) -> str:
        return self.meta["dataset"]

    @property
    def model(self) -> str:
        return self.meta["model"]

    @property
    def seed(self):
        return self.meta["seed"]

    @property
    def distribution_type(self) -> str:
        return self.meta["distribution_type"]

    @property
    def y_test(self) -> np.ndarray:
        return np.asarray(self.arrays["y_test"], dtype=np.float64).reshape(-1)

    @property
    def pit(self) -> np.ndarray:
        return np.asarray(self.arrays["pit"], dtype=np.float64).reshape(-1)


def load_predictions(predictions_dir) -> list[Run]:
    """Loads every `<run_id>.npz` + `<run_id>.json` pair under `predictions_dir`.

    Tolerates a directory that a benchmark sweep is still actively writing into: a
    file that fails to parse (e.g. an `.npz` mid-write) is skipped with a warning
    rather than aborting the whole load.
    """

    predictions_dir = Path(predictions_dir)
    runs = []
    for npz_path in sorted(predictions_dir.glob("*.npz")):
        json_path = npz_path.with_suffix(".json")
        if not json_path.exists():
            continue
        try:
            arrays = dict(np.load(npz_path))
            meta = json.loads(json_path.read_text())
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: skipping {npz_path.name} (failed to load: {exc!r}) -- likely still being written")
            continue
        runs.append(Run(run_id=meta["run_id"], path=npz_path, arrays=arrays, meta=meta))
    return runs


# ---------------------------------------------------------------------------
# Gaussian-mixture family (mdn_bnn, crps_ensemble): flatten to a common (n_test, K)
# (location, scale, weight) representation, folding mdn_bnn's extra MC-draw axis in
# at 1/n_mc weight each so both families share one density/CDF implementation below.
# ---------------------------------------------------------------------------


def _flatten_gaussian_mixture(run: Run):
    if run.distribution_type == "gaussian_mixture_mc":
        mean, std, weight = run.arrays["mean"], run.arrays["std"], run.arrays["weight"]
        n_test, n_mc, _n_components = mean.shape
        loc = mean.reshape(n_test, -1).astype(np.float64)
        scale = std.reshape(n_test, -1).astype(np.float64)
        w = (weight / n_mc).reshape(n_test, -1).astype(np.float64)
        return loc, scale, w
    if run.distribution_type == "gaussian_mixture_kde":
        return (
            run.arrays["location"].astype(np.float64),
            run.arrays["scale"].astype(np.float64),
            run.arrays["weight"].astype(np.float64),
        )
    raise ValueError(f"not a gaussian-mixture distribution_type: {run.distribution_type!r}")


def _gaussian_mixture_density(loc, scale, weight, y):
    z = (np.asarray(y).reshape(-1, 1) - loc) / scale
    pdf = np.exp(-0.5 * z**2) / (scale * np.sqrt(2.0 * np.pi))
    return np.sum(weight * pdf, axis=-1)


_CRPS_GPU_CHUNK_TARGET_ELEMENTS = 5 * 10**7  # ~200MB per (batch, K, G) float32 chunk on GPU


def _select_and_pin_gpu() -> Optional[str]:
    """Picks the GPU with the most free memory and pins CUDA_VISIBLE_DEVICES before
    jax is ever imported in this process. Copy of kernel_calibration_test.py's
    select_and_pin_gpu / analyze_predictions.py's _select_idle_gpu -- not imported
    from kernel_calibration_test.py because that module imports FROM this one
    (Run, _default_grid, _flatten_gaussian_mixture), so importing it back here would
    be circular. No-op if CUDA_VISIBLE_DEVICES is already set (e.g. by a caller like
    analyze_predictions.py that already selected a GPU for the whole process)."""

    import os
    import subprocess

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    rows = [line.split(",") for line in result.stdout.splitlines() if line.strip()]
    if not rows:
        return None
    free = [int(free_mib) for _idx, free_mib in rows]
    best = max(range(len(rows)), key=free.__getitem__)
    gpu_index = rows[best][0].strip()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_index
    print(f"[calibration_metrics] selected GPU {gpu_index} (most free memory) for CRPS")
    return gpu_index


def _gaussian_mixture_cdf_grid(loc, scale, weight, grid):
    """CDF at a shared `grid` (G,) for every test row, on GPU via jax -- crps_ensemble's
    K (pooled KDE atoms) can be in the low thousands, so the (n_test, K, G) elementwise
    `ndtr` evaluation this needs is a few billion transcendental evaluations; CPU/scipy
    ran this single-threaded (ndtr is a ufunc, not a BLAS call, so the process's BLAS
    thread caps don't parallelize it) and in float64. This mirrors
    kernel_calibration_test.py's `_gaussian_mixture_grid_matrices`: float32, batched
    over test rows to bound peak GPU memory (not for CPU-thread parallelism -- the
    whole batch's `ndtr` call is one GPU-resident op regardless of chunking), batch
    size picked from K*G so peak chunk memory stays roughly constant regardless of how
    many mixture components a given model's family happens to have."""

    import jax.numpy as jnp
    from jax.scipy.special import ndtr

    _select_and_pin_gpu()

    n_test, k = loc.shape
    g = len(grid)
    loc = jnp.asarray(loc, dtype=jnp.float32)
    scale = jnp.asarray(scale, dtype=jnp.float32)
    weight = jnp.asarray(weight, dtype=jnp.float32)
    grid = jnp.asarray(grid, dtype=jnp.float32)

    batch_size = max(1, _CRPS_GPU_CHUNK_TARGET_ELEMENTS // (k * g))
    parts = []
    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        z = (grid[None, None, :] - loc[start:end, :, None]) / scale[start:end, :, None]
        parts.append(jnp.sum(weight[start:end, :, None] * ndtr(z), axis=1))
    return np.asarray(jnp.concatenate(parts), dtype=np.float64)


# ---------------------------------------------------------------------------
# Spline-mixture family (quinn, gp_laplace): reuse the exact basis machinery from
# models/quinn.py that predictive_export.py already builds on for PIT.
# ---------------------------------------------------------------------------


def _spline_basis_eval(z, n_knots: int, degree: int, convention: str, derivs: int, return_to_zero: bool):
    import jax.numpy as jnp

    from models.quinn import _i_spline_basis, _m_spline_basis

    z = jnp.clip(jnp.asarray(z, dtype=jnp.float32).reshape(-1), 1e-6, 1.0 - 1e-6)
    basis = _m_spline_basis(z, n_knots, degree=degree) if derivs == 1 else _i_spline_basis(z, n_knots, degree=degree)
    if convention == "quinn_dropped":
        basis = basis[:, 1:]
        if return_to_zero:
            basis = basis[:, :-1]
    elif convention != "raw":
        raise ValueError(f"unknown basis_convention: {convention!r}")
    return np.asarray(basis)


def _y_to_z_and_jacobian(meta, y):
    """`y -> z` plus `dz/dy` at those points, using whichever target transform the run's
    metadata carries:
      - `transform_class`/`transform_state` (current): any of KDETransform,
        QuantileSplineTransform, or the legacy ECDFTransform, reconstructed from
        `data.target_transform` by class name, per-point Jacobian.
      - `ecdf_transform` (older runs from before the generic scheme existed): always
        ECDFTransform, per-point Jacobian.
      - otherwise: the original affine min-max map (constant Jacobian `1/y_scale`), from
        either the oldest runs or the not-yet-ported fit_gp_laplace_rff_benchmark.py /
        fit_gp_laplace_bo_benchmark.py scripts.
    """

    y = np.asarray(y).reshape(-1)
    if "transform_class" in meta or "ecdf_transform" in meta:
        transform = _rebuild_transform(meta)
        return transform.transform(y), np.exp(transform.log_deriv(y))

    y_scale = meta.get("y_scale", meta["y_max"] - meta["y_min"])
    z = np.clip((y - meta["y_min"]) / y_scale, 1e-6, 1.0 - 1e-6)
    return z, np.full_like(z, 1.0 / y_scale)


def _y_support_bounds(meta) -> tuple[float, float]:
    """The spline mixture's support in y-units. z lives on [0, 1] by construction, so the
    y-support is just that interval pulled back through whichever transform the run carries --
    the generalization of the `y_min`/`y_max` the affine-only exports used to store directly."""

    if "transform_class" in meta or "ecdf_transform" in meta:
        transform = _rebuild_transform(meta)
        eps = getattr(transform, "eps", 1e-6)
        lo, hi = transform.inverse_transform(np.array([eps, 1.0 - eps]))
        return float(lo), float(hi)
    return float(meta["y_min"]), float(meta["y_max"])


def _rebuild_transform(meta):
    """Reconstruct the fitted target transform stored in a run's metadata."""

    import data.target_transform as target_transform

    if "transform_class" in meta:
        cls = getattr(target_transform, meta["transform_class"])
        return cls.from_dict(meta["transform_state"])
    return target_transform.ECDFTransform.from_dict(meta["ecdf_transform"])


def _spline_mixture_density(run: Run, y):
    meta = run.meta
    weights = run.arrays["weights"].astype(np.float64)
    z, jacobian = _y_to_z_and_jacobian(meta, y)
    basis = _spline_basis_eval(
        z, meta["n_knots"], meta["degree"], meta["basis_convention"], derivs=1,
        return_to_zero=meta.get("return_to_zero", False),
    )  # (n_test, n_basis), paired row-for-row with z (basis depends only on z)
    density_z = np.sum(weights * basis, axis=-1) / np.sum(weights, axis=-1)
    return density_z * jacobian  # z -> y change-of-variables Jacobian


def _spline_mixture_cdf_grid(run: Run, grid, weights=None):
    """`weights` defaults to `run.arrays["weights"]` but can be overridden with a
    row-subset/derived array (e.g. by algorithms/kernel_calibration_test.py, which
    needs the same basis-evaluation logic but isn't always working with the full,
    unmodified per-run weights array)."""

    meta = run.meta
    if weights is None:
        weights = run.arrays["weights"]
    weights = np.asarray(weights, dtype=np.float64)
    z_grid, _ = _y_to_z_and_jacobian(meta, grid)
    basis = _spline_basis_eval(
        z_grid, meta["n_knots"], meta["degree"], meta["basis_convention"], derivs=0,
        return_to_zero=meta.get("return_to_zero", False),
    )  # (G, n_basis)
    w = weights / np.sum(weights, axis=-1, keepdims=True)
    return w @ basis.T  # (n_test, G)


# ---------------------------------------------------------------------------
# Public metrics
# ---------------------------------------------------------------------------


def compute_density_at_y(run: Run) -> np.ndarray:
    """Exact predictive density at each run's own y_test, in y-units."""

    if run.distribution_type == "spline_mixture":
        return _spline_mixture_density(run, run.y_test)
    loc, scale, weight = _flatten_gaussian_mixture(run)
    return _gaussian_mixture_density(loc, scale, weight, run.y_test)


def compute_nll(run: Run) -> float:
    density = np.clip(compute_density_at_y(run), 1e-300, None)
    return float(np.mean(-np.log(density)))


def _default_grid(y: np.ndarray, n_grid: int, pad_frac: float) -> np.ndarray:
    """Shared grid convention (also used by algorithms/kernel_calibration_test.py):
    `n_grid` points spanning `y`'s own [min, max] + `pad_frac` padding on each side."""

    y_lo, y_hi = float(np.min(y)), float(np.max(y))
    pad = pad_frac * max(y_hi - y_lo, 1e-6)
    return np.linspace(y_lo - pad, y_hi + pad, n_grid)


def compute_crps(run: Run, n_grid: int = 400, pad_frac: float = 0.15) -> float:
    """CRPS(F, y) = integral_R (F(z) - 1{z >= y})^2 dz, via trapezoidal integration of
    the exact CDF on a grid spanning this run's own y_test range (+ padding). No
    closed form is used -- see module docstring -- so accuracy is grid-resolution
    limited; `n_grid=400` is a few-percent-level approximation, adequate for a first
    calibration study, not a high-precision benchmark number.
    """

    y = run.y_test
    grid = _default_grid(y, n_grid, pad_frac)

    if run.distribution_type == "spline_mixture":
        cdf = _spline_mixture_cdf_grid(run, grid)
    else:
        loc, scale, weight = _flatten_gaussian_mixture(run)
        cdf = _gaussian_mixture_cdf_grid(loc, scale, weight, grid)

    indicator = (grid[None, :] >= y[:, None]).astype(np.float64)
    crps_per_point = np.trapezoid((cdf - indicator) ** 2, grid, axis=1)
    return float(np.mean(crps_per_point))


def compute_predictive_mean(run: Run, n_grid: int = 400) -> np.ndarray:
    """Exact predictive mean E[Y] per test row, in y-units. Gaussian-mixture families
    have a closed form (weight-averaged component locations); the spline-mixture
    family has bounded support in [y_min, y_max] by construction (z is a change of
    variables onto that interval), so E[Y] is computed via the boundary-integral
    identity E[Y] = y_min + integral_{y_min}^{y_max} (1 - F(y)) dy, reusing the same
    CDF-grid machinery as compute_crps.
    """

    if run.distribution_type == "spline_mixture":
        y_lo, y_hi = _y_support_bounds(run.meta)
        grid = np.linspace(y_lo, y_hi, n_grid)
        cdf = _spline_mixture_cdf_grid(run, grid)
        return y_lo + np.trapezoid(1.0 - cdf, grid, axis=1)
    loc, scale, weight = _flatten_gaussian_mixture(run)
    return np.sum(weight * loc, axis=-1)


def _spline_mixture_density_grid(run: Run, grid) -> np.ndarray:
    """(n_test, len(grid)) predictive density in y-units -- the density counterpart of
    `_spline_mixture_cdf_grid`, which gives the CDF on the same grid."""

    meta = run.meta
    weights = np.asarray(run.arrays["weights"], dtype=np.float64)
    z_grid, jacobian = _y_to_z_and_jacobian(meta, grid)
    basis = _spline_basis_eval(
        z_grid, meta["n_knots"], meta["degree"], meta["basis_convention"], derivs=1,
        return_to_zero=meta.get("return_to_zero", False),
    )  # (G, n_basis)
    w = weights / np.sum(weights, axis=-1, keepdims=True)
    return (w @ basis.T) * jacobian[None, :]  # (n_test, G), z -> y change of variables


def compute_predictive_entropy(run: Run, n_grid: int = 1024) -> np.ndarray:
    """Differential entropy H(p_i) = -integral p_i log p_i dy of each test point's predictive,
    in nats, y-units.

    This is the model's *own expectation* of its NLL contribution: for a correctly specified
    predictive, E_{y ~ true}[-log p_i(y)] = H(p_i). Comparing the realized -log p_i(y_i) against
    H(p_i) therefore localizes miscalibration per test point (see
    plot_excess_surprise.py) in a way the pooled NLL cannot.

    Differential entropy is not bounded below by zero -- a predictive concentrated on a narrow
    y-range has H < 0 -- so treat these as differences against realized NLL, never as ratios.
    """

    if run.distribution_type != "spline_mixture":
        return _gaussian_mixture_surprise_terms(run, n_grid=n_grid)[0]
    y_lo, y_hi = _y_support_bounds(run.meta)
    grid = np.linspace(y_lo, y_hi, n_grid)  # support is exactly [y_lo, y_hi]; no padding needed
    density = _spline_mixture_density_grid(run, grid)
    safe = np.clip(density, 1e-300, None)
    integrand = np.where(density > 0.0, -density * np.log(safe), 0.0)
    return np.trapezoid(integrand, grid, axis=1)


def _gaussian_mixture_surprise_terms(run: Run, n_grid: int, sigma_span: float = 8.0):
    """(entropy, surprise-PIT) for a Gaussian-mixture predictive, by quadrature on a PER-ROW grid.

    A single shared grid would be wrong here: the mixture's support is unbounded and component
    scales span two orders of magnitude within a dataset, so one grid wide enough for the broadest
    row leaves the narrowest row's density resolved by a handful of points. Each row instead gets
    its own [min(loc - sigma_span*scale), max(loc + sigma_span*scale)] span.

    On GPU via jax, batched over rows, for the same reason as `_gaussian_mixture_cdf_grid`: with
    K in the thousands the (batch, K, G) evaluation is billions of transcendental ops.
    """

    import jax.numpy as jnp

    _select_and_pin_gpu()

    loc, scale, weight = _flatten_gaussian_mixture(run)
    density_at_y = compute_density_at_y(run)
    n_test, k = loc.shape

    lo = np.min(loc - sigma_span * scale, axis=1)
    hi = np.max(loc + sigma_span * scale, axis=1)

    loc_j = jnp.asarray(loc, dtype=jnp.float32)
    scale_j = jnp.asarray(scale, dtype=jnp.float32)
    weight_j = jnp.asarray(weight, dtype=jnp.float32)
    unit = jnp.linspace(0.0, 1.0, n_grid, dtype=jnp.float32)

    batch_size = max(1, _CRPS_GPU_CHUNK_TARGET_ELEMENTS // (k * n_grid))
    entropy = np.empty(n_test, dtype=np.float64)
    pit = np.empty(n_test, dtype=np.float64)
    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        lo_b = jnp.asarray(lo[start:end], dtype=jnp.float32)[:, None]
        hi_b = jnp.asarray(hi[start:end], dtype=jnp.float32)[:, None]
        grid_b = lo_b + (hi_b - lo_b) * unit[None, :]          # (b, G), each row its own span
        step = (hi_b - lo_b) / (n_grid - 1)                     # (b, 1)

        z = (grid_b[:, None, :] - loc_j[start:end, :, None]) / scale_j[start:end, :, None]
        pdf = jnp.exp(-0.5 * z * z) / (scale_j[start:end, :, None] * jnp.sqrt(2.0 * jnp.pi))
        density = jnp.sum(weight_j[start:end, :, None] * pdf, axis=1)  # (b, G)

        safe = jnp.clip(density, 1e-300, None)
        entropy[start:end] = np.asarray(
            jnp.sum(jnp.where(density > 0, -density * jnp.log(safe), 0.0) * step, axis=1)
        )
        threshold = jnp.asarray(density_at_y[start:end], dtype=jnp.float32)[:, None]
        pit[start:end] = np.asarray(jnp.sum(density * (density >= threshold) * step, axis=1))
    return entropy, np.clip(pit, 0.0, 1.0)


def compute_surprise_pit(run: Run, n_grid: int = 2048, chunk: int = 2000) -> np.ndarray:
    """PIT of the excess-surprise statistic against its own null distribution.

    Per test point, the plotted statistic is T_i = -log p_i(y_i) - H(p_i). Its reference
    distribution is the one it would follow if the observation really came from the predictive:
    T*_i = -log p_i(Y) - H(p_i) with Y ~ p_i. This returns u_i = P[T*_i <= T_i], which is
    Uniform[0, 1] exactly when p_i is correctly specified -- so deviation from uniform is the
    calibration signal, on a fixed [0, 1] scale rather than the unbounded nats scale.

    The per-point constant H(p_i) cancels on both sides, so it reduces to a plain integral:

        T*_i <= T_i  <=>  -log p_i(Y) <= -log p_i(y_i)  <=>  p_i(Y) >= p_i(y_i)
        u_i = P[p_i(Y) >= p_i(y_i)] = integral p_i(y) 1[p_i(y) >= p_i(y_i)] dy

    (This coincides with the predictive mass of the highest-density region at the observation's
    density level -- the HDR-PIT of Hyndman 1996 -- if a literature reference is wanted.)
    """

    if run.distribution_type != "spline_mixture":
        return _gaussian_mixture_surprise_terms(run, n_grid=n_grid)[1]

    meta = run.meta
    y_lo, y_hi = _y_support_bounds(meta)
    grid = np.linspace(y_lo, y_hi, n_grid)
    dy = float(grid[1] - grid[0])

    z_grid, jacobian = _y_to_z_and_jacobian(meta, grid)
    basis = _spline_basis_eval(
        z_grid, meta["n_knots"], meta["degree"], meta["basis_convention"], derivs=1,
        return_to_zero=meta.get("return_to_zero", False),
    )  # (G, n_basis) -- depends only on the grid, so it is built once and reused per chunk
    weights = np.asarray(run.arrays["weights"], dtype=np.float64)
    w = weights / np.sum(weights, axis=-1, keepdims=True)

    density_at_y = compute_density_at_y(run)
    out = np.empty(len(density_at_y), dtype=np.float64)
    for start in range(0, len(density_at_y), chunk):
        stop = min(start + chunk, len(density_at_y))
        density = (w[start:stop] @ basis.T) * jacobian[None, :]  # (c, G), y-units
        # Rectangle rule, not trapezoid: the integrand is p * indicator, and the indicator's
        # jump would be mis-weighted by trapezoid's endpoint averaging.
        mask = density >= density_at_y[start:stop, None]
        out[start:stop] = np.sum(density * mask, axis=1) * dy
    return np.clip(out, 0.0, 1.0)


def compute_density_mass(run: Run, n_grid: int = 1024) -> np.ndarray:
    """integral p_i dy per test point -- should be ~1. A grid-resolution sanity check for
    `compute_predictive_entropy`, whose accuracy is limited by the same quadrature."""

    y_lo, y_hi = _y_support_bounds(run.meta)
    grid = np.linspace(y_lo, y_hi, n_grid)
    return np.trapezoid(_spline_mixture_density_grid(run, grid), grid, axis=1)


def compute_rmse(run: Run, n_grid: int = 400) -> float:
    """RMSE of the predictive mean against y_test -- a point-forecast summary
    alongside the proper scoring rules (NLL, CRPS) above."""

    pred_mean = compute_predictive_mean(run, n_grid=n_grid)
    return float(np.sqrt(np.mean((pred_mean - run.y_test) ** 2)))


def _row_subset(run: Run, a: int, b: int) -> Run:
    """A view of `run` restricted to test rows [a, b) (weights / y_test / pit), for chunked grid evaluations."""
    arr = {k: (v[a:b] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(run.y_test) else v) for k, v in run.arrays.items()}
    return Run(run_id=run.run_id, path=run.path, arrays=arr, meta=run.meta)


def photoz_trio(median_pred: np.ndarray, y: np.ndarray, outlier_cut: float = 0.15) -> dict:
    """Photometric-redshift point metrics on dz = (z_pred - z_spec) / (1 + z_spec) with z_pred = predictive median:
    bias (mean and median of dz), sigma_NMAD = 1.4826 * median|dz - median(dz)|, outlier fraction |dz| > cut."""
    dz = (np.asarray(median_pred, np.float64) - y) / (1.0 + y)
    med = float(np.median(dz))
    return {"pz_bias": float(np.mean(dz)), "pz_bias_median": med, "pz_nmad": float(1.4826 * np.median(np.abs(dz - med))),
            "pz_outlier": float(np.mean(np.abs(dz) > outlier_cut))}


def compute_cde_and_photoz(run: Run, n_grid: int = 400, pad_frac: float = 0.15, n_grid_median: int = 2000, n_grid_cde: int = 2000,
                           chunk: int = 1024) -> dict:
    """CDE loss (Izbicki & Lee 2016: E int p(z|x)^2 dz - 2 E p(y|x)) integrated on a `n_grid_cde`-point grid (the shared grid
    convention's range; 2000 points -- the 400-point default under-resolves sharp predictives by ~0.02 on teddy, 2000 vs 5000 agree
    to 0.002; rows are processed in chunks), and the photo-z trio from the predictive median (CDF grid with `n_grid_median`
    points, linear inversion at 0.5).  `n_grid` is accepted for signature compatibility only."""
    y = run.y_test
    grid = _default_grid(y, n_grid_cde, pad_frac)
    int_p2 = np.concatenate([np.trapezoid(_spline_mixture_density_grid(_row_subset(run, a, a + chunk), grid) ** 2, grid, axis=1)
                             for a in range(0, len(y), chunk)])
    cde_i = int_p2 - 2.0 * compute_density_at_y(run)
    grid_m = _default_grid(y, n_grid_median, pad_frac)
    cdf = _spline_mixture_cdf_grid(run, grid_m)
    median = np.array([np.interp(0.5, cdf[i], grid_m) for i in range(len(y))])
    out = {"cde": float(np.mean(cde_i))}
    out.update(photoz_trio(median, y))
    return out


def compute_pit_ks(pit: np.ndarray) -> tuple[float, float]:
    """Kolmogorov-Smirnov test of PIT ~ Uniform(0, 1): returns (D statistic, p-value).
    D is the supremum |ECDF(pit) - CDF_uniform|; a small p-value rejects calibration.
    """

    result = kstest(pit, "uniform")
    return float(result.statistic), float(result.pvalue)


@dataclass
class RunMetrics:
    run_id: str
    dataset: str
    model: str
    seed: object
    n_test: int
    nll: float
    rmse: float
    crps: Optional[float]
    ks_stat: float
    ks_pvalue: float
    cde: Optional[float] = None          # CDE loss (Izbicki & Lee): E[int p(z|x)^2 dz] - 2 E[p(y|x)]  (spline mixtures only)
    pz_bias: Optional[float] = None      # photo-z trio on dz = (median_pred - y) / (1 + y): mean(dz)
    pz_nmad: Optional[float] = None      #   1.4826 * median|dz - median(dz)|
    pz_outlier: Optional[float] = None   #   fraction |dz| > 0.15
    pz_bias_median: Optional[float] = None


def compute_run_metrics(run: Run, n_grid: int = 400, compute_crps_metric: bool = True) -> RunMetrics:
    """`compute_crps_metric=False` skips the (currently slow for large-K mixtures,
    e.g. crps_ensemble's pooled KDE atoms) CRPS grid-integration -- see
    `compute_crps`'s docstring -- leaving `crps=None` so NLL/RMSE/PIT/KS are still
    available without paying that cost. RMSE's own grid-integration (spline-mixture
    runs only; Gaussian-mixture families use a closed form) is cheap regardless of
    model, since it's driven by the small spline basis size, not a mixture's
    component count -- so it's always computed."""

    ks_stat, ks_pvalue = compute_pit_ks(run.pit)
    extra = compute_cde_and_photoz(run, n_grid=n_grid) if run.distribution_type == "spline_mixture" else {}
    return RunMetrics(
        run_id=run.run_id,
        dataset=run.dataset,
        model=run.model,
        seed=run.seed,
        n_test=len(run.y_test),
        nll=compute_nll(run),
        rmse=compute_rmse(run, n_grid=n_grid),
        crps=compute_crps(run, n_grid=n_grid) if compute_crps_metric else None,
        **extra,
        ks_stat=ks_stat,
        ks_pvalue=ks_pvalue,
    )
