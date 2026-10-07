"""Flow-Spline: the conditional neural spline flow baseline of the tabular CDE benchmark of Izbicki et al. (hal-05755173, TMLR 09/2026),
ported from github.com/rizbicki/tabDensityComparisons at commit 1f223e9 (Apache-2.0): models/baselines.py (the spline, the model, the
training loop, the gridded prediction), models/tuning.py (the random search) and evaluation/metrics.py (the CDE loss it selects by).

The model is a 1-D flow on the standardised response: n_layers monotone rational-quadratic spline layers with linear tails (Durkan et
al. 2019) on a standard Gaussian base, the 3 K + 1 parameters of every layer produced by its own two-hidden-layer ReLU MLP of x.

What is the authors' code and what is not:
* `_rational_quadratic_spline` is verbatim;
* `ConditionalSplineFlow`, `fit_flow_spline` and `grid_density` are `normalizing_flow_density` cut into the model, its training half
  and its prediction half (same statements, same order of random-number draws: with the same seed on the CPU the gridded density is
  the one their function returns); `tune_flow_spline` is `tune_density_method` + `normalizing_flow_density_tuned`, `grid_scores` the
  CDE-loss / log-likelihood part of `compute_all_metrics`;
* changes: the fit returns the model instead of a density table; the seed reaches the fit (their tuned wrapper drops it, so all their
  fits run with 42 -- the default here); the 2500-step budget is an argument; the tuning loop scores a fold as failed only on a
  RuntimeError (CUDA out of memory), theirs on any exception;
* `exact_scores` is new: the metrics of the flow's own density instead of the 200-point renormalised grid of the benchmark.
"""
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold

_trapz = getattr(np, "trapezoid", None) or np.trapz

FLOW_SPACE = {
    'n_bins':       [4, 8, 12],
    'n_layers':     [2, 3, 4],
    'hidden_units': [32, 64, 128],
    'lr':           [1e-3, 2e-3, 5e-3],
    'weight_decay': [1e-6, 1e-5, 1e-4],
}


def flow_torch_device(requested):
    """Map the CLI-style device string onto a PyTorch device."""
    if requested == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested for Flow-Spline, but no CUDA device is available")
        return torch.device('cuda')
    if requested == 'cpu':
        return torch.device('cpu')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _rational_quadratic_spline(inputs, widths, heights, derivatives,
                               tail_bound, inverse=False,
                               min_bin_width=1e-3, min_bin_height=1e-3,
                               min_derivative=1e-3):
    """Apply a monotone rational-quadratic spline with linear tails."""
    outputs = inputs.clone()
    logabsdet = torch.zeros_like(inputs)
    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    if not torch.any(inside):
        return outputs, logabsdet

    x_in = inputs[inside]
    w_in = widths[inside]
    h_in = heights[inside]
    d_in = derivatives[inside].clone()
    n_bins = w_in.shape[1]

    width_budget = 2 * tail_bound - min_bin_width * n_bins
    height_budget = 2 * tail_bound - min_bin_height * n_bins
    if width_budget <= 0 or height_budget <= 0:
        raise ValueError("tail_bound is too small for the requested spline configuration")

    w_in = min_bin_width + width_budget * torch.softmax(w_in, dim=1)
    h_in = min_bin_height + height_budget * torch.softmax(h_in, dim=1)
    d_in = min_derivative + torch.nn.functional.softplus(d_in)
    d_in[:, 0] = 1.0
    d_in[:, -1] = 1.0

    cumwidths = torch.cumsum(w_in, dim=1)
    cumwidths = torch.cat(
        [torch.full((w_in.shape[0], 1), -tail_bound, device=w_in.device, dtype=w_in.dtype),
         -tail_bound + cumwidths],
        dim=1,
    )
    cumheights = torch.cumsum(h_in, dim=1)
    cumheights = torch.cat(
        [torch.full((h_in.shape[0], 1), -tail_bound, device=h_in.device, dtype=h_in.dtype),
         -tail_bound + cumheights],
        dim=1,
    )
    delta = h_in / w_in

    bin_locations = cumheights[:, 1:-1] if inverse else cumwidths[:, 1:-1]
    bin_idx = torch.sum(x_in[:, None] >= bin_locations, dim=1).unsqueeze(1)

    input_cumwidths = cumwidths.gather(1, bin_idx).squeeze(1)
    input_bin_widths = w_in.gather(1, bin_idx).squeeze(1)
    input_cumheights = cumheights.gather(1, bin_idx).squeeze(1)
    input_bin_heights = h_in.gather(1, bin_idx).squeeze(1)
    input_delta = delta.gather(1, bin_idx).squeeze(1)
    input_derivatives = d_in.gather(1, bin_idx).squeeze(1)
    input_derivatives_plus_one = d_in[:, 1:].gather(1, bin_idx).squeeze(1)

    if inverse:
        y = x_in
        a = ((y - input_cumheights)
             * (input_derivatives + input_derivatives_plus_one - 2 * input_delta)
             + input_bin_heights * (input_delta - input_derivatives))
        b = (input_bin_heights * input_derivatives
             - (y - input_cumheights)
             * (input_derivatives + input_derivatives_plus_one - 2 * input_delta))
        c = -input_delta * (y - input_cumheights)
        discriminant = b.pow(2) - 4 * a * c
        discriminant = torch.clamp(discriminant, min=0.0)
        root = (2 * c) / (-b - torch.sqrt(discriminant) + 1e-12)
        theta = torch.clamp(root, 0.0, 1.0)
        x = theta * input_bin_widths + input_cumwidths
        theta_one_minus_theta = theta * (1 - theta)
        denominator = (input_delta
                       + (input_derivatives + input_derivatives_plus_one
                          - 2 * input_delta) * theta_one_minus_theta)
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * theta.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - theta).pow(2)
        )
        lad = torch.log(derivative_numerator + 1e-12) - 2 * torch.log(denominator + 1e-12)
        outputs[inside] = x
        logabsdet[inside] = -lad
        return outputs, logabsdet

    theta = (x_in - input_cumwidths) / input_bin_widths
    theta = torch.clamp(theta, 0.0, 1.0)
    theta_one_minus_theta = theta * (1 - theta)
    numerator = input_bin_heights * (
        input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta
    )
    denominator = (input_delta
                   + (input_derivatives + input_derivatives_plus_one
                      - 2 * input_delta) * theta_one_minus_theta)
    y = input_cumheights + numerator / (denominator + 1e-12)
    derivative_numerator = input_delta.pow(2) * (
        input_derivatives_plus_one * theta.pow(2)
        + 2 * input_delta * theta_one_minus_theta
        + input_derivatives * (1 - theta).pow(2)
    )
    lad = torch.log(derivative_numerator + 1e-12) - 2 * torch.log(denominator + 1e-12)
    outputs[inside] = y
    logabsdet[inside] = lad
    return outputs, logabsdet


class _Conditioner(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_units):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ConditionalSplineFlow(nn.Module):
    """z = L_n(... L_1(u)), u ~ N(0, 1), on the standardised response z; every L_k a spline whose parameters are an MLP of x."""

    def __init__(self, in_dim, tail_bound, n_bins=8, n_layers=2, hidden_units=64):
        super().__init__()
        self.tail_bound = float(tail_bound)
        self.n_bins = int(n_bins)
        self.n_params = 3 * self.n_bins + 1
        self.layers = nn.ModuleList(
            [_Conditioner(in_dim, self.n_params, hidden_units) for _ in range(n_layers)]
        )

    def _split_params(self, raw_params):
        widths = raw_params[:, :self.n_bins]
        heights = raw_params[:, self.n_bins:2 * self.n_bins]
        derivatives = raw_params[:, 2 * self.n_bins:]
        return widths, heights, derivatives

    def spline_params(self, x):
        """The raw spline parameters of every layer (they depend on x only, so one pass serves any number of response values)."""
        return [layer(x) for layer in self.layers]

    def transform(self, params, v, inverse):
        """inverse: response -> base (the direction the likelihood needs); forward: base -> response. Returns the image and log |dv_out/dv_in|."""
        logabsdet = torch.zeros_like(v)
        for raw in (reversed(params) if inverse else params):
            widths, heights, derivatives = self._split_params(raw)
            v, lad = _rational_quadratic_spline(
                v, widths, heights, derivatives,
                tail_bound=self.tail_bound, inverse=inverse,
            )
            logabsdet = logabsdet + lad
        return v, logabsdet

    def log_prob(self, x, z):
        u, logabsdet = self.transform(self.spline_params(x), z, inverse=True)
        base_log_prob = -0.5 * (u.pow(2) + math.log(2 * math.pi))
        return base_log_prob + logabsdet


@dataclass
class FlowSplineFit:
    model: ConditionalSplineFlow       # float32, in eval mode, on `device`
    z_mean: float                      # the response is standardised as (y - z_mean) / z_scale
    z_scale: float
    tail_bound: float
    device: torch.device
    n_fit: int
    n_val: int
    batch_size: int
    max_epochs: int
    epochs_run: int
    best_epoch: int
    best_val: float                    # validation NLL of the restored state, standardised response units


def fit_flow_spline(X_train, z_train, device='auto',
                    n_bins=8, n_layers=2, hidden_units=64,
                    n_epochs=120, batch_size=512, lr=2e-3,
                    weight_decay=1e-5, patience=12,
                    val_fraction=0.1, step_budget=2500, random_state=42, X_val=None, z_val=None):
    """The training half of upstream `normalizing_flow_density`: Adam (L2 weight decay) on the NLL of the standardised response,
    gradient-norm clip 5, early stopping on a `val_fraction` hold-out (best state restored), at most
    min(n_epochs, max(15, ceil(step_budget / steps_per_epoch))) epochs. With X_val / z_val given, every training row is fitted and
    the early stopping uses that external validation set instead of a carved hold-out (the benchmark's frozen val block)."""
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)

    flow_device = flow_torch_device(device)

    z_mean = float(np.mean(z_train))
    z_scale = float(np.std(z_train))
    z_scale = max(z_scale, 1e-6)
    z_train_std = (z_train - z_mean) / z_scale

    tail_bound = max(3.0, float(np.quantile(np.abs(z_train_std), 0.995)) + 0.5)

    n_train = X_train.shape[0]
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(n_train)
    if X_val is not None:                                                               # external validation set: fit every row
        val_size, fit_idx = len(z_val), perm
        X_val_np, z_val_np = np.asarray(X_val), (np.asarray(z_val) - z_mean) / z_scale
    else:
        val_size = max(1, int(round(val_fraction * n_train)))
        val_size = min(val_size, max(1, n_train // 5))
        if n_train - val_size < 1:
            val_size = 0
        val_idx = perm[:val_size]
        fit_idx = perm[val_size:] if val_size > 0 else perm
        X_val_np, z_val_np = X_train[val_idx], z_train_std[val_idx]

    X_fit_t = torch.tensor(X_train[fit_idx], dtype=torch.float32, device=flow_device)
    z_fit_t = torch.tensor(z_train_std[fit_idx], dtype=torch.float32, device=flow_device)
    X_val_t = torch.tensor(X_val_np, dtype=torch.float32, device=flow_device) if val_size > 0 else None
    z_val_t = torch.tensor(z_val_np, dtype=torch.float32, device=flow_device) if val_size > 0 else None

    model = ConditionalSplineFlow(X_train.shape[1], tail_bound=tail_bound, n_bins=n_bins, n_layers=n_layers,
                                  hidden_units=hidden_units).to(flow_device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    batch_size = min(batch_size, len(X_fit_t))
    if len(X_fit_t) >= 20000:
        batch_size = min(1024, len(X_fit_t))
    steps_per_epoch = max(1, int(np.ceil(len(X_fit_t) / batch_size)))
    effective_epochs = min(n_epochs, max(15, int(np.ceil(step_budget / steps_per_epoch))))

    best_state = None
    best_val = float('inf')
    best_epoch = 0
    stale_epochs = 0
    epochs_run = 0

    for epoch in range(effective_epochs):
        model.train()
        epoch_perm = torch.randperm(len(X_fit_t), device=flow_device)
        for start in range(0, len(X_fit_t), batch_size):
            idx = epoch_perm[start:start + batch_size]
            loss = -model.log_prob(X_fit_t[idx], z_fit_t[idx]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        epochs_run = epoch + 1

        model.eval()
        with torch.no_grad():
            if X_val_t is None:
                val_loss = float(-model.log_prob(X_fit_t, z_fit_t).mean().item())
            else:
                val_loss = float(-model.log_prob(X_val_t, z_val_t).mean().item())

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return FlowSplineFit(model=model, z_mean=z_mean, z_scale=z_scale, tail_bound=tail_bound, device=flow_device,
                         n_fit=len(fit_idx), n_val=val_size, batch_size=batch_size, max_epochs=effective_epochs,
                         epochs_run=epochs_run, best_epoch=best_epoch, best_val=best_val)


# ── the benchmark's own scoring protocol: a renormalised density table on a response grid ──────────────────────────────────────────

def _normalize_density_rows(cdes, z_grid):
    """Normalize each row so it integrates to one on z_grid."""
    cdes = np.array(cdes, dtype=float, copy=True)
    integrals = _trapz(cdes, z_grid, axis=1)
    integrals[integrals <= 0] = 1.0
    return cdes / integrals[:, None]


def paper_grid(z_train, n_grid=200, pad=0.05):
    """The benchmark's evaluation grid: the training response range widened by 5% of its width per side, 200 points."""
    return np.linspace(z_train.min() - pad * np.ptp(z_train), z_train.max() + pad * np.ptp(z_train), n_grid)


def grid_density(fit, X_test, z_grid):
    """The prediction half of upstream `normalizing_flow_density`: the density on z_grid (original units), every row renormalised
    to integrate to one ON THE GRID -- a density truncated to the grid range."""
    model, n_grid = fit.model, len(z_grid)
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=fit.device)
    z_grid_t = torch.tensor((z_grid - fit.z_mean) / fit.z_scale, dtype=torch.float32, device=fit.device)

    test_batch = max(16, min(256, 32768 // max(n_grid, 1)))
    grid_pair_batch = 32768
    log_prob_chunks = []
    with torch.no_grad():
        for start in range(0, len(X_test_t), test_batch):
            xb = X_test_t[start:start + test_batch]
            z_block = z_grid_t.unsqueeze(0).expand(len(xb), -1)
            x_block = xb[:, None, :].expand(-1, n_grid, -1).reshape(-1, X_test.shape[1])
            z_flat = z_block.reshape(-1)
            lp_parts = []
            for inner in range(0, len(z_flat), grid_pair_batch):
                lp_parts.append(
                    model.log_prob(
                        x_block[inner:inner + grid_pair_batch],
                        z_flat[inner:inner + grid_pair_batch],
                    ).cpu()
                )
            log_prob_chunks.append(torch.cat(lp_parts).reshape(len(xb), n_grid).numpy())

    log_cdes = np.vstack(log_prob_chunks) - math.log(fit.z_scale)
    log_cdes -= log_cdes.max(axis=1, keepdims=True)
    cdes = np.exp(log_cdes)
    return _normalize_density_rows(cdes, z_grid)


def grid_scores(cdes, z_grid, z_test):
    """CDE loss and log-likelihood as upstream `compute_all_metrics` computes them: the table interpolated linearly at the test
    response, ZERO density outside the grid, the log floored at 1e-10."""
    cdes = _normalize_density_rows(cdes, z_grid)
    f_at_z = np.array([np.interp(z_test[i], z_grid, cdes[i], left=0.0, right=0.0) for i in range(len(z_test))])
    integral_sq = _trapz(cdes ** 2, z_grid, axis=1)
    return {"cde": float(np.mean(integral_sq - 2 * f_at_z)), "log_lik": float(np.mean(np.log(np.maximum(f_at_z, 1e-10)))),
            "n_outside": int(np.sum((z_test < z_grid[0]) | (z_test > z_grid[-1])))}


# ── random-search tuning ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def _sample_configs(space, n_configs, rng):
    """Draw n_configs random configurations from a search space."""
    configs = []
    for _ in range(n_configs):
        cfg = {k: rng.choice(v) for k, v in space.items()}
        # Convert numpy types to Python types for clean kwargs passing
        cfg = {k: v.item() if hasattr(v, 'item') else v for k, v in cfg.items()}
        configs.append(cfg)
    return configs


def _exact_cde(fit, X, z):
    """CDE loss of the flow's own density (exact_scores: int p^2 by quadrature in the base space), no grid truncation."""
    sc = exact_scores(fit, X, z)
    return float(np.mean(sc["int_p2"] - 2.0 * np.exp(sc["logp"])))


def tune_flow_spline(X_train, z_train, n_configs=8, n_folds=3, n_grid=200, search_space=None, random_state=42, verbose=True,
                     X_val=None, z_val=None, exact_cde=False, **fit_kwargs):
    """Upstream random search: n_configs draws from the search space, each scored by the mean over n_folds CV folds of the CDE loss
    of the gridded density (grid on the fold's training range +- 5%); the first configuration with the lowest score wins.
    With X_val / z_val given, each configuration is instead fitted once on all training rows (early stopping on that validation set)
    and scored by the same CDE loss on it -- the benchmark's frozen val block replaces the CV folds.
    fit_kwargs (device, n_epochs, step_budget, patience, ...) go to every fit. exact_cde=True scores each fit by the CDE loss of its exact
    density instead of the benchmark's renormalised 200-point grid (which can miss narrow spikes). Returns (best_params, best_score, trials)."""
    rng = np.random.RandomState(random_state)
    configs = _sample_configs(search_space or FLOW_SPACE, n_configs, rng)

    if X_val is not None:
        best_score, best_params, trials = np.inf, configs[0], []
        z_grid = paper_grid(z_train, n_grid)
        for i, cfg in enumerate(configs):
            try:
                fit = fit_flow_spline(X_train, z_train, random_state=random_state, X_val=X_val, z_val=z_val, **cfg, **fit_kwargs)
                score = _exact_cde(fit, X_val, z_val) if exact_cde else float(grid_scores(grid_density(fit, X_val, z_grid), z_grid, z_val)["cde"])
            except RuntimeError as e:                                                   # CUDA out of memory
                print(f"    [tune] config {i} failed: {e}", flush=True)
                score = np.inf
            trials.append({**cfg, "cde": score})
            if verbose:
                print(f"    [tune] config {i}: {cfg} -> val CDE={score:.4f}", flush=True)
            if score < best_score:
                best_score, best_params = score, cfg
        if not np.isfinite(best_score):
            raise RuntimeError("all Flow-Spline tuning configurations failed")
        if verbose:
            print(f"    [tune] best: {best_params} -> val CDE={best_score:.4f}", flush=True)
        return best_params, best_score, trials

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    best_score = np.inf
    best_params = configs[0]
    trials = []

    for i, cfg in enumerate(configs):
        fold_scores = []
        kwargs = {**cfg, **fit_kwargs}

        for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
            X_tr, X_val = X_train[tr_idx], X_train[val_idx]
            z_tr, z_val = z_train[tr_idx], z_train[val_idx]

            try:
                fit = fit_flow_spline(X_tr, z_tr, random_state=random_state, **kwargs)
                z_grid = paper_grid(z_tr, n_grid)
                fold_scores.append(_exact_cde(fit, X_val, z_val) if exact_cde else grid_scores(grid_density(fit, X_val, z_grid), z_grid, z_val)["cde"])
            except RuntimeError as e:                                               # CUDA out of memory
                print(f"    [tune] config {i} fold {fold_idx} failed: {e}", flush=True)
                fold_scores.append(np.inf)

        mean_score = float(np.mean(fold_scores))
        trials.append({**cfg, "cde": mean_score, "cde_folds": [float(s) for s in fold_scores]})
        if verbose:
            print(f"    [tune] config {i}: {cfg} -> CDE={mean_score:.4f}", flush=True)

        if mean_score < best_score:
            best_score = mean_score
            best_params = cfg

    if not np.isfinite(best_score):
        raise RuntimeError("all Flow-Spline tuning configurations failed")
    if verbose:
        print(f"    [tune] best: {best_params} -> CDE={best_score:.4f}", flush=True)
    return best_params, best_score, trials


# ── exact scoring of the flow's own density ────────────────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def cdf_on_grid(fit, X, y_grid, pair_batch=1 << 21):
    """Exact predictive CDF F(y_g | x) = Phi(T^{-1}((y_g - m) / s; x)) at every grid point, (n, G) float32."""
    model = copy.deepcopy(fit.model).double().eval()
    dev, f64 = fit.device, torch.float64
    Xt = torch.tensor(X, dtype=f64, device=dev)
    zg = torch.tensor((np.asarray(y_grid) - fit.z_mean) / fit.z_scale, dtype=f64, device=dev)
    G = len(zg)
    rows = max(1, pair_batch // G)
    out = []
    for start in range(0, len(Xt), rows):
        params = model.spline_params(Xt[start:start + rows])
        c = params[0].shape[0]
        u, _ = model.transform([raw.repeat_interleave(G, dim=0) for raw in params], zg.repeat(c), inverse=True)
        out.append((0.5 * torch.erfc(-u.reshape(c, G) / math.sqrt(2.0))).to(torch.float32).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def exact_scores(fit, X_test, z_test, n_nodes=2001, u_max=8.5, pair_batch=1 << 18):
    """Per-test-row scores of the flow density itself (no grid truncation, no renormalisation), original response units, float64.

    With u = T^{-1}(z; x) the base image of the response: log p = log phi(u) + log |du/dz|, PIT = Phi(u) and median = T(0) are closed
    form. The remaining three are one-dimensional integrals against the BASE measure, where the mass is resolved uniformly however
    sharp the conditional is in z:
        mean = int T(u) phi(u) du,   CRPS = 2 int rho_{Phi(u)}(z - T(u)) phi(u) du,   int p^2 dz = int phi(u)^2 / T'(u) du
    (rho_tau the pinball loss), by the trapezoid rule on the union of n_nodes uniform base nodes on [-u_max, u_max] and the base
    images of n_nodes uniform response nodes on [-tail_bound, tail_bound], so the node spacing is small in u AND in T(u) (a narrow
    base bin stretched over a wide response gap is a near-jump of T that uniform base nodes alone would step over).
    Returns a dict of arrays: logp, pit, median, mean, crps, int_p2.
    """
    model = copy.deepcopy(fit.model).double().eval()
    dev, f64 = fit.device, torch.float64
    X = torch.tensor(X_test, dtype=f64, device=dev)
    z = torch.tensor((z_test - fit.z_mean) / fit.z_scale, dtype=f64, device=dev)
    u_nodes = torch.linspace(-u_max, u_max, n_nodes, dtype=f64, device=dev)
    z_nodes = torch.linspace(-model.tail_bound, model.tail_bound, n_nodes, dtype=f64, device=dev)
    log_phi = lambda u: -0.5 * (u.pow(2) + math.log(2 * math.pi))                    # noqa: E731
    Phi = lambda u: 0.5 * torch.erfc(-u / math.sqrt(2.0))                            # noqa: E731

    out = {k: [] for k in ("logp", "pit", "median", "mean", "crps", "int_p2")}
    rows = max(1, pair_batch // (2 * n_nodes))
    for start in range(0, len(X), rows):
        xb, zb = X[start:start + rows], z[start:start + rows]
        c = len(xb)
        params = model.spline_params(xb)
        u_z, lad = model.transform(params, zb, inverse=True)
        median, _ = model.transform(params, torch.zeros_like(zb), inverse=False)
        wide = [raw.repeat_interleave(n_nodes, dim=0) for raw in params]
        T_a, lT_a = model.transform(wide, u_nodes.repeat(c), inverse=False)           # base nodes: T(u), log T'(u)
        u_b, lad_b = model.transform(wide, z_nodes.repeat(c), inverse=True)           # response nodes: u = T^{-1}(z), log du/dz
        u = torch.cat([u_nodes.expand(c, -1), u_b.reshape(c, -1)], dim=1)
        u, order = torch.sort(u, dim=1)
        T = torch.cat([T_a.reshape(c, -1), z_nodes.expand(c, -1)], dim=1).gather(1, order)
        log_dT = torch.cat([lT_a.reshape(c, -1), -lad_b.reshape(c, -1)], dim=1).gather(1, order)
        phi = torch.exp(log_phi(u))
        r = zb[:, None] - T
        out["logp"].append(log_phi(u_z) + lad)
        out["pit"].append(Phi(u_z))
        out["median"].append(median)
        out["mean"].append(torch.trapezoid(T * phi, x=u, dim=1))
        out["crps"].append(2.0 * torch.trapezoid(r * (Phi(u) - (r < 0).to(f64)) * phi, x=u, dim=1))
        out["int_p2"].append(torch.trapezoid(torch.exp(2.0 * log_phi(u) - log_dT), x=u, dim=1))
    out = {k: torch.cat(v).cpu().numpy() for k, v in out.items()}
    s, m = fit.z_scale, fit.z_mean
    return {"logp": out["logp"] - math.log(s), "pit": out["pit"], "median": m + s * out["median"], "mean": m + s * out["mean"],
            "crps": s * out["crps"], "int_p2": out["int_p2"] / s}
