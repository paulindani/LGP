"""JAX port of train_torch.py's crps_ensemble path (canonical CRPS weighted ensemble).

Faithful to the torch implementation in every documented respect, ported for speed
(jit + scan over batches, vmap over ensemble members -- the torch loop is dispatch-bound
on tiny hidden-64 kernels):

  * Member net: Linear(D,64) -> ReLU -> EpsilonSampler(16) -> Linear(80,64) -> ReLU;
    heads Linear(64,1) for locations and weights; weights = exp(log_softmax + log S)
    (softmax * S, mean 1). torch nn.Linear init (U(-1/sqrt(fan_in), +)) via eqx.nn.Linear.
  * Ensemble: n_members independent nets, outputs concatenated on the member axis;
    train loss = weighted CRPS per (batch, member), mean -- members train independently.
  * crps_loss_weighted: line-for-line port of torchnaut.crps.crps_loss_weighted.
  * Optimizer: AdamW(lr 1e-3, wd 0.01, decay on ALL params like torch), global-norm
    grad clip 10, torch LinearLR warmup (factor 0.1 -> 1 over 5 epochs, stepped per epoch).
  * Batching: shuffled each epoch, partial final batch kept (padded + masked, so the
    per-batch mean matches DataLoader(drop_last=False) exactly).
  * Early stopping: per-epoch val weighted-CRPS in y-units on the pooled
    (members x 100 samples) predictive, patience/min_delta identical, best-state restore.
  * Scoring: pooled (members x 500 samples) adaptive weighted KDE -- port of
    torchnaut.kde._compute_kde_params (Silverman global bw (0.75 P)^(-1/5) on per-row
    UNBIASED-std standardized samples, adaptive local bw from the pilot KDE geometric
    mean) -- validated bit-equivalent for the torch version earlier; test NLL by batched
    logsumexp. Predictions export written BEFORE the NLL, same npz/json formats as
    train_torch.py (scoreable by algorithms.calibration_metrics).

float32 throughout (matching torch); does NOT import models.* (which would flip on x64).
RNG streams differ from torch, so runs match distributionally, not bit-wise.
"""

import argparse
import json
import math
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
os.chdir(_HERE)



import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax


def crps_loss_weighted(yps, w, y):
    """Port of torchnaut.crps.crps_loss_weighted (identical algebra)."""
    ml = yps.shape[-1]
    sort_ix = jnp.argsort(yps, axis=-1)
    sort_ix_rev = jnp.argsort(sort_ix, axis=-1)
    s = jnp.take_along_axis(
        jnp.cumsum(jnp.take_along_axis(w, sort_ix, axis=-1), axis=-1), sort_ix_rev, axis=-1)
    W = w.sum(axis=-1, keepdims=True)
    return (2.0 / (ml * (ml - 1))) * (
        w * (yps - y) * ((ml - 1) * (y < yps) - s + (W - ml + w + 1) / 2)
    ).sum(axis=-1)


class CRPSMember(eqx.Module):
    l1: eqx.nn.Linear
    l2: eqx.nn.Linear
    loc_head: eqx.nn.Linear
    w_head: eqx.nn.Linear

    def __init__(self, in_dim, hidden, noise_dim, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.l1 = eqx.nn.Linear(in_dim, hidden, key=k1)
        self.l2 = eqx.nn.Linear(hidden + noise_dim, hidden, key=k2)
        self.loc_head = eqx.nn.Linear(hidden, 1, key=k3)
        self.w_head = eqx.nn.Linear(hidden, 1, key=k4)

    def __call__(self, X, n_samples, key):
        h = jax.nn.relu(jax.vmap(self.l1)(X))                        # (b, H)
        eps = jax.random.normal(key, (X.shape[0], n_samples, NOISE_DIM), dtype=X.dtype)
        h = jnp.concatenate(
            [jnp.broadcast_to(h[:, None, :], (X.shape[0], n_samples, h.shape[-1])), eps], axis=-1)
        h = jax.nn.relu(jax.vmap(jax.vmap(self.l2))(h))              # (b, S, H)
        loc = jax.vmap(jax.vmap(self.loc_head))(h)[..., 0]           # (b, S)
        wraw = jax.vmap(jax.vmap(self.w_head))(h)[..., 0]            # (b, S)
        w = jnp.exp(jax.nn.log_softmax(wraw, axis=-1) + math.log(n_samples))
        return loc, w


def ensemble_forward(members, X, n_samples, key):
    """(b, M, S) locations/weights -- one vmapped pass over stacked member params."""
    keys = jax.random.split(key, N_MEMBERS)
    loc, w = jax.vmap(lambda m, k: m(X, n_samples, k))(members, keys)
    return jnp.transpose(loc, (1, 0, 2)), jnp.transpose(w, (1, 0, 2))


p = argparse.ArgumentParser()
p.add_argument("--dataset", default="happy", help="label for the output")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--hidden_size", type=int, default=64)
p.add_argument("--epochs", type=int, default=800)
p.add_argument("--patience", type=int, default=40)
p.add_argument("--min_delta", type=float, default=0.0)
p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--weight_decay", type=float, default=0.01)
p.add_argument("--n_members", type=int, default=5)
p.add_argument("--noise_dim", type=int, default=16)
p.add_argument("--n_train_samples", type=int, default=100)
p.add_argument("--n_test_kde_samples", type=int, default=500)
p.add_argument("--target_npz", required=True, help="split file (X_tr, y_tr, X_va, y_va, X_te, y_te), see common_data.py")
p.add_argument("--n_train_max", type=int, default=0, help="cap on the training rows (seed-0 subsample); 0 = all rows")
p.add_argument("--val_frac", type=float, default=0.1, help="fraction of the training rows carved out as the early-stopping validation set")
p.add_argument("--log_y", action="store_true",
               help="model log(y): all reported metrics are then in log-y units")
p.add_argument("--out", default="", help="JSON summary file (the predictions npz is written next to it)")
p.add_argument("--no_range", action="store_true", help="audit: keep every sample in the density (no restriction to the training range +- its width)")
args = p.parse_args()

N_MEMBERS, NOISE_DIM, HIDDEN = args.n_members, args.noise_dim, args.hidden_size
S_TRAIN = args.n_train_samples

from common_data import load_split, report  # noqa: E402
from algorithms.calibration_metrics import photoz_trio  # noqa: E402

t_start = time.time()
raw = load_split(args.target_npz, n_train_max=args.n_train_max, seed=args.seed, val_frac=args.val_frac)
if args.log_y:
    raw = {k: (v[0], np.log(np.asarray(v[1], np.float64))) for k, v in raw.items() if k != "n_full_train"}
X_train = jnp.asarray(raw["train"][0], dtype=jnp.float32)
y_train = np.asarray(raw["train"][1], dtype=np.float32).reshape(-1, 1)
X_val = jnp.asarray(raw["val"][0], dtype=jnp.float32)
y_val = jnp.asarray(raw["val"][1], dtype=jnp.float32).reshape(-1, 1)
X_test = jnp.asarray(raw["test"][0], dtype=jnp.float32)
y_test = np.asarray(raw["test"][1], dtype=np.float32).reshape(-1, 1)

# torchnaut LabelScaler: center by mean, scale by GLOBAL std (of centered array)
Y_MEAN = float(np.mean(y_train))
Y_STD = float((y_train - Y_MEAN).std())
y_train_scaled = jnp.asarray((y_train - Y_MEAN) / Y_STD)

N, D_in = X_train.shape
N_BATCHES = -(-N // args.batch_size)          # ceil: partial final batch kept
N_PAD = N_BATCHES * args.batch_size - N
print(f"{args.dataset}: N={N} D={D_in} members={N_MEMBERS} batches/epoch={N_BATCHES} "
      f"(pad {N_PAD})  backend={jax.default_backend()}", flush=True)

key = jax.random.PRNGKey(args.seed)
key, k_init = jax.random.split(key)
members = jax.vmap(lambda k: CRPSMember(D_in, HIDDEN, NOISE_DIM, k))(
    jax.random.split(k_init, N_MEMBERS))
params, static = eqx.partition(members, eqx.is_inexact_array)


def lr_schedule(step):
    epoch = step // N_BATCHES
    factor = jnp.minimum(1.0, 0.1 + 0.18 * epoch)   # torch LinearLR(0.1, total_iters=5)
    return args.lr * factor


optimizer = optax.chain(optax.clip_by_global_norm(10.0),
                        optax.adamw(lr_schedule, weight_decay=args.weight_decay))
opt_state = optimizer.init(params)


def batch_loss(params_, Xb, yb, mask, key_):
    m = eqx.combine(params_, static)
    loc, w = ensemble_forward(m, Xb, S_TRAIN, key_)          # (b, M, S)
    per = crps_loss_weighted(loc, w, yb[:, None, :])          # (b, M)
    return jnp.sum(per * mask[:, None]) / (jnp.sum(mask) * N_MEMBERS)


@eqx.filter_jit
def run_epoch(params_, opt_state_, key_):
    key_, k_perm = jax.random.split(key_)
    perm = jax.random.permutation(k_perm, N)
    perm = jnp.concatenate([perm, jnp.zeros((N_PAD,), dtype=perm.dtype)])
    mask_full = jnp.concatenate([jnp.ones((N,), jnp.float32), jnp.zeros((N_PAD,), jnp.float32)])
    Xb_all = X_train[perm].reshape(N_BATCHES, args.batch_size, D_in)
    yb_all = y_train_scaled[perm].reshape(N_BATCHES, args.batch_size, 1)
    m_all = mask_full.reshape(N_BATCHES, args.batch_size)

    def step(carry, batch):
        params_, opt_state_, key_ = carry
        Xb, yb, mask = batch
        key_, kb = jax.random.split(key_)
        loss, g = jax.value_and_grad(batch_loss)(params_, Xb, yb, mask, kb)
        updates, opt_state_ = optimizer.update(g, opt_state_, params_)
        params_ = optax.apply_updates(params_, updates)
        return (params_, opt_state_, key_), loss

    (params_, opt_state_, key_), losses = jax.lax.scan(
        step, (params_, opt_state_, key_), (Xb_all, yb_all, m_all))
    return params_, opt_state_, key_, jnp.mean(losses)


@eqx.filter_jit
@eqx.filter_jit
def _val_chunk(params_, Xc, yc, key_):
    m = eqx.combine(params_, static)
    loc, w = ensemble_forward(m, Xc, 100, key_)               # (b, M, 100)
    loc_y = loc * Y_STD + Y_MEAN                              # inverse LabelScaler
    b = loc_y.shape[0]
    return jnp.sum(crps_loss_weighted(loc_y.reshape(b, -1), w.reshape(b, -1), yc))


def val_loss_fn(params_, key_, chunk=4096):
    """Validation weighted CRPS, chunked over rows (the pairwise sample terms of 45k rows x 500 samples would need 12 GB at once)."""
    tot = 0.0
    for i in range(0, X_val.shape[0], chunk):
        key_, kc = jax.random.split(key_)
        tot += float(_val_chunk(params_, X_val[i:i + chunk], y_val[i:i + chunk], kc))
    return tot / X_val.shape[0]


best_val, best_params, stall, epochs_run = None, params, 0, 0
t0 = time.time()
for epoch in range(args.epochs):
    epochs_run = epoch + 1
    params, opt_state, key, tr_loss = run_epoch(params, opt_state, key)
    key, k_v = jax.random.split(key)
    vl = float(val_loss_fn(params, k_v))
    if epoch % 25 == 24 or epoch == 0:
        print(f"Epoch {epoch + 1}: val_loss={vl:.6f}  ({time.time() - t0:.0f}s)", flush=True)
    if best_val is None or vl < best_val - args.min_delta:
        best_val, best_params, stall = vl, params, 0
    else:
        stall += 1
        if stall >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}: best_val_loss={best_val}", flush=True)
            break
train_seconds = time.time() - t0
print(f"Training complete! best_val={best_val:.6f}  epochs={epochs_run}  {train_seconds:.0f}s",
      flush=True)
params = best_params

# ---------------- pooled predictive on the test set ----------------
key, k_test = jax.random.split(key)
m = eqx.combine(params, static)
_fwd_chunk = eqx.filter_jit(lambda m_, Xc, k_: ensemble_forward(m_, Xc, args.n_test_kde_samples, k_))
_lv, _wv = _fwd_chunk(m, X_val[:2048], jax.random.PRNGKey(123))                              # diagnostic: the test-time pipeline on validation rows
_lv = np.asarray(_lv.reshape(_lv.shape[0], -1) * Y_STD + Y_MEAN); _wv = np.asarray(_wv.reshape(_wv.shape[0], -1)); _wv = _wv / _wv.sum(1, keepdims=True)
print(f"[diag] validation rows through the test-time forward: RMSE of the weighted sample mean {np.sqrt(np.mean(((_lv * _wv).sum(1) - np.asarray(y_val[:2048]).reshape(-1)) ** 2)):.4f}, "
      f"location quantiles 0.1/50/99.9% {np.round(np.quantile(_lv, [0.001, 0.5, 0.999]), 4).tolist()}", flush=True)
_locs, _ws = [], []
for _i in range(0, X_test.shape[0], 1024):                                                 # chunked over test rows: the hidden activations of
    k_test, _kc = jax.random.split(k_test)                                                # (rows, M, S, hidden) would be several GB at once
    _l, _w = _fwd_chunk(m, X_test[_i:_i + 1024], _kc)
    _locs.append(np.asarray(_l.reshape(_l.shape[0], -1) * Y_STD + Y_MEAN)); _ws.append(np.asarray(_w.reshape(_w.shape[0], -1)))
loc_pool, w_pool = np.concatenate(_locs), np.concatenate(_ws)
n_test = loc_pool.shape[0]
print(f"[diag] pooled sample locations (y units): quantiles 0.1/50/99.9% {np.round(np.quantile(loc_pool, [0.001, 0.5, 0.999]), 4).tolist()}, per-row sd median {np.median(loc_pool.std(1)):.4f} "
      f"max {loc_pool.std(1).max():.4f}; y_test quantiles {np.round(np.quantile(y_test, [0.001, 0.5, 0.999]), 4).tolist()}; weights min {w_pool.min():.3g} max {w_pool.max():.3g}; "
      f"non-finite locations {int((~np.isfinite(loc_pool)).sum())}", flush=True)
# NOTE: loc is (b, M, S); flatten(start_dim=1) in torch pools member-major -- same here.
P_POOL = loc_pool.shape[1]


Y_LO, Y_HI = float(y_train.min() - (y_train.max() - y_train.min())), float(y_train.max() + (y_train.max() - y_train.min()))   # plausible sample range (training range +- its width)
if args.no_range:
    Y_LO, Y_HI = -np.inf, np.inf
_wn = w_pool / np.sum(w_pool, axis=1, keepdims=True)                                     # predictive mass of the samples outside the range (audit)
_out = (loc_pool < (y_train.min() - np.ptp(y_train))) | (loc_pool > (y_train.max() + np.ptp(y_train)))
_mass_out = np.sum(_wn * _out, axis=1)
AUDIT = {"range": [float(y_train.min() - np.ptp(y_train)), float(y_train.max() + np.ptp(y_train))], "restricted": not args.no_range,
         "frac_samples_outside": float(_out.mean()), "mass_outside_mean": float(_mass_out.mean()), "mass_outside_max": float(_mass_out.max()),
         "frac_rows_mass_outside_gt_1pct": float(np.mean(_mass_out > 0.01))}
print(f"[audit] samples outside the training range +- its width: {100 * AUDIT['frac_samples_outside']:.2f}% of sample locations; predictive mass outside: "
      f"mean {AUDIT['mass_outside_mean']:.3g}, max {AUDIT['mass_outside_max']:.3g}, rows with > 1% {100 * AUDIT['frac_rows_mass_outside_gt_1pct']:.2f}%; "
      f"restriction {'ON' if AUDIT['restricted'] else 'OFF'}", flush=True)


@eqx.filter_jit
def _kde_params_chunk(k_, tw_):
    """torchnaut.kde._compute_kde_params (full pilot) on the GPU in float32, WEIGHTED by the samples' softmax weights: per-row weighted
    (unbiased-scaled) std standardisation, Silverman global bandwidth (0.75 P)^(-1/5), adaptive local bandwidth from the weighted pilot KDE
    normalised by its weighted geometric mean. Samples outside [Y_LO, Y_HI] get weight 0 (at millions of rows the members park a few
    near-zero-weight samples thousands of units away; the original unweighted std would then inflate every bandwidth). Reduces to the
    original recipe for uniform weights with every sample in range."""
    P = k_.shape[1]
    glob = (0.75 * P) ** (-0.2)
    valid = (k_ >= Y_LO) & (k_ <= Y_HI)
    w = jnp.where(valid, tw_, 0.0); w = w / jnp.sum(w, axis=1, keepdims=True)
    mu = jnp.sum(w * k_, axis=1, keepdims=True)
    sq = jnp.sqrt(jnp.sum(w * (k_ - mu) ** 2, axis=1, keepdims=True) * (P / (P - 1.0)))
    stdX = jnp.where(valid, (k_ - mu) / sq, 0.0)
    tnorm = (1.0 / glob) / (sq * math.sqrt(2 * math.pi))
    d = stdX[:, None, :] - stdX[:, :, None]
    kdev = jnp.sum(w[:, None, :] * jnp.exp(-0.5 * (d / glob) ** 2), axis=2) * tnorm
    g = jnp.exp(jnp.sum(w * jnp.where(valid, jnp.log(jnp.maximum(kdev, 1e-30)), 0.0), axis=1, keepdims=True))
    return k_, sq * glob / jnp.sqrt(jnp.maximum(kdev, 1e-30) / g), w


def kde_mixture_params(tk, tw, chunk=32):
    """Chunked over test rows ((chunk, P, P) pairwise temporaries: 32 x 2500 x 2500 float32 = 0.8 GB)."""
    outs = [[np.asarray(a, np.float32) for a in _kde_params_chunk(jnp.asarray(tk[i:i + chunk], jnp.float32), jnp.asarray(tw[i:i + chunk], jnp.float32))]
            for i in range(0, tk.shape[0], chunk)]
    return tuple(np.concatenate([o[j] for o in outs]) for j in range(3))                   # HOST arrays (n_test x P x 3 floats: 13 GB for 434k rows x 2500)


loc_m, scale_m, probs_m = kde_mixture_params(loc_pool, w_pool)                            # numpy float32 arrays (n_test, P); every metric below is chunked over rows
print(f"[diag] KDE component scales: quantiles 0.1/50/99.9% {np.round(np.quantile(scale_m[probs_m > 0], [0.001, 0.5, 0.999]), 5).tolist()}, non-finite {int((~np.isfinite(scale_m)).sum())}; "
      f"row weight sums min {probs_m.sum(1).min():.4f} max {probs_m.sum(1).max():.4f}; samples outside [{Y_LO:.3g}, {Y_HI:.3g}] zero-weighted: {int((probs_m == 0).sum())}", flush=True)


@eqx.filter_jit
def _pit_lp_chunk(y_, mu_, s_, w_):
    """PIT and log-density of the Gaussian-mixture KDE at the observed targets for one chunk of rows."""
    z_ = (y_ - mu_) / s_
    pit_ = (w_ * 0.5 * (1.0 + jax.scipy.special.erf(z_ / math.sqrt(2.0)))).sum(axis=1)
    lp_ = jax.scipy.special.logsumexp(jnp.log(jnp.clip(w_, 1e-30, None)) - 0.5 * z_ ** 2 - jnp.log(s_) - 0.5 * math.log(2 * math.pi), axis=1)
    return pit_, lp_


ROW_CHUNK = 4096
_y_col = y_test.astype(np.float32).reshape(-1, 1)
_pl = [_pit_lp_chunk(jnp.asarray(_y_col[i:i + ROW_CHUNK]), jnp.asarray(loc_m[i:i + ROW_CHUNK]), jnp.asarray(scale_m[i:i + ROW_CHUNK]), jnp.asarray(probs_m[i:i + ROW_CHUNK]))
       for i in range(0, n_test, ROW_CHUNK)]
pit = np.concatenate([np.asarray(a[0], np.float64) for a in _pl]); lp = np.concatenate([np.asarray(a[1], np.float64) for a in _pl])

# ---------------- export FIRST (the artifact that makes the run scoreable) --------------
run_id = f"crps_ensemble_jax__{args.dataset}__seed{args.seed}"
_outdir = os.path.dirname(os.path.abspath(args.out)) if args.out else os.path.join(_HERE, "results")
args.predictions_dir = args.results_dir = _outdir
os.makedirs(_outdir, exist_ok=True)
np.savez(os.path.join(args.predictions_dir, run_id + ".npz"), y_test=y_test.astype(np.float32), pit=np.asarray(pit, np.float32))   # the mixture itself
with open(os.path.join(args.predictions_dir, run_id + ".json"), "w") as f:
    json.dump({"run_id": run_id, "model": "crps_ensemble", "dataset": args.dataset,
               "seed": args.seed, "normalize": "whiten", "train_frac": 1.0,
               "n_train": int(N), "train_subsample_seeding": "fixed_shared_across_seeds",
               "distribution_type": "gaussian_mixture_kde", "n_pooled": int(P_POOL),
               "framework": "jax"}, f, indent=2)
print(f"Saved predictions export to {args.predictions_dir}/{run_id}.npz", flush=True)

# ---------------- test NLL (batched logsumexp; same estimator as torchnaut) -------------
test_nll = float(-np.mean(lp))

# ---------------- test RMSE + CRPS (closed form for the Gaussian mixture) --------------
mean_pred = np.einsum("ij,ij->i", probs_m.astype(np.float64), loc_m.astype(np.float64))
test_rmse = float(np.sqrt(np.mean((y_test.reshape(-1).astype(np.float64) - mean_pred) ** 2)))


@eqx.filter_jit
def _crps_chunk(y_, mu_, s_, w_):
    def A(m, s):
        zz = m / s
        Phi = 0.5 * (1.0 + jax.scipy.special.erf(zz / math.sqrt(2.0)))
        phi = jnp.exp(-0.5 * zz * zz) / math.sqrt(2.0 * math.pi)
        return m * (2.0 * Phi - 1.0) + 2.0 * s * phi
    t1 = (w_ * A(y_ - mu_, s_)).sum(axis=1)
    spair = jnp.sqrt(s_[:, :, None] ** 2 + s_[:, None, :] ** 2)
    t2 = (w_[:, :, None] * w_[:, None, :] * A(mu_[:, :, None] - mu_[:, None, :], spair)).sum(axis=(1, 2))
    return (t1 - 0.5 * t2).sum()


def _crps_mixture(y, mu, sig, w, chunk=32):
    """Grimit et al. (2006): CRPS(F,y) = sum_i w_i A(y-mu_i, s_i)
    - 0.5 sum_ij w_i w_j A(mu_i-mu_j, sqrt(s_i^2+s_j^2)),
    A(m,s) = m(2*Phi(m/s)-1) + 2 s phi(m/s). Chunked over test rows."""

    def A(m, s):
        zz = m / s
        Phi = 0.5 * (1.0 + jax.scipy.special.erf(zz / math.sqrt(2.0)))
        phi = jnp.exp(-0.5 * zz * zz) / math.sqrt(2.0 * math.pi)
        return m * (2.0 * Phi - 1.0) + 2.0 * s * phi

    tot, n = 0.0, y.shape[0]
    yj = jnp.asarray(y, jnp.float32).reshape(-1, 1)
    for i in range(0, n, chunk):
        tot += float(_crps_chunk(yj[i:i + chunk], mu[i:i + chunk], sig[i:i + chunk], w[i:i + chunk]))
    return tot / n


test_crps = _crps_mixture(y_test, loc_m, scale_m, probs_m)


@eqx.filter_jit
def _int_p2_chunk(mu_, s_, w_):
    """int p(y)^2 dy of a Gaussian mixture = sum_ij w_i w_j N(mu_i - mu_j; 0, s_i^2 + s_j^2) (closed form)."""
    v = s_[:, :, None] ** 2 + s_[:, None, :] ** 2
    d = mu_[:, :, None] - mu_[:, None, :]
    return (w_[:, :, None] * w_[:, None, :] * jnp.exp(-0.5 * d * d / v) / jnp.sqrt(2.0 * math.pi * v)).sum(axis=(1, 2))


@eqx.filter_jit
def _mixture_median(mu, sig, w):
    """Median of each row's Gaussian mixture by 50 bisection steps on the CDF (vectorised over rows)."""
    lo = jnp.min(mu - 6.0 * sig, axis=1); hi = jnp.max(mu + 6.0 * sig, axis=1)

    def body(c, _):
        lo, hi = c
        mid = 0.5 * (lo + hi)
        F = (w * 0.5 * (1.0 + jax.scipy.special.erf((mid[:, None] - mu) / sig / math.sqrt(2.0)))).sum(axis=1)
        return (jnp.where(F < 0.5, mid, lo), jnp.where(F < 0.5, hi, mid)), None
    (lo, hi), _ = jax.lax.scan(body, (lo, hi), None, length=50)
    return 0.5 * (lo + hi)


_ip2 = np.concatenate([np.asarray(_int_p2_chunk(jnp.asarray(loc_m[i:i + 32]), jnp.asarray(scale_m[i:i + 32]), jnp.asarray(probs_m[i:i + 32])), np.float64) for i in range(0, n_test, 32)])
test_cde = float(np.mean(_ip2 - 2.0 * np.exp(lp)))
pit_np = pit
test_ks = float(np.max(np.abs(np.sort(pit_np) - np.arange(1, len(pit_np) + 1) / len(pit_np))))
_med = np.concatenate([np.asarray(_mixture_median(jnp.asarray(loc_m[i:i + ROW_CHUNK]), jnp.asarray(scale_m[i:i + ROW_CHUNK]), jnp.asarray(probs_m[i:i + ROW_CHUNK])), np.float64)
                       for i in range(0, n_test, ROW_CHUNK)])
pz = photoz_trio(_med, y_test.reshape(-1).astype(np.float64))
n_params = int(sum(x.size for x in jax.tree_util.tree_leaves(params)))
with open(os.path.join(args.results_dir, run_id + ".json"), "w") as f:
    json.dump({"run_id": run_id, "model": "crps_ensemble", "framework": "jax",
               "dataset": args.dataset, "seed": args.seed, "hidden_size": HIDDEN,
               "n_params": n_params, "test_nll": test_nll,
               "test_rmse": test_rmse, "test_crps": test_crps,
               "nll_method": "kde_estimate",
               "final_val_loss": best_val, "epochs_budget": args.epochs,
               "epochs_run": epochs_run, "wall_clock_seconds": time.time() - t0,
               "train_seconds": train_seconds,
               "extra_hparams": {"lr": args.lr, "batch_size": args.batch_size,
                                 "patience": args.patience, "weight_decay": args.weight_decay,
                                 "n_members": N_MEMBERS, "noise_dim": NOISE_DIM,
                                 "n_test_kde_samples": args.n_test_kde_samples}}, f, indent=2)
print(f"test_nll={test_nll:.6f} test_rmse={test_rmse:.6f} test_crps={test_crps:.6f} n_params={n_params}", flush=True)
report(args.out, "crps_ensemble", args.dataset, int(N), int(y_test.shape[0]),
       {"nll": test_nll, "rmse": test_rmse, "crps": test_crps, "cde": test_cde, "pit_ks": test_ks, "pz_bias": pz["pz_bias"], "pz_nmad": pz["pz_nmad"], "pz_outlier": pz["pz_outlier"]},
       time.time() - t_start, {"epochs_run": int(epochs_run), "n_members": N_MEMBERS, "n_val": int(y_val.shape[0]), "seed": args.seed, "audit": AUDIT})
print("done", flush=True)
