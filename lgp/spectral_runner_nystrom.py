"""Lean NYSTROM spectral conditional-density GP: the DESI / SDSS recipe of October 2026 without the experimental branches of spectral_runner_full.py.

The model:
  * inputs x (D columns) -> pre-LayerNorm residual MLP encoder D x widths x (D + heads): the warp e(x) = x + 0.01 MLP(x), a log-amplitude a(x),
    and optionally a log ell_y multiplier c(x) (--elly_head), D local log length-scale multipliers g(x) (--gibbs) and u-warp coefficients (--u_warp);
    --bw_full puts a learned full-matrix bandwidth z = exp(s) (I + B) e(x) behind the warp;
  * ANCHOR-POINT NYSTROM features phi(x) = sqrt(var) exp(a(x)) L^-1 k(Z_a, z(x)), L L^T = K_aa + jitter, J anchors = k-means centres of the
    training inputs (Lloyd iterations on the GPU), k = Matern-nu_x on z / ell_x (ell_x FROZEN at sqrt(sum_d var(x_d))), or the non-stationary
    GIBBS-PACIOREK Matern kernel with per-coordinate local length scales exp(g(x)) (--gibbs; row-chunked with rematerialisation, --gibbs_dchunk);
  * the target y is mapped to u = F(y) by a LEARNABLE transform (piecewise-linear density on --tr_knots knots, KDE initialisation on the GPU,
    second-difference smoothness prior); --u_warp J adds a per-x monotone warp v = w_x(u) of the target axis;
  * log p(u | x) = P(x) . E(v) - log Z(x) (+ log w_x'(u)): a K-mode trigonometric field on the period-2 circle with coefficient rows
    P(x) = phi(x)^T xi diag(S), xi ~ N(0, I), S = the EXACT Matern-nu_m spectrum at ell_m (per-object mode damping S(ell_m e^c(x)) / S(ell_m)
    under --elly_head); composite Gauss-Legendre normaliser, Q = 4K nodes;
  * xi is sampled by antithetic SMS-UBU chains in Kronecker-whitened coordinates (preconditioner rebuilt every --refresh_every steps, every
    --refresh_early_every step during the first --refresh_early_until steps); all chains share the row partition of every sweep (one feature
    build per kick); the hyperparameters follow the chain-rule Fisher-identity gradient (per-chain gradient batch of --grad_batch_rows rows,
    VJP in row chunks) with MUON (encoder matrices) + Adam (everything else) on a cosine schedule;
  * EARLY STOPPING on --val_frac held-out rows (running mean over --es_smooth logged blocks, patience, divergence restore with fresh sampler keys);
  * scoring: --eval_sweeps sweeps continued from the training chains; the predictive is averaged over the stored states in row chunks
    (--pred_chunk_rows) and scored on the GPU (exact NLL / PIT; RMSE, quantile-form CRPS on 2001 levels, CDE, photo-z median).
Memory: the (N x W) feature rows are cached once per sweep block when they fit (--feat_cache_max_gb), else rebuilt per kick; every full-data
operation is row-chunked.
The VANILLA model (--no_enc --learn_ell_x): no encoder, a plain ARD Matern kernel on x with unit amplitude, only (ell_x, var, ell_m) learned
(the bimodal sinusoid of the paper, scripts/run_sinusoid.sh).

Example (DESI soft5, the October 2026 record run):
  python spectral_runner_nystrom.py --dataset desi --target_npz datasets/desi_bgs_test0.1_noval_raw10_mg_logerrcols_soft5.npz --y_lower_bound 0 \
      --val_frac 0.005 --width 128 --depth 10 --elly_head --bw_full --gibbs --u_warp 10 --j_feat 1000 --m_modes 100 --n_batches 40 \
      --refresh_early_every 1 --refresh_early_until 10 --refresh_velocity resample --b_steps 1000 --save_pred --out results/desi_nystrom.json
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

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--dataset", default="happy", help="label for the log / JSON")
p.add_argument("--target_npz", required=True, help="split file with X_tr, y_tr, X_va, y_va, X_te, y_te; train and val rows are pooled")
p.add_argument("--out", default="", help="output JSON (default results/<dataset>_nystrom.json)")
# target transform
p.add_argument("--kde_factor", type=float, default=1.0, help="bandwidth of the KDE (init of the learnable transform) = this x Silverman's robust rule")
p.add_argument("--y_lower_bound", type=float, default=None, help="hard lower bound of the target (e.g. 0 for a redshift): the KDE is reflected about it")
p.add_argument("--fixed_transform", action="store_true", help="keep the KDE-CDF transform fixed instead of learning it")
p.add_argument("--tr_knots", type=int, default=400, help="learnable transform: grid knots of log F'(y)")
p.add_argument("--tr_smooth_scale", type=float, default=1.0, help="smoothness prior sd on the 2nd differences of log F' as a multiple of the KDE init's rms 2nd difference")
# target axis
p.add_argument("--m_modes", type=int, default=100, help="K retained Fourier modes of the target axis")
p.add_argument("--spec_cells", type=int, default=0, help="Gauss-Legendre cells of the normaliser (default K, i.e. Q = 4K nodes)")
p.add_argument("--spec_gauss", type=int, default=4, help="Gauss-Legendre nodes per cell")
p.add_argument("--nu_m", type=float, default=1.5, help="Matern smoothness of the target-axis prior (half-integer or inf)")
p.add_argument("--ell_m0", type=float, default=0.3, help="initial target-axis length scale (period-2 units)")
p.add_argument("--var0", type=float, default=1.0, help="initial kernel variance")
p.add_argument("--nugget", type=float, default=1e-6, help="absolute white-noise floor of the target-axis prior spectrum")
p.add_argument("--u_warp", type=int, default=0, help="> 0: per-x monotone warp v = w_x(u) of the target axis, w_x' = exp(sum_{j<=THIS} c_j(x) cos(pi j u)) "
               "normalised, the c_j extra encoder outputs (identity at c = 0)")
p.add_argument("--uw_bound", type=float, default=2.0, help="--u_warp: c_j = (THIS / j) tanh(raw_j j / THIS)")
p.add_argument("--elly_head", action="store_true", help="extra encoder output c(x): ell_y(x) = ell_m exp(c(x)) (per-object mode damping on the exact spectrum, |c| <= 3)")
# x kernel and encoder
p.add_argument("--nu_x", type=float, default=1.5, help="Matern smoothness of the x kernel (half-integer or inf)")
p.add_argument("--j_feat", type=int, default=1000, help="Nystrom anchors J")
p.add_argument("--ell_x0", type=float, default=0.0, help="x length scale (frozen unless --learn_ell_x, then the initial value); 0 = sqrt(sum_d var(x_d)) of the training rows")
p.add_argument("--learn_ell_x", action="store_true", help="learn the ARD x length scales (default: frozen at --ell_x0, the encoder warp absorbs the metric)")
p.add_argument("--no_enc", action="store_true", help="no encoder: a plain ARD Matern kernel on x with unit amplitude (the vanilla model; combine with --learn_ell_x)")
p.add_argument("--nys_jitter", type=float, default=1e-3, help="jitter on the (unit-variance) anchor kernel matrix")
p.add_argument("--nys_seed", type=int, default=0, help="seed of the k-means initialisation (random training rows)")
p.add_argument("--kmeans_iters", type=int, default=20)
p.add_argument("--gibbs", action="store_true", help="non-stationary GIBBS-PACIOREK kernel: D extra encoder outputs g(x) are local log length-scale multipliers "
               "(|g| <= --gibbs_bound), k(x, x') = prod_d [2 l_d l'_d / (l_d^2 + l'_d^2)]^(1/2) Matern(sqrt(sum_d (z_d - z'_d)^2 / ((l_d^2 + l'_d^2) / 2)))")
p.add_argument("--gibbs_bound", type=float, default=3.0)
p.add_argument("--gibbs_dchunk", type=int, default=8192, help="--gibbs: the (rows x anchors x D) kernel in row chunks of this size with rematerialisation; 0 = whole")
p.add_argument("--bw_full", action="store_true", help="full-matrix bandwidth behind the warp: the kernel sees z = exp(s) (I + B) e(x) (s, B free, Adam)")
p.add_argument("--width", type=int, default=64, help="encoder hidden width")
p.add_argument("--depth", type=int, default=6, help="encoder hidden layers")
p.add_argument("--widths", default="", help="comma-separated hidden widths (overrides --width / --depth)")
p.add_argument("--enc_act", default="softplus", choices=["softplus", "sigmoid", "relu", "gelu"])
p.add_argument("--enc_seed", type=int, default=1101)
p.add_argument("--prior_var_w", type=float, default=100.0, help="N(0, var) prior on the encoder weight matrices (0 = flat)")
p.add_argument("--init_seed", type=int, default=101, help="seed of the N(0, init_sigma^2) jitter of the initial log (var, ell_m) and of the chains")
p.add_argument("--init_sigma", type=float, default=1.0)
# inner chains
p.add_argument("--chains", type=int, default=4, help="antithetic SMS-UBU chains (even)")
p.add_argument("--n_batches", type=int, default=0, help="row batches per sweep (0 = 10 up to 200k rows, 20 above)")
p.add_argument("--align", type=int, default=8, help="round the row batch size down to a multiple of this")
p.add_argument("--burn", type=int, default=1, help="burn-in sweeps per outer step")
p.add_argument("--collect", type=int, default=2, help="collection sweeps per outer step")
p.add_argument("--collect_every", type=int, default=5, help="every k-th kick state of a collection sweep contributes")
p.add_argument("--gamma_xi", type=float, default=2.0, help="friction of the inner chains")
p.add_argument("--h_xi_factor", type=float, default=0.5, help="inner step h = min(cap, THIS / sqrt(lambda_max)), cap = --h_xi_max or 1 / (2 gamma)")
p.add_argument("--h_xi_max", type=float, default=0.0)
p.add_argument("--init_sweeps", type=int, default=100, help="chain burn-in sweeps at initialisation")
p.add_argument("--refresh_every", type=int, default=10, help="rebuild the preconditioner (and re-probe h) every k outer steps")
p.add_argument("--refresh_early_every", type=int, default=0, help="> 0: every THIS many steps during the first --refresh_early_until steps")
p.add_argument("--refresh_early_until", type=int, default=100)
p.add_argument("--refresh_velocity", default="rotate", choices=["rotate", "resample"], help="velocities at a refresh: rotated into the new eigenbasis or resampled")
p.add_argument("--probe_iters", type=int, default=30, help="power iterations for lambda_max of the whitened Hessian")
p.add_argument("--shared_batches", action=argparse.BooleanOptionalAction, default=True, help="all chains share the row partition of every sweep (one feature build per kick)")
p.add_argument("--feat_cache", action=argparse.BooleanOptionalAction, default=True, help="build all training feature rows once per sweep block when they fit")
p.add_argument("--feat_cache_max_gb", type=float, default=8.0, help="--feat_cache: automatic switch-off above this cache size (GB)")
p.add_argument("--grad_batch_rows", type=int, default=24000, help="rows of the per-chain GRADIENT batch (scaled by N / rows), capped at the sweep batch; 0 = the sweep batch")
p.add_argument("--vjp_chunk_rows", type=int, default=8192, help="the VJP through the gradient batch's feature rows in row chunks of this size (exact); 0 = one VJP")
p.add_argument("--pred_chunk_rows", type=int, default=16384, help="validation / test predictive from the stored states in row chunks of this size; 0 = per-chain accumulator")
# outer optimisation
p.add_argument("--lr", type=float, default=0.02, help="base Muon rate on the encoder weight matrices; cosine decay")
p.add_argument("--muon_adam_lr", type=float, default=0.01, help="base Adam rate on everything else (biases, gains, bandwidth, kernel hypers, transform)")
p.add_argument("--muon_wd", type=float, default=0.0)
p.add_argument("--cosine_alpha", type=float, default=0.0, help="final / base rate of the cosine schedule")
p.add_argument("--b_steps", type=int, default=1000, help="outer steps of the cosine schedule (the maximum under early stopping)")
p.add_argument("--log_every", type=int, default=10, help="outer steps per jitted block; the validation / test NLL is streamed at the end of every block")
p.add_argument("--print_every", type=int, default=0, help="print the log line only every this many steps (0 = every block)")
p.add_argument("--val_frac", type=float, default=0.02, help="> 0: early stopping on this fraction of the pooled training rows; 0 = run --b_steps, score the final point")
p.add_argument("--patience", type=int, default=500)
p.add_argument("--es_seed", type=int, default=0)
p.add_argument("--es_smooth", type=int, default=5, help="running mean of the streamed validation NLL over this many logged blocks")
p.add_argument("--div_tol", type=float, default=1.0, help="a block worse than the best smoothed validation / training NLL by more than this is a DIVERGENCE")
# scoring / output
p.add_argument("--eval_sweeps", type=int, default=20, help="final scoring: sweeps continued from the training chains (first quarter = burn-in)")
p.add_argument("--save_pred", action="store_true", help="save the test predictive as <out>_pred.npz")
p.add_argument("--eval_budgets", default="", help="after scoring, re-score the test predictive at these sweep budgets (e.g. 20,100,200), each twice with independent continuations of the trained chains: NLL, PIT-KS, per-row log-density and node-density differences to the largest budget, replicate spread")
p.add_argument("--quad_prod", action="store_true", help="after scoring, the production test predictive (the same states as the scored one) with the normaliser of the production rule and of rules with 4x and 16x the cells: per-object log-density changes and the NLL under each rule")
p.add_argument("--quad_audit", action="store_true", help="after scoring, at posterior states from 2 further sweeps: per test row |log Z_Q - log Z_4Q| (the normaliser with 4x the cells) and the relative error of its coefficient gradient, by decile of the learned ell_y damping; the latent-field magnitude ||P_n|| on test and training rows")
p.add_argument("--save_rows", action="store_true", help="save per-test-row scores (logp, pit, crps, cde term, mean, median) as <out>_rows.npz")
p.add_argument("--n_train_max", type=int, default=0, help="> 0: train on a seed-0 random subset of this many pooled training rows (common_data.load_split)")
p.add_argument("--zero_field", action="store_true", help="TRANSFORM-ONLY baseline: the latent field is switched off (phi = 0), so p(y | x) = T'(y) w_x'(T(y)) "
               "from the learnable transform and the u-warp head alone")
p.add_argument("--matmul", default="fp32", choices=["fp32", "tf32"], help="TF32 corrupts the hyperparameter gradients at large J (September 2026)")
p.add_argument("--xla_autotune_level", type=int, default=4)
args = p.parse_args()

os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + f" --xla_gpu_autotune_level={args.xla_autotune_level}").strip()

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from scipy.stats import kstest  # noqa: E402

from algorithms.calibration_metrics import photoz_trio  # noqa: E402
from common_data import load_split, report  # noqa: E402
from data.target_transform import KDETransform  # noqa: E402

jax.config.update("jax_default_matmul_precision", "float32" if args.matmul == "fp32" else "tensorfloat32")
t0 = time.time()
DATASET = args.dataset
OUT = os.path.join(_HERE, args.out or f"results/{DATASET}_nystrom.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
N_CHAINS = args.chains
assert N_CHAINS % 2 == 0, "--chains must be even (antithetic pairs)"
SIGNS = jnp.concatenate([jnp.ones(N_CHAINS // 2), -jnp.ones(N_CHAINS // 2)])
GAMMA, KM, J = args.gamma_xi, args.m_modes, args.j_feat
LEARN_TR = not args.fixed_transform
GIBBS, ELLHEAD, UW = args.gibbs, args.elly_head, args.u_warp > 0
UW_J = args.u_warp
NO_ENC = args.no_enc
assert not (NO_ENC and (GIBBS or ELLHEAD or UW or args.bw_full)), "--no_enc: no --gibbs / --elly_head / --u_warp / --bw_full (they are encoder heads)"
MUON_BETA = 0.95

# ---------------- data and target transform ----------------
_d = load_split(args.target_npz, n_train_max=args.n_train_max)
X_np, y_tr = _d["train"]
X_test_np, y_te = _d["test"]
ES = args.val_frac > 0
if ES:                                                                                    # validation rows ride IN FRONT of the test rows
    _n_all = X_np.shape[0]; N_VAL2 = int(round(args.val_frac * _n_all))
    _perm = np.random.RandomState(args.es_seed).permutation(_n_all); _iv, _it = _perm[:N_VAL2], _perm[N_VAL2:]
    X_test_np = np.concatenate([X_np[_iv], X_test_np], axis=0); y_val = y_tr[_iv]
    X_np, y_tr = X_np[_it], y_tr[_it]
else:
    N_VAL2 = 0
Y_PRED = np.concatenate([y_val, y_te]) if ES else y_te
N_TE = len(y_te)
N, D = X_np.shape
_t_kde = time.time()
transform = KDETransform(bandwidth_factor=args.kde_factor, reflect_lower=args.y_lower_bound, use_jax=True).fit(y_tr)   # fp32 on the GPU
print(f"[transform] KDE of {N} training targets on {transform.n_grid} grid points (fp32, {jax.default_backend()}): {time.time() - _t_kde:.1f}s", flush=True)
U_TR_np, U_TE_np, LD_TE_np = transform.transform(y_tr), transform.transform(Y_PRED), transform.log_deriv(Y_PRED)
JAC_FIXED = -float(np.sum(transform.log_deriv(y_tr))) if args.fixed_transform else 0.0    # the fixed transform's Jacobian -sum log T'(y): train NLL in y units


class GridTransform:
    """numpy view of a learned transform (piecewise-linear density between the knots) for scoring: transform / inverse / log_deriv."""
    def __init__(self, yg, g, eps=1e-6):
        self.yg, self.g, self.eps = np.asarray(yg, np.float64), np.asarray(g, np.float64), eps
        d = np.exp(self.g); Z = np.trapezoid(d, self.yg)
        self.fine_y = np.linspace(self.yg[0], self.yg[-1], 100 * (len(self.yg) - 1) + 1)   # includes the knots: trapezoid exact
        dens = np.interp(self.fine_y, self.yg, d) / Z
        self.fine_ld = np.log(np.maximum(dens, 1e-300))
        fu = np.concatenate([[0.0], np.cumsum(0.5 * (dens[:-1] + dens[1:]) * np.diff(self.fine_y))]); self.fine_u = fu / fu[-1]

    def transform(self, y):
        return np.clip(np.interp(np.asarray(y, np.float64).reshape(-1), self.fine_y, self.fine_u), self.eps, 1.0 - self.eps)

    def inverse_transform(self, u):
        return np.interp(np.clip(np.asarray(u, np.float64).reshape(-1), self.eps, 1.0 - self.eps), self.fine_u, self.fine_y)

    def log_deriv(self, y):
        return np.interp(np.asarray(y, np.float64).reshape(-1), self.fine_y, self.fine_ld)


if LEARN_TR:
    _tr_lo = float(args.y_lower_bound) if args.y_lower_bound is not None else float(y_tr.min() - 6.0 * transform.bandwidth)
    _tr_hi = float(y_tr.max() + 6.0 * transform.bandwidth)
    TR_YG = np.linspace(_tr_lo, _tr_hi, args.tr_knots); TR_DY = float(TR_YG[1] - TR_YG[0])
    TR_G0 = np.asarray(transform.log_deriv(TR_YG), np.float64)
    TR_G0 = TR_G0 - np.log(np.trapezoid(np.exp(TR_G0), TR_YG))                          # log KDE density at the knots, normalised on the grid
    TR_SMOOTH_SD = float(args.tr_smooth_scale * np.sqrt(np.mean(np.diff(TR_G0, 2) ** 2)))

    def _tr_seg(y, tag):
        """Knot segment and local offset of each target; targets beyond the grid (test rows) are clamped to the end knots."""
        y = np.asarray(y, np.float64).reshape(-1)
        k = np.clip(np.floor((y - _tr_lo) / TR_DY).astype(np.int64), 0, args.tr_knots - 2)
        t = (y - TR_YG[k]) / TR_DY; n_out = int(np.sum((t < -1e-9) | (t > 1 + 1e-9)))
        if n_out:
            print(f"[transform] {n_out} {tag} target(s) outside the knot grid [{_tr_lo:.4f}, {_tr_hi:.4f}] clamped to the end knots", flush=True)
        return k, np.clip(t, 0.0, 1.0)
    _ktr, _ttr = _tr_seg(y_tr, "training"); _kte, _tte = _tr_seg(Y_PRED, "test")
    print(f"[transform] LEARNABLE: {args.tr_knots} knots on [{_tr_lo:.4f}, {_tr_hi:.4f}] (dy {TR_DY:.5f}), init = KDE factor {args.kde_factor}"
          f"{' reflected at %g' % args.y_lower_bound if args.y_lower_bound is not None else ''}, smoothness prior sd {TR_SMOOTH_SD:.5f}", flush=True)
else:
    print(f"[transform] fixed KDE-CDF, factor {args.kde_factor}", flush=True)
X = jnp.asarray(X_np, jnp.float32)
X_test = jnp.asarray(X_test_np, jnp.float32)
ld_test = jnp.asarray(LD_TE_np, jnp.float32)
n_batches = args.n_batches if args.n_batches > 0 else (10 if N <= 200_000 else 20)
N_B = N // n_batches
if args.align > 1 and N_B >= 4 * args.align:
    N_B = (N_B // args.align) * args.align
n_m = N // N_B
scale_g = float(N) / N_B
G_B = min(args.grad_batch_rows, N_B) if args.grad_batch_rows > 0 else N_B                  # per-chain gradient batch
scale_gb = float(N) / G_B
ROW_NC, ROW_NR = N // N_B, N - (N // N_B) * N_B
COLLECT_EVERY = max(1, min(args.collect_every, 2 * n_m))
NU_X, NU_M = float(args.nu_x), float(args.nu_m)
ELL_X0 = args.ell_x0 if args.ell_x0 > 0 else float(np.sqrt(X_np.var(0).sum()))
LOG_ELL0 = math.log(ELL_X0)

# ---------------- spectral target-axis latent + Gauss-Legendre link ----------------
MC = 4096                                                                                 # period-2 circle resolution of the mode bookkeeping
assert 1 <= KM <= MC // 2 + 1
NG = 2 * KM                                                                               # latent columns [Re(mode 0..K-1), Im(mode 0..K-1)]
_km = np.arange(KM)
_km_special = (_km == 0) | (_km == MC // 2)
CSCALE = jnp.asarray(np.where(_km_special, np.sqrt(MC), np.sqrt(MC / 2.0)), jnp.float32)
FAC = np.where(_km_special, 1.0 / MC, 2.0 / MC)
IMASK = jnp.asarray(np.where(_km_special, 0.0, 1.0), jnp.float32)
SPEC_C = args.spec_cells if args.spec_cells > 0 else KM
SPEC_G = args.spec_gauss
Q = SPEC_C * SPEC_G
M_PRED = Q + 2                                                                            # predictive rows: node densities + density and CDF at u_n
_gx, _gw = np.polynomial.legendre.leggauss(SPEC_G)
_t, _wt = 0.5 * (_gx + 1.0), 0.5 * _gw
SPEC_U = ((np.arange(SPEC_C)[:, None] + _t[None, :]) / SPEC_C).reshape(-1)               # (Q,) nodes in [0, 1]
SPEC_W = np.broadcast_to(_wt[None, :] / SPEC_C, (SPEC_C, SPEC_G)).reshape(-1)             # (Q,) weights, sum 1
_lag = [np.polynomial.polynomial.Polynomial.fromroots(np.delete(_t, g)) for g in range(SPEC_G)]
_lag_int = [(pl / pl(_t[g])).integ() for g, pl in enumerate(_lag)]
SPEC_A_NODE = np.stack([[li(_t[g]) for li in _lag_int] for g in range(SPEC_G)])


def _trig_rows(u):
    """(n, NG) rows E(u): [FAC_k cos(pi k u), -FAC_k sin(pi k u) (masked)] so that the field at u is P . E(u)."""
    u = np.asarray(u, np.float64).reshape(-1)
    th = np.pi * u[:, None] * _km[None, :]
    return np.concatenate([FAC * np.cos(th), -FAC * np.asarray(IMASK, np.float64) * np.sin(th)], axis=1)


def spec_obs(u):
    """Packed observation rows (n, NG + 1 + G + 1): trig basis at u, the cell index of u, the within-cell CDF weights, u."""
    u = np.clip(np.asarray(u, np.float64).reshape(-1), 0.0, 1.0 - 1e-12)
    ci = np.minimum(np.floor(u * SPEC_C).astype(np.int64), SPEC_C - 1)
    A = np.stack([li(u * SPEC_C - ci) for li in _lag_int], axis=1)
    return np.concatenate([_trig_rows(u), ci[:, None].astype(np.float64), A, u[:, None]], axis=1)


SPEC_EQ = jnp.asarray(_trig_rows(SPEC_U).T, jnp.float32)                                  # (NG, Q): coefficients -> node values
SPEC_WQ = jnp.asarray(SPEC_W, jnp.float32)
I_U = NG + 1 + SPEC_G                                                                     # column of u in the observation rows
B = jnp.asarray(spec_obs(U_TR_np), jnp.float32)                                           # fixed observation rows (fixed transform)
B_test = jnp.asarray(spec_obs(U_TE_np), jnp.float32)


class LIK:
    """log p(u) = P . E(u) - log Z(P), Z by the composite Gauss-Legendre rule; log-concave in P."""
    @staticmethod
    def _nodes(P):
        F = P @ SPEC_EQ
        mx = jnp.max(F, axis=-1, keepdims=True)
        e = jnp.exp(F - mx) * SPEC_WQ
        S = jnp.sum(e, axis=-1, keepdims=True)
        return F, mx[..., 0] + jnp.log(S[..., 0]), e / S

    @staticmethod
    def nll(P, Bm):
        return jnp.sum(-jnp.sum(P * Bm[:, :NG], axis=-1) + LIK._nodes(P)[1])

    @staticmethod
    def grad(P, Bm):
        return LIK._nodes(P)[2] @ SPEC_EQ.T - Bm[:, :NG]

    @staticmethod
    def masses(P):
        return LIK._nodes(P)[2]                                                           # node masses (n, Q); per-row Hessian diag(p) - p p^T

    @staticmethod
    def pred(P, Bm):
        """(n, Q + 2): node densities, density and CDF at the observed points."""
        F, logZ, _ = LIK._nodes(P)
        dens = jnp.exp(F - logZ[:, None])
        dc = dens.reshape(dens.shape[0], SPEC_C, SPEC_G)
        mass = jnp.sum(dc * SPEC_WQ.reshape(SPEC_C, SPEC_G)[None], axis=-1)
        Fst = jnp.concatenate([jnp.zeros_like(mass[:, :1]), jnp.cumsum(mass, axis=1)[:, :-1]], axis=1)
        ci = Bm[:, NG].astype(jnp.int32)
        dcell = jnp.take_along_axis(dc, ci[:, None, None], axis=1)[:, 0, :]
        cdf = jnp.take_along_axis(Fst, ci[:, None], axis=1)[:, 0] + jnp.sum(Bm[:, NG + 1:NG + 1 + SPEC_G] * dcell, axis=1) / SPEC_C
        return jnp.concatenate([dens, jnp.exp(jnp.sum(P * Bm[:, :NG], axis=-1) - logZ)[:, None], cdf[:, None]], axis=1)


# ---------------- hyperparameter vector: tv = [log ell_x (D, frozen), log var, log ell_m | transform knots] ----------------
I_V, I_LM = D, D + 1
I_TR = D + 2
_TR_KM = jnp.asarray(_km, jnp.float32); _TR_FAC = jnp.asarray(FAC, jnp.float32)
_LAG_COEF = jnp.asarray(np.stack([np.pad(np.asarray(li.coef, np.float64), (0, SPEC_G + 1 - len(li.coef))) for li in _lag_int]), jnp.float32)
if LEARN_TR:
    TR_K_TR, TR_T_TR = jnp.asarray(_ktr, jnp.int32), jnp.asarray(_ttr, jnp.float32)
    TR_K_TE, TR_T_TE = jnp.asarray(_kte, jnp.int32), jnp.asarray(_tte, jnp.float32)


def _trig_jax(u):
    th = jnp.pi * u[:, None] * _TR_KM[None, :]
    return jnp.concatenate([_TR_FAC * jnp.cos(th), -_TR_FAC * IMASK * jnp.sin(th)], axis=1)


def _spec_obs_jax(u):
    """JAX version of spec_obs."""
    u = jnp.clip(u, 0.0, 1.0 - 1e-7)
    ci = jnp.minimum(jnp.floor(u * SPEC_C), SPEC_C - 1); t = u * SPEC_C - ci
    A = jnp.stack([jnp.polyval(_LAG_COEF[g][::-1], t) for g in range(SPEC_G)], axis=1)
    return jnp.concatenate([_trig_jax(u), ci[:, None], A, u[:, None]], axis=1)


def tr_cum(g):
    d = jnp.exp(g)
    C = jnp.concatenate([jnp.zeros((1,), d.dtype), jnp.cumsum(0.5 * (d[:-1] + d[1:])) * TR_DY])
    return d, C, C[-1]


def tr_u(g, k, t):
    """u = F(y) for rows in knot segment k at local offset t."""
    d, C, Z = tr_cum(g); d0, d1 = d[k], d[k + 1]
    return jnp.clip((C[k] + TR_DY * (d0 * t + 0.5 * (d1 - d0) * t * t)) / Z, 1e-6, 1.0 - 1e-6)


def tr_ld(g, k, t):
    """log F'(y) for rows in segment k at offset t."""
    d, C, Z = tr_cum(g)
    return jnp.log(d[k] * (1.0 - t) + d[k + 1] * t) - jnp.log(Z)


def obs_rows(tv, idx):
    """Observation rows of the training rows idx (with u in column I_U under the u-warp)."""
    if LEARN_TR:
        u = tr_u(tv[I_TR:], TR_K_TR[idx], TR_T_TR[idx])
        return _spec_obs_jax(u) if UW else _trig_jax(u)
    return B[idx]


def B_test_of(tv):
    return _spec_obs_jax(tr_u(tv[I_TR:], TR_K_TE, TR_T_TE)) if LEARN_TR else B_test


def ld_test_of(tv):
    return tr_ld(tv[I_TR:], TR_K_TE, TR_T_TE) if LEARN_TR else ld_test


def jac_batch(tv, idx):
    """sum_b log F'(y_b) over the batch (the transform's Jacobian in the objective)."""
    return jnp.sum(tr_ld(tv[I_TR:], TR_K_TR[idx], TR_T_TR[idx]))


def transform_of(tv_row):
    return GridTransform(TR_YG, np.asarray(tv_row[I_TR:], np.float64)) if LEARN_TR else transform


# ---------------- u-warp of the target axis ----------------
UW_G = 256                                                                                # knots of the warp density
_UW_UG = jnp.linspace(0.0, 1.0, UW_G + 1)
_UW_PJ = jnp.pi * jnp.arange(1, max(UW_J, 1) + 1, dtype=jnp.float32)
_UW_BJ = args.uw_bound / jnp.arange(1, max(UW_J, 1) + 1, dtype=jnp.float32)


def uw_coef(raw):
    return _UW_BJ * jnp.tanh(raw / _UW_BJ)


def _uw_tables(c):
    """Knot values of w' (unnormalised) and the cumulative integral at the knots, per row."""
    eg = jnp.exp(c @ jnp.cos(_UW_PJ[:, None] * _UW_UG[None, :]))                         # (n, G + 1)
    Wc = jnp.concatenate([jnp.zeros((c.shape[0], 1)), jnp.cumsum(0.5 * (eg[:, :-1] + eg[:, 1:]) / UW_G, axis=1)], axis=1)
    return eg, Wc


def uw_eval_grid(c, u):
    """Per-row monotone warp at a per-row grid u (n, m): v = w(u) (exact integral of the piecewise-linear w'), log w'(u)."""
    eg, Wc = _uw_tables(c)
    Z = Wc[:, -1:]
    k = jnp.clip(jnp.floor(u * UW_G).astype(jnp.int32), 0, UW_G - 1); t = jnp.clip(u * UW_G - k, 0.0, 1.0)
    d0 = jnp.take_along_axis(eg, k, axis=1); d1 = jnp.take_along_axis(eg, k + 1, axis=1); Wk = jnp.take_along_axis(Wc, k, axis=1)
    return (Wk + (d0 * t + 0.5 * (d1 - d0) * t * t) / UW_G) / Z, jnp.log(d0 * (1.0 - t) + d1 * t) - jnp.log(Z)


def uw_eval(c, u):
    """The warp at one u per row: v (clipped below 1), log w'(u)."""
    v, lw = uw_eval_grid(c, u[:, None])
    return jnp.clip(v[:, 0], 0.0, 1.0 - 1e-7), lw[:, 0]


def obs_w(K_rows, Bm):
    """Observation rows at v = w_x(u) (warp coefficients = the last UW_J feature columns) and log w_x'(u); identity without the u-warp."""
    if not UW:
        return Bm, jnp.zeros((Bm.shape[0],), Bm.dtype)
    v, lj = uw_eval(uw_coef(K_rows[:, -UW_J:]), Bm[:, I_U])
    return _spec_obs_jax(v), lj


def pred_w(P, K_rows, Bm):
    """Predictive rows (node densities in v, density at the observation in u, CDF)."""
    Bw, lj = obs_w(K_rows, Bm)
    r = LIK.pred(P, Bw)
    return r.at[:, Q].multiply(jnp.exp(lj)) if UW else r


# ---------------- target-axis prior spectrum ----------------
def _matern_of(a, nu):
    """Matern correlation at a = sqrt(2 nu) r / ell, half-integer nu or inf."""
    if nu == float("inf"):
        return jnp.exp(-0.5 * a * a)
    pp = int(round(nu - 0.5))
    if pp < 0 or abs(nu - (pp + 0.5)) > 1e-9:
        raise SystemExit(f"nu {nu}: only half-integer smoothness (0.5, 1.5, 2.5, ...) or inf")
    c = [math.factorial(pp) / math.factorial(2 * pp) * math.factorial(pp + i) / (math.factorial(i) * math.factorial(pp - i)) * 2.0 ** (pp - i) for i in range(pp + 1)]
    return sum(ci * a ** (pp - i) for i, ci in enumerate(c)) * jnp.exp(-a)


_W_M = jnp.asarray(np.pi * np.arange(MC // 2 + 1), jnp.float32)                          # mode frequencies on the period-2 circle
_LC_M = (math.log(2.0 * math.sqrt(math.pi)) + math.lgamma(NU_M + 0.5) - math.lgamma(NU_M) + NU_M * math.log(2.0 * NU_M)) if NU_M != float("inf") else 0.0


def _log_spec(lell, w):
    """log Matern-nu_m spectral density at frequencies w for log length scale lell."""
    if NU_M == float("inf"):
        return 0.5 * math.log(2.0 * math.pi) + lell - 0.5 * jnp.exp(2.0 * lell) * w ** 2
    return _LC_M - 2.0 * NU_M * lell - (NU_M + 0.5) * jnp.log(2.0 * NU_M * jnp.exp(-2.0 * lell) + w ** 2)


def amp_of(tv):
    """Prior amplitudes S (KM,) of the retained modes from the EXACT spectrum (MC / 2) S(pi k) (the periodised Matern kernel), floor nugget / var;
    the constant mode (which cancels in the normalised density) is removed."""
    Lr = jnp.sqrt((MC / 2.0) * jnp.exp(_log_spec(tv[I_LM], _W_M)) + args.nugget / jnp.exp(tv[I_V]))
    S = CSCALE * Lr[:KM]
    return S.at[0].set(0.0), Lr


def damp_from_c(tv, c):
    """--elly_head: per-object mode damping (n, KM) S_k(ell_m e^c) / S_k(ell_m)."""
    w = _W_M[:KM]; nug = args.nugget / jnp.exp(tv[I_V])
    s0 = jnp.sqrt((MC / 2.0) * jnp.exp(_log_spec(tv[I_LM], w)) + nug)
    si = jnp.sqrt((MC / 2.0) * jnp.exp(_log_spec(tv[I_LM] + c[:, None], w)) + nug)
    return si / s0[None, :]


def latent_scaled(z, S):
    return jnp.concatenate([z[..., :KM] * S, z[..., KM:NG] * (IMASK * S)], axis=-1)


# ---------------- encoder ----------------
AMP_IDX = D                                                                               # encoder outputs: [warp (D) | log-amplitude | log ell_y | Gibbs (D) | u-warp (UW_J)]
ELLH_IDX = D + 1
GB_IDX = ELLH_IDX + int(ELLHEAD)
UW_IDX = GB_IDX + (D if GIBBS else 0)
N_OUT = UW_IDX + UW_J


class PreLNEncoder(eqx.Module):
    """x -> [x + 0.01 MLP(x) (D) | 0.01 MLP(x) (heads)]: pre-LayerNorm MLP with a residual warp on the first D outputs."""
    layers: tuple
    norms: tuple
    act: str = eqx.field(static=True)

    def __init__(self, in_size, widths, key, out_size, act="softplus"):
        sizes = [in_size] + list(widths) + [out_size]
        keys = jax.random.split(key, len(sizes) - 1)
        self.layers = tuple(eqx.nn.Linear(sizes[i], sizes[i + 1], key=keys[i]) for i in range(len(sizes) - 1))
        self.norms = tuple(eqx.nn.LayerNorm(w) for w in widths[:-1])
        self.act = act

    def __call__(self, x):
        f = {"sigmoid": jax.nn.sigmoid, "relu": jax.nn.relu, "gelu": jax.nn.gelu}.get(self.act, jax.nn.softplus)
        h = f(self.layers[0](x))
        for ln, lin in zip(self.norms, self.layers[1:-1]):
            h = f(lin(ln(h)))
        return (0.01 * self.layers[-1](h)).at[:D].add(x)


class BWEncoder(eqx.Module):
    """--bw_full: z = exp(s) (I + B) e(x) on the warp outputs, the heads unchanged; s (1,) and B (D * D,) are flat vectors (Adam, not Muon)."""
    base: eqx.Module
    log_s: jax.Array
    B: jax.Array

    def __call__(self, x):
        out = self.base(x)
        e = out[:D]
        return jnp.concatenate([jnp.exp(self.log_s[0]) * (e + self.B.reshape(D, D) @ e), out[D:]])


def _gauss_init(mod, seed):
    """N(0, 1/fan_in) weights, zero biases."""
    key = jax.random.PRNGKey(seed)
    ws, bs = [], []
    for lyr in mod.layers:
        key, kw = jax.random.split(key)
        ws.append(jax.random.normal(kw, lyr.weight.shape) / math.sqrt(lyr.weight.shape[1]))
        bs.append(jnp.zeros_like(lyr.bias))
    mod = eqx.tree_at(lambda mo: [l.weight for l in mo.layers], mod, ws)
    return eqx.tree_at(lambda mo: [l.bias for l in mo.layers], mod, bs)


ENC_WIDTHS = tuple(int(w) for w in args.widths.split(",")) if args.widths else (args.width,) * args.depth


def make_encoder(seed):
    if NO_ENC:
        return eqx.nn.Identity()
    base = _gauss_init(PreLNEncoder(D, ENC_WIDTHS, jax.random.PRNGKey(seed), out_size=N_OUT, act=args.enc_act), seed)
    return BWEncoder(base, jnp.zeros((1,), jnp.float32), jnp.zeros((D * D,), jnp.float32)) if args.bw_full else base


phi, enc_static = eqx.partition(make_encoder(args.enc_seed), eqx.is_inexact_array)
PRIOR_MASK = jax.tree_util.tree_map_with_path(lambda path, leaf: args.prior_var_w if (jax.tree_util.keystr(path).endswith(".weight") and leaf.ndim == 2) else 0.0, phi)

# ---------------- Nystrom basis ----------------


def _kmeans_device(Xa, A0, iters, chunk=16384):
    """Lloyd's k-means on the default JAX device (row chunks, no N x J distance matrix); an empty cluster keeps its centre."""
    n, J_ = len(Xa), len(A0)
    n_pad = -(-n // chunk) * chunk
    Xd = jnp.asarray(np.concatenate([Xa, np.zeros((n_pad - n, Xa.shape[1]))]), jnp.float32)
    valid = jnp.arange(n_pad) < n

    @jax.jit
    def step(A):
        a2 = jnp.sum(A * A, axis=1)
        lab = jax.lax.map(lambda xc: jnp.argmin(a2[None, :] - 2.0 * jnp.dot(xc, A.T, precision=jax.lax.Precision.HIGHEST), axis=1),
                          Xd.reshape(-1, chunk, Xd.shape[1])).reshape(-1)
        lab = jnp.where(valid, lab, J_)
        cnt = jax.ops.segment_sum(valid.astype(jnp.float32), lab, num_segments=J_ + 1)[:J_]
        sm = jax.ops.segment_sum(Xd, lab, num_segments=J_ + 1)[:J_]
        return jnp.where(cnt[:, None] > 0, sm / jnp.maximum(cnt, 1.0)[:, None], A), cnt
    A = jnp.asarray(A0, jnp.float32)
    for _ in range(iters):
        A, cnt = step(A)
    return np.asarray(A, np.float64), np.asarray(cnt).astype(np.int64)


_t0k = time.time()
_Xa = X_np.astype(np.float64)
_A, _cnt = _kmeans_device(_Xa, _Xa[np.random.RandomState(args.nys_seed).choice(N, J, replace=False)], args.kmeans_iters)
X_ANCH = jnp.asarray(_A, jnp.float32)
print(f"[x basis] Nystrom: {J} k-means anchors ({args.kmeans_iters} Lloyd iterations on {jax.devices()[0].platform}, {time.time() - _t0k:.1f}s; "
      f"cluster sizes min {_cnt.min()} median {int(np.median(_cnt))} max {_cnt.max()})", flush=True)
_SCL_X = 1.0 if NU_X == float("inf") else math.sqrt(2.0 * NU_X)


def _kx(Za, Zb, exact=False):
    """Unit-variance Matern-nu_x kernel between rows of Za and Zb (already divided by ell_x); exact differences for the anchor block,
    HIGHEST-precision matmul otherwise (TF32 distances break the Cholesky)."""
    if exact:
        d2 = jnp.sum((Za[:, None, :] - Zb[None, :, :]) ** 2, -1)
    else:
        d2 = jnp.clip(jnp.sum(Za ** 2, 1)[:, None] - 2.0 * jnp.dot(Za, Zb.T, precision=jax.lax.Precision.HIGHEST) + jnp.sum(Zb ** 2, 1)[None, :], 0.0, None)
    return jnp.exp(-0.5 * d2) if NU_X == float("inf") else _matern_of(_SCL_X * jnp.sqrt(d2 + 1e-12), NU_X)


def _kx_gibbs(Za, La, Zb, Lb):
    """Gibbs-Paciorek Matern kernel with per-coordinate local log length-scale multipliers La (n_a, D), Lb (n_b, D)."""
    s2a, s2b = jnp.exp(2.0 * La)[:, None, :], jnp.exp(2.0 * Lb)[None, :, :]
    Sm = 0.5 * (s2a + s2b)
    Qd = jnp.sum((Za[:, None, :] - Zb[None, :, :]) ** 2 / Sm, -1)
    lpref = jnp.sum(0.5 * (La[:, None, :] + Lb[None, :, :]) - 0.5 * jnp.log(Sm), -1)
    base = jnp.exp(-0.5 * Qd) if NU_X == float("inf") else _matern_of(_SCL_X * jnp.sqrt(Qd + 1e-12), NU_X)
    return jnp.exp(lpref) * base


def _kx_gibbs_c(Za, La, Zb, Lb):
    """The Gibbs kernel in row chunks of Za with rematerialisation (memory O(chunk x anchors x D))."""
    C = args.gibbs_dchunk
    if C <= 0 or Za.shape[0] <= C:
        return _kx_gibbs(Za, La, Zb, Lb)
    n = Za.shape[0]; nc = -(-n // C); pad = nc * C - n
    padr = lambda a: jnp.pad(a, ((0, pad), (0, 0)), mode="edge").reshape(nc, C, a.shape[1])  # noqa: E731
    return jax.lax.map(jax.checkpoint(lambda t: _kx_gibbs(t[0], t[1], Zb, Lb)), (padr(Za), padr(La))).reshape(nc * C, -1)[:n]


DAMP = ELLHEAD
W_ROW = J + (KM if DAMP else 0) + UW_J                                                     # feature row: [Nystrom (J) | mode damping (KM) | raw u-warp coefficients]


def phi_of(tv, phi_, Xa):
    """Feature rows (n, W_ROW): sqrt(var) sigma(x) L^-1 k(Z_a, z(x)) [| per-object mode damping | raw u-warp coefficients]."""
    enc = eqx.combine(phi_, enc_static)
    E = jax.vmap(enc)(Xa)
    Ea = jax.vmap(enc)(X_ANCH)
    inv_ell = jnp.exp(-tv[:D])
    Em, Za = E[:, :D] * inv_ell[None, :], Ea[:, :D] * inv_ell[None, :]
    if GIBBS:
        gb = args.gibbs_bound
        La, Lx = gb * jnp.tanh(Ea[:, GB_IDX:GB_IDX + D] / gb), gb * jnp.tanh(E[:, GB_IDX:GB_IDX + D] / gb)
        Kaa, Kxa = _kx_gibbs_c(Za, La, Za, La), _kx_gibbs_c(Em, Lx, Za, La)
    else:
        Kaa, Kxa = _kx(Za, Za, exact=True), _kx(Em, Za)
    Lc = jnp.linalg.cholesky(Kaa + args.nys_jitter * jnp.eye(J))
    Linv = jax.scipy.linalg.solve_triangular(Lc, jnp.eye(J), lower=True)
    amp = 1.0 if NO_ENC else jnp.exp(jnp.clip(E[:, AMP_IDX], -6.0, 6.0))[:, None]
    if args.zero_field:                                                                     # transform-only baseline: no latent field
        amp = 0.0 * amp
    K_ = amp * jnp.sqrt(jnp.exp(tv[I_V])) * (Kxa @ Linv.T)
    if DAMP:
        K_ = jnp.concatenate([K_, damp_from_c(tv, jnp.clip(E[:, ELLH_IDX], -3.0, 3.0))], axis=1)
    if UW:
        K_ = jnp.concatenate([K_, E[:, UW_IDX:UW_IDX + UW_J]], axis=1)
    return K_


def _damp_cols(K_rows):
    d = K_rows[:, J:J + KM]
    return jnp.concatenate([d, d], axis=1)


def fwd_F(K_rows, xi, S):
    """Per-row coefficient rows P = phi xi diag(S) (n, NG), times the per-object mode damping under --elly_head."""
    P = K_rows[:, :J] @ latent_scaled(xi, S)
    return P * _damp_cols(K_rows) if DAMP else P


def bwd_xi(K_rows, gP, S):
    """Adjoint of fwd_F wrt xi."""
    if DAMP:
        gP = gP * _damp_cols(K_rows)
    return latent_scaled(K_rows[:, :J].T @ gP, S)


# ---------------- row-chunked full-data operations ----------------
def rows_sum(fn, tv, phi_):
    """fn(Kc) -> pytree of per-chunk sums; total over all N rows (features rebuilt per chunk of N_B rows)."""
    tot = jax.tree.map(lambda t: jnp.sum(t, axis=0), jax.lax.map(lambda xc: fn(phi_of(tv, phi_, xc)), X[:ROW_NC * N_B].reshape(ROW_NC, N_B, D)))
    if ROW_NR:
        tot = jax.tree.map(lambda a, b: a + b, tot, fn(phi_of(tv, phi_, X[ROW_NC * N_B:])))
    return tot


def feat_all(tv, phi_):
    """Feature rows of ALL training rows (N, W_ROW), built in chunks of N_B rows."""
    kc = jax.lax.map(lambda xc: phi_of(tv, phi_, xc), X[:ROW_NC * N_B].reshape(ROW_NC, N_B, D)).reshape(ROW_NC * N_B, W_ROW)
    return jnp.concatenate([kc, phi_of(tv, phi_, X[ROW_NC * N_B:])], axis=0) if ROW_NR else kc


_FC_GB = N * W_ROW * 4 / 1e9
FEAT_CACHE = bool(args.feat_cache) and _FC_GB <= args.feat_cache_max_gb
print(f"[feat cache] {'ON: training feature rows built once per sweep block' if FEAT_CACHE else 'OFF: feature rows rebuilt per kick'} (~{_FC_GB:.1f} GB"
      f"{'' if FEAT_CACHE or not args.feat_cache else ' > --feat_cache_max_gb %g' % args.feat_cache_max_gb})", flush=True)


# ---------------- Kronecker preconditioner, whitening, probes ----------------
def _eigh64(A):
    """Symmetric eigendecomposition on the host in float64 (the GPU float32 syevd can fail on the amplitude-scaled curvature)."""
    def f(a):
        w, v = np.linalg.eigh(np.asarray(a, np.float64))
        return w.astype(np.float32), v.astype(np.float32)
    return jax.pure_callback(f, (jax.ShapeDtypeStruct(A.shape[:-1], jnp.float32), jax.ShapeDtypeStruct(A.shape, jnp.float32)), A, vmap_method="expand_dims")


def kron_factors(tv, phi_, xi_ref):
    """(U, V, s): eigenvectors of G = Phi^T Phi and of the amplitude-scaled mean node curvature, s = sqrt(lam_G (x) lam_S + 1)."""
    S, _ = amp_of(tv)

    def stats(Kc):
        pq = LIK.masses(fwd_F(Kc, xi_ref, S))
        a2 = jnp.sum(_damp_cols(Kc) ** 2, axis=0) if DAMP else jnp.zeros((NG,))
        return jnp.sum(pq, axis=0), pq.T @ pq, Kc[:, :J].T @ Kc[:, :J], a2
    sd, ww, G, a2 = rows_sum(stats, tv, phi_)
    Wb = SPEC_EQ @ ((jnp.diag(sd) - ww) / N) @ SPEC_EQ.T
    Sf = jnp.concatenate([S, S * IMASK])
    if DAMP:                                                                              # row-averaged squared damping per mode
        Sf = Sf * jnp.sqrt(a2 / N)
    Sm = Sf[:, None] * Wb * Sf[None, :]
    lamK, U = jnp.linalg.eigh(0.5 * (G + G.T))
    lamM, V = _eigh64(0.5 * (Sm + Sm.T))
    return U, V, jnp.sqrt(jnp.clip(jnp.outer(lamK, lamM), 0.0, None) + 1.0)


def to_xi(x, U, V, s):
    return U @ ((x / s) @ V.T)


def from_xi(xi, U, V, s):
    return ((U.T @ xi) @ V) * s


def pull(g, U, V, s):
    return ((U.T @ g) @ V) / s


def hess_op(tv, phi_, xi_ref):
    """Gauss-Newton Hessian-vector product of the likelihood over ALL rows."""
    S, _ = amp_of(tv)

    def hv(dxi):
        def chunk(Kc):
            pc = LIK.masses(fwd_F(Kc, xi_ref, S))
            Y = fwd_F(Kc, dxi, S) @ SPEC_EQ
            return bwd_xi(Kc, (pc * Y - pc * jnp.sum(pc * Y, axis=-1, keepdims=True)) @ SPEC_EQ.T, S)
        return rows_sum(chunk, tv, phi_)
    return hv


def lam_probe(tv, phi_, xi_ref, U, V, s):
    """Power iteration for lambda_max of the whitened Hessian T^T (I + H) T."""
    hv = hess_op(tv, phi_, xi_ref)

    def op(Vv):
        dxi = to_xi(Vv, U, V, s)
        return pull(dxi + hv(dxi), U, V, s)

    def body(carry, _):
        vv, _l = carry
        wv = op(vv)
        return (wv / jnp.linalg.norm(wv), jnp.vdot(vv, wv) / jnp.vdot(vv, vv)), None
    (_, lm), _ = jax.lax.scan(body, (jax.random.normal(jax.random.PRNGKey(11), (J, NG)), jnp.asarray(1.0)), None, length=args.probe_iters)
    return lm


def h_of_lam(lam):
    cap = args.h_xi_max if args.h_xi_max > 0 else 1.0 / (2.0 * GAMMA)
    h = jnp.minimum(cap, args.h_xi_factor / jnp.sqrt(jnp.maximum(jnp.abs(jnp.asarray(lam, jnp.float32)), 1.0)))
    return jnp.stack([h, jnp.asarray(GAMMA, jnp.float32)])


# ---------------- SMS-UBU inner chains ----------------
def _cst(t, g):
    e = jnp.exp(-g * t)
    sv = jnp.sqrt((1 - e * e) / (2 * g))
    a = ((1 - e) / g) / (jnp.sqrt(t) * sv)
    return (t, e, sv, a, jnp.sqrt(jnp.clip(1 - a * a, 0.0, None)), g)


def u_step(cst, x, v, key, sg):
    t, e, sv, a, b_, g = cst
    xi = sg * jax.random.normal(key, (2,) + x.shape)
    z1 = jnp.sqrt(t) * xi[0]
    z2 = sv * (a * xi[0] + b_ * xi[1])
    return (x + (1 - e) / g * v + jnp.sqrt(2 / g) * (z1 - z2), e * v + jnp.sqrt(2 * g) * z2)


def _kick(tv, phi_, S, U, V, s, h, x, v, idx, kc=None):
    xi = to_xi(x, U, V, s)
    Kb = kc[idx] if kc is not None else phi_of(tv, phi_, X[idx])
    gP = LIK.grad(fwd_F(Kb, xi, S), obs_w(Kb, obs_rows(tv, idx))[0])
    return v - h * pull(xi + scale_g * bwd_xi(Kb, gP, S), U, V, s)


def sms_sweep(tv, phi_, S, U, V, s, hg, x, v, key, sg, contrib=None, acc=None, every=1, kc=None, pkey=None):
    """One SMS-UBU sweep (2 n_m kicks over a random batch partition and its reverse). With `contrib`, every `every`-th post-kick state (and the
    end-of-sweep state) is fed to contrib(acc, xi). pkey (--shared_batches): the partition key shared by all chains (not vmapped)."""
    h, gam = hg[0], hg[1]
    HALF, FULL = _cst(h / 2, gam), _cst(h, gam)
    key, kp, k0, kf = jax.random.split(key, 4)
    idxs = jax.random.permutation(kp if pkey is None else pkey, N)[: n_m * N_B].reshape(n_m, N_B)
    idxs = jnp.concatenate([idxs, idxs[::-1]], axis=0)
    x, v = u_step(HALF, x, v, k0, sg)

    def sub(carry, inp):
        x, v, key, acc = carry
        i, idx = inp
        key, ku = jax.random.split(key)
        v = _kick(tv, phi_, S, U, V, s, h, x, v, idx, kc)
        x, v = u_step(FULL, x, v, ku, sg)
        if contrib is not None:
            acc = jax.lax.cond((i + 1) % every == 0, lambda a: contrib(a, to_xi(x, U, V, s)), lambda a: a, acc)
        return (x, v, key, acc), None
    (x, v, key, acc), _ = jax.lax.scan(sub, (x, v, key, acc), (jnp.arange(2 * n_m - 1), idxs[:-1]))
    v = _kick(tv, phi_, S, U, V, s, h, x, v, idxs[-1], kc)
    x, v = u_step(HALF, x, v, kf, sg)
    if contrib is not None and (2 * n_m) % every == 0:
        acc = contrib(acc, to_xi(x, U, V, s))
    return x, v, key, acc


def _bkey(keys):
    """--shared_batches: the partition key of a run_sweeps call, derived OUTSIDE the vmap over chains, else None."""
    return jax.random.fold_in(keys[0], 0x5B) if args.shared_batches else None


def run_sweeps(tv, phi_, S, U, V, s, hg, x, v, key, sg, n, contrib=None, acc=None, every=1, bkey=None):
    kc = feat_all(tv, phi_) if FEAT_CACHE else None                                       # (not vmapped over the chains: built once per call)

    def body(carry, i):
        x, v, key, acc = carry
        pk = None if bkey is None else jax.random.fold_in(bkey, i)
        return sms_sweep(tv, phi_, S, U, V, s, hg, x, v, key, sg, contrib, acc, every, kc, pk), None
    (x, v, key, acc), _ = jax.lax.scan(body, (x, v, key, acc), jnp.arange(n))
    return x, v, key, acc


def sweeps_all(tv, phi_, S, U, V, s, hg, xs, vs, keys, n, contrib=None, acc0=None, every=1):
    """run_sweeps over all chains (vmapped; one shared partition key per call)."""
    bk = _bkey(keys)
    if contrib is None:
        return jax.vmap(lambda x, v, k, sg: run_sweeps(tv, phi_, S, U, V, s, hg, x, v, k, sg, n, bkey=bk))(xs, vs, keys, SIGNS)
    return jax.vmap(lambda x, v, k, sg: run_sweeps(tv, phi_, S, U, V, s, hg, x, v, k, sg, n, contrib, acc0, every, bkey=bk))(xs, vs, keys, SIGNS)


N_STATES = N_CHAINS * args.collect * ((2 * n_m) // COLLECT_EVERY)                        # collected latent states per outer step


def pair_keys(key):
    ks = jax.random.split(key, N_CHAINS // 2)
    return jnp.concatenate([ks, ks], axis=0)


def paired_normal(key, shape):
    half = jax.random.normal(key, (shape[0] // 2,) + tuple(shape[1:]))
    return jnp.concatenate([half, -half], axis=0)


# ---------------- initialisation ----------------
tv0 = jnp.concatenate([jnp.full((D,), LOG_ELL0), jnp.asarray([math.log(args.var0), math.log(args.ell_m0)])] + ([jnp.asarray(TR_G0, jnp.float32)] if LEARN_TR else []))
tv = tv0 + args.init_sigma * jax.random.normal(jax.random.PRNGKey(args.init_seed), (1,) + tv0.shape)[0]   # jittered log (var, ell_m) (the full runner's draw)
tv = tv.at[:D].set(LOG_ELL0)
if LEARN_TR:
    tv = tv.at[I_TR:].set(jnp.asarray(TR_G0, jnp.float32))
LR, LR_ADAM = args.lr, args.muon_adam_lr
PRINT_EVERY = args.print_every if args.print_every > 0 else args.log_every
_heads = ["log-amplitude"] + (["log ell_y"] if ELLHEAD else []) + ([f"Gibbs log scales ({D})"] if GIBBS else []) + ([f"u-warp ({UW_J})"] if UW else [])
print(f"{DATASET}: N={N} D={D} test={N_TE} J={J} K={KM} Q={SPEC_C}x{SPEC_G}={Q} N_b={N_B} (x{n_m} batches{', shared by the chains' if args.shared_batches else ''}) "
      f"gradient batch {G_B} chains={N_CHAINS} burn/collect {args.burn}/{args.collect} matmul={args.matmul} Matern nu_x={NU_X} nu_m={NU_M} "
      f"{'GIBBS ' if GIBBS else ''}Nystrom, ell_x {'LEARNED, init' if args.learn_ell_x else 'FIXED at'} {ELL_X0:.4f}; "
      + ("encoder none (plain kernel, unit amplitude); " if NO_ENC else f"encoder {D}x{'x'.join(str(w) for w in ENC_WIDTHS)}x{N_OUT} pre-LN residual MLP "
      f"(heads: {', '.join(_heads)}){' + full-matrix bandwidth' if args.bw_full else ''}, N(0, {args.prior_var_w}) on the weights; ") +
      f"{'EARLY STOPPING on %d validation rows (%.1f%%), patience %d, running mean over %d blocks; ' % (N_VAL2, 100 * args.val_frac, args.patience, args.es_smooth) if ES else ''}"
      f"MUON lr {LR:g} (Adam {LR_ADAM:g}), cosine to {args.cosine_alpha:g} x over {args.b_steps} steps; {N_STATES} states/step", flush=True)


@eqx.filter_jit
def init_state(tv, phi_, key):
    """Preconditioner at xi = 0, step from the power iteration, antithetic chains around xi = 0, then --init_sweeps burn-in sweeps."""
    k0, k1, k2 = jax.random.split(key, 3)
    xi0 = jnp.zeros((J, NG))
    U, V, s = kron_factors(tv, phi_, xi0)
    lam = lam_probe(tv, phi_, xi0, U, V, s)
    hg = h_of_lam(lam)
    pc = from_xi(xi0, U, V, s)
    dx = 0.5 * jax.random.normal(k0, (N_CHAINS // 2, J, NG))
    v0 = jax.random.normal(k1, (N_CHAINS // 2, J, NG))
    xs, vs = jnp.concatenate([pc[None] + dx, pc[None] - dx], 0), jnp.concatenate([v0, -v0], 0)
    xs, vs, keys, _ = sweeps_all(tv, phi_, amp_of(tv)[0], U, V, s, hg, xs, vs, pair_keys(k2), args.init_sweeps)
    return U, V, s, hg, xs, vs, keys, lam


U_s, V_s, s_s, H_s, xs_c, vs_c, keys_c, _lam = init_state(tv, phi, jax.random.PRNGKey(7000 + args.init_seed))
print(f"[init] lambda_max={float(_lam):.3f} -> h={float(H_s[0]):.4f} gamma={float(H_s[1]):.2f}; {args.init_sweeps} burn-in sweeps ({time.time() - t0:.0f}s)", flush=True)

# ---------------- outer step: Muon (cosine schedule) on the chain-rule Fisher gradient ----------------
SCHED = optax.cosine_decay_schedule(LR, decay_steps=max(args.b_steps, 1), alpha=args.cosine_alpha)
SCHED_ADAM = optax.cosine_decay_schedule(LR_ADAM, decay_steps=max(args.b_steps, 1), alpha=args.cosine_alpha)
opt_tv = optax.adam(SCHED_ADAM)                                                           # kernel hypers + transform knots
opt_phi = optax.contrib.muon(SCHED, adam_learning_rate=SCHED_ADAM, weight_decay=args.muon_wd, beta=MUON_BETA)   # Muon on 2-d weights, Adam on the rest
st_tv, st_phi = opt_tv.init(tv), opt_phi.init(phi)


def prior_grads(g_tv, g_phi, tv, phi_):
    """+ prior gradients (weights, transform smoothness); frozen x length scales."""
    if args.prior_var_w > 0:
        g_phi = jax.tree.map(lambda g, x, pv: g + (x / pv if pv > 0 else 0.0), g_phi, phi_, PRIOR_MASK)
    if LEARN_TR:
        g_tv = g_tv + jax.grad(lambda t: 0.5 * jnp.sum(jnp.diff(t[I_TR:], 2) ** 2) / TR_SMOOTH_SD ** 2)(tv)
    return (g_tv if args.learn_ell_x else g_tv.at[:D].set(0.0)), g_phi


def _vjp_feats(tv, phi_, Xb, idx, Bb, ct):
    """Gradient wrt (tv, encoder) of <ct, (phi_of(Xb), amp_of(tv)[0], observation rows)>, as a sum of VJPs over row chunks (exact)."""
    def piece(Xc, ic, gKc, gBc):
        if LEARN_TR:
            _, f = jax.vjp(lambda tv2, phi2: (phi_of(tv2, phi2, Xc), obs_rows(tv2, ic)), tv, phi_)
            return f((gKc, gBc))
        _, f = jax.vjp(lambda tv2, phi2: phi_of(tv2, phi2, Xc), tv, phi_)
        return f(gKc)
    gK, gS, gB = ct
    g0 = (jax.vjp(lambda tv2: amp_of(tv2)[0], tv)[1](gS)[0], jax.tree.map(jnp.zeros_like, phi_))
    n, C = Xb.shape[0], args.vjp_chunk_rows
    if C <= 0 or n <= C:
        a, b = piece(Xb, idx, gK, gB)
        return g0[0] + a, b

    def body(acc, c):
        a, b = piece(*c)
        return (acc[0] + a, jax.tree.map(jnp.add, acc[1], b)), None
    nc = n // C; m = nc * C
    rs = lambda a: a[:m].reshape((nc, C) + a.shape[1:])  # noqa: E731
    (g_tv, g_phi), _ = jax.lax.scan(body, g0, (rs(Xb), rs(idx), rs(gK), rs(gB)))
    if m < n:
        a, b = piece(Xb[m:], idx[m:], gK[m:], gB[m:])
        g_tv, g_phi = g_tv + a, jax.tree.map(jnp.add, g_phi, b)
    return g_tv, g_phi


PCR = args.pred_chunk_rows > 0


def _pred_from_states(tv, phi_, S, xi_all, Bt, fn=None, m=None):
    """SUM over the stored latent states xi_all (n_states, J, NG) of the predictive rows of every validation / test row, row-chunked
    (fn(P, K_rows, B_rows) -> (rows, m) in place of pred_w when given)."""
    fn, m = (pred_w, M_PRED) if fn is None else (fn, m)
    n, C = X_test.shape[0], args.pred_chunk_rows
    nc = -(-n // C); pad = nc * C - n
    Xp = jnp.pad(X_test, ((0, pad), (0, 0)), mode="edge").reshape(nc, C, D)
    Bp = jnp.pad(Bt, ((0, pad), (0, 0)), mode="edge").reshape((nc, C) + Bt.shape[1:])

    def chunk(c):
        Kc = phi_of(tv, phi_, c[0])
        return jax.lax.scan(lambda a, xi: (a + fn(fwd_F(Kc, xi, S), Kc, c[1]), None), jnp.zeros((C, m)), xi_all)[0]
    return jax.lax.map(chunk, (Xp, Bp)).reshape(nc * C, m)[:n]


def _ref_rule(mult):
    """Node rows (NG, mult * Q) and log weights of the composite rule with mult x the cells."""
    u = ((np.arange(mult * SPEC_C)[:, None] + _t[None, :]) / (mult * SPEC_C)).reshape(-1)
    return (jnp.asarray(_trig_rows(u).T, jnp.float32),
            jnp.asarray(np.log(np.broadcast_to(_wt[None, :] / (mult * SPEC_C), (mult * SPEC_C, SPEC_G)).reshape(-1)), jnp.float32))


if args.quad_prod:
    _QR = [_ref_rule(4), _ref_rule(16)]


def quad_ref_w(P, K_rows, Bm):
    """(rows, 3): the density at the observation (in u, warp Jacobian included) normalised by the production rule and by the rules with
    4x and 16x the cells; the numerator is the same."""
    Bw, lj = obs_w(K_rows, Bm)
    a = jnp.sum(P * Bw[:, :NG], axis=-1) + lj
    lz = [LIK._nodes(P)[1]] + [jax.scipy.special.logsumexp(P @ E + L[None, :], axis=1) for E, L in _QR]
    return jnp.stack([jnp.exp(a - z) for z in lz], axis=1)


def grad_core(tv, phi_, xs, vs, keys, U, V, s, hg, pred):
    """Burn + collect sweeps at the current hyperparameters; chain-rule Fisher gradient of the total NLL wrt (tv, phi) from one random gradient
    batch per chain; the validation / test predictive when `pred`."""
    S, _ = amp_of(tv)
    xs, vs, keys, _ = sweeps_all(tv, phi_, S, U, V, s, hg, xs, vs, keys, args.burn)
    PFS = bool(pred) and PCR
    K_te = phi_of(tv, phi_, X_test) if (pred and not PFS) else None
    B_te = B_test_of(tv) if pred else None
    bk = _bkey(keys)

    def chain(x, v, k, sg):
        k, kb = jax.random.split(k)
        idx = jax.random.permutation(kb, N)[:G_B]
        Xb, Bb = X[idx], obs_rows(tv, idx)
        feb = (phi_of(tv, phi_, Xb), S, Bb)

        def nll_b(fe, xi):
            Bw, lj = obs_w(fe[0], fe[2])                                                   # u-warp: observation at v = w_x(u), - sum log w_x'(u)
            return scale_gb * (LIK.nll(fwd_F(fe[0], xi, fe[1]), Bw) - jnp.sum(lj))

        def contrib(acc, xi):
            l, gfe = jax.value_and_grad(nll_b)(feb, xi)
            if PFS:
                a2 = (acc[2][0].at[acc[2][1]].set(xi), acc[2][1] + 1)
            else:
                a2 = acc[2] + (pred_w(fwd_F(K_te, xi, S), K_te, B_te) if pred else jnp.zeros((1, M_PRED)))
            return (acc[0] + l, jax.tree.map(lambda a, b: a + b, acc[1], gfe), a2)
        acc0 = (jnp.zeros(()), jax.tree.map(jnp.zeros_like, feb),
                (jnp.zeros((N_STATES // N_CHAINS,) + x.shape), jnp.zeros((), jnp.int32)) if PFS else jnp.zeros((X_test.shape[0] if pred else 1, M_PRED)))
        x, v, k, acc = run_sweeps(tv, phi_, S, U, V, s, hg, x, v, k, sg, args.collect, contrib, acc0, COLLECT_EVERY, bkey=bk)
        g_tv_c, g_phi_c = _vjp_feats(tv, phi_, Xb, idx, Bb, acc[1])
        nll_c = acc[0]
        if LEARN_TR:                                                                      # + the Jacobian term -sum_b log F'(y_b), counted once per chain average
            _wj = N_STATES / N_CHAINS
            jac_v, jac_g = jax.value_and_grad(lambda tv2: -scale_gb * jac_batch(tv2, idx))(tv)
            g_tv_c = g_tv_c + _wj * jac_g; nll_c = nll_c + _wj * jac_v
        return x, v, k, (nll_c, (g_tv_c, g_phi_c), acc[2])
    xs, vs, keys, acc = jax.vmap(chain)(xs, vs, keys, SIGNS)
    e_nll = jnp.sum(acc[0]) / N_STATES
    g_tv, g_phi = jax.tree.map(lambda l: jnp.sum(l, axis=0) / N_STATES, acc[1])
    if PFS:
        w_test = _pred_from_states(tv, phi_, S, acc[2][0].reshape((-1,) + xs.shape[1:]), B_te) / N_STATES
    else:
        w_test = jnp.sum(acc[2], axis=0) / N_STATES
    return xs, vs, keys, e_nll, g_tv, g_phi, w_test


def refresh(tv, phi_, xs, vs, U, V, s, hg, key):
    """Rebuild the preconditioner at the chain mean, re-express the chains (xi unchanged), re-probe h; velocities rotated into the new eigenbasis
    (an orthogonal map: they keep their N(0, I) law) or resampled; NaN guard keeps the old."""
    xis = jax.vmap(lambda x_: to_xi(x_, U, V, s))(xs)
    xi_bar = jnp.mean(xis, axis=0)
    Un, Vn, sn = kron_factors(tv, phi_, xi_bar)
    hn = h_of_lam(lam_probe(tv, phi_, xi_bar, Un, Vn, sn))
    xn = jax.vmap(lambda b_: from_xi(b_, Un, Vn, sn))(xis)
    vn = jax.vmap(lambda v_: Un.T @ ((U @ v_) @ V.T) @ Vn)(vs) if args.refresh_velocity == "rotate" else paired_normal(key, xs.shape)
    ok = jnp.all(jnp.isfinite(Un)) & jnp.all(jnp.isfinite(Vn)) & jnp.all(jnp.isfinite(sn)) & jnp.all(jnp.isfinite(xn)) & jnp.all(jnp.isfinite(hn))
    pick = lambda a, b: jnp.where(ok, a, b)  # noqa: E731
    return pick(Un, U), pick(Vn, V), pick(sn, s), pick(hn, hg), pick(xn, xs), pick(vn, vs)


def outer_step(carry, step, pred):
    """One outer step: refresh (on schedule), sweeps + gradient, Muon / Adam update, NaN guard (roll back + halve h)."""
    tv, phi_, st_tv, st_phi, xs, vs, keys, U, V, s, hg, lrm = carry                        # lrm: learning-rate multiplier
    do_ref = (step > 0) & (step % args.refresh_every == 0)
    if args.refresh_early_every > 0:
        do_ref = do_ref | ((step > 0) & (step < args.refresh_early_until) & (step % args.refresh_early_every == 0))
    _kref = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(555), step), keys[0, 1].astype(jnp.uint32))
    U, V, s, hg, xs, vs = jax.lax.cond(do_ref, lambda: refresh(tv, phi_, xs, vs, U, V, s, hg, _kref), lambda: (U, V, s, hg, xs, vs))
    prev = (tv, phi_, st_tv, st_phi, xs, vs, keys)
    xs, vs, keys, e_nll, g_tv, g_phi, w_test = grad_core(tv, phi_, xs, vs, keys, U, V, s, hg, pred)
    g_tv, g_phi = prior_grads(g_tv, g_phi, tv, phi_)
    u_tv, st_tv = opt_tv.update(g_tv, st_tv, tv)
    tv = optax.apply_updates(tv, u_tv * lrm)
    u_phi, st_phi = opt_phi.update(g_phi, st_phi, phi_)
    phi_ = optax.apply_updates(phi_, jax.tree.map(lambda u: u * lrm, u_phi))
    ok = jnp.isfinite(e_nll) & jnp.all(jnp.isfinite(tv)) & jnp.all(jnp.isfinite(xs)) & jnp.all(jnp.asarray([jnp.all(jnp.isfinite(l)) for l in jax.tree.leaves(phi_)]))
    tv, phi_, st_tv, st_phi, xs, vs, keys = jax.tree.map(lambda a, b: jnp.where(ok, a, b), (tv, phi_, st_tv, st_phi, xs, vs, keys), prev)
    hg = jnp.where(ok, hg, hg.at[0].multiply(0.5))
    return (tv, phi_, st_tv, st_phi, xs, vs, keys, U, V, s, hg, lrm), (e_nll, jnp.where(ok, w_test, jnp.nan))


def _block(state, step0, n_plain):
    """n_plain steps without the predictive, then one step with it (the logged step)."""
    if n_plain > 0:
        state, (e_all, _) = jax.lax.scan(lambda c, i: outer_step(c, step0 + i, False), state, jnp.arange(n_plain))
    else:
        e_all = jnp.zeros((0,))
    state, (e_last, w_test) = outer_step(state, step0 + n_plain, True)
    return state, jnp.concatenate([e_all, e_last[None]]), w_test


def _nll_y(w, tv_, sl):
    return -jnp.mean(jnp.log(jnp.clip(w[sl, Q] * jnp.exp(ld_test_of(tv_)[sl]), jnp.finfo(jnp.float32).tiny, jnp.inf)))


def _log_block(state, step_end, e_all, w_test):
    """One log line per block and the trajectory row [step, E[NLL] (total), test NLL, val NLL]. train_nll = the block-mean stochastic objective per row
    in y units (with the transform's Jacobian: in the objective for a learnable transform, the constant JAC_FIXED for a fixed one)."""
    tv_, phi_, hg_ = state[0], state[1], state[10]
    e_tot = jnp.mean(e_all) + JAC_FIXED
    tnll = _nll_y(w_test, tv_, slice(N_VAL2, None))
    vnll = _nll_y(w_test, tv_, slice(0, N_VAL2)) if ES else jnp.nan
    if GIBBS:
        _Eg = jax.vmap(eqx.combine(phi_, enc_static))(X[:4096])
        _lgl = args.gibbs_bound * jnp.tanh(_Eg[:, GB_IDX:GB_IDX + D] / args.gibbs_bound)
    if args.bw_full:
        _bsv = jnp.exp(phi_.log_s[0]) * jnp.linalg.svd(jnp.eye(D) + phi_.B.reshape(D, D), compute_uv=False)

    def _pr():
        if GIBBS:
            jax.debug.print("  step {s:4d}  [gibbs] log length-scale multipliers: pooled 5%/50%/95% {a:+.3f}/{m:+.3f}/{z:+.3f}, max per-coordinate sd {sd:.3f}",
                            s=step_end, a=jnp.quantile(_lgl, 0.05), m=jnp.median(_lgl), z=jnp.quantile(_lgl, 0.95), sd=jnp.max(jnp.std(_lgl, axis=0)))
        if args.bw_full:
            jax.debug.print("  step {s:4d}  [bandwidth] exp(s) {g:.4f}  singular values of exp(s)(I+B): max {a:.3f} median {m:.3f} min {z:.3f}",
                            s=step_end, g=jnp.exp(phi_.log_s[0]), a=jnp.max(_bsv), m=jnp.median(_bsv), z=jnp.min(_bsv))
        jax.debug.print("  step {s:4d}  test_nll={t:.4f}" + ("  val_nll={vn:.4f}" if ES else "") + "  train_nll={e:.4f}  ell_m={lm:.4f}  var={v:.3f}" + ("  ell_x med={lx:.3f}" if args.learn_ell_x else "")
                        + "  h={h:.4f}  lr_x={m:.3f}", s=step_end, t=tnll, e=e_tot / N, lm=jnp.exp(tv_[I_LM]), v=jnp.exp(tv_[I_V]), h=hg_[0], m=state[11],
                        **({"vn": vnll} if ES else {}), **({"lx": jnp.median(jnp.exp(tv_[:D]))} if args.learn_ell_x else {}))
    jax.lax.cond(jnp.asarray(step_end) % PRINT_EVERY == 0, _pr, lambda: None)
    return jnp.stack([jnp.asarray(step_end, jnp.float32), e_tot, tnll, vnll])


def train_phase(n_steps):
    """n_steps outer steps in jitted blocks of --log_every (plus a remainder block). Returns (state, trajectory rows).
    ROLLBACK: a block whose last step or streamed test NLL is non-finite is discarded and the state from the start of the previous block restored
    with the outer rate halved until the next clean block. EARLY STOPPING (--val_frac > 0): block by block on the host; the best running-mean
    validation state is kept; a finite blow-up by more than --div_tol restores it with FRESH sampler keys (the rate is halved only if it diverges
    again before a new best); it is restored after --patience steps without improvement or at --b_steps."""
    n_blk, rem = n_steps // args.log_every, n_steps % args.log_every

    def guarded(c, step0, n_plain, step_end, base):
        st, st_p = c                                                                      # (current, state at the start of the previous block)
        st_n, e_all, w_test = _block(st, step0, n_plain)
        row = _log_block(st_n, step_end, e_all, w_test)
        okb = jnp.isfinite(e_all[-1]) & jnp.isfinite(row[2]) & jnp.all(jnp.isfinite(st_n[0]))
        st_good = st_n[:11] + (base,)                                                     # clean block: rate multiplier back to the base
        st_fail = st_p[:11] + (st_p[11] * 0.5,)                                           # failure: two blocks back, rate halved
        pick = lambda a, b: jax.tree.map(lambda x, y: jnp.where(okb, x, y), a, b)  # noqa: E731
        jax.lax.cond(okb, lambda: None, lambda: jax.debug.print("  [rollback] non-finite block ending at step {s}: state restored from two blocks back, outer lr x {m:.3f}",
                                                               s=step_end, m=st_fail[11]))
        return (pick(st_good, st_fail), pick(st, st_fail)), row

    def body(c, b, base):
        return guarded(c, b * args.log_every, args.log_every - 1, (b + 1) * args.log_every, base)

    state = (tv, phi, st_tv, st_phi, xs_c, vs_c, keys_c, U_s, V_s, s_s, H_s, jnp.asarray(1.0, jnp.float32))
    run_block = eqx.filter_jit(body)
    if not ES:
        @eqx.filter_jit
        def run(state):
            (state, _), traj = jax.lax.scan(lambda c, b: body(c, b, jnp.asarray(1.0, jnp.float32)), (state, state), jnp.arange(n_blk))
            if rem:
                (state, _), row = guarded((state, state), n_blk * args.log_every, rem - 1, n_steps, jnp.asarray(1.0, jnp.float32))
                traj = jnp.concatenate([traj, row[None]], axis=0)
            return state, traj
        state, traj = run(state)
        return state, np.asarray(traj, np.float64).tolist()
    c, traj, best, since, stopped = (state, state), [], (float("inf"), None, None, float("inf")), 0, False
    vals, trs, n_div, retried, base_lrm = [], [], 0, False, 1.0
    for b in range(n_blk):
        c, row = run_block(c, jnp.asarray(b, jnp.int32), jnp.asarray(base_lrm, jnp.float32))
        row = np.asarray(row, np.float64).tolist(); traj.append(row)
        v, tr = row[3], row[1] / N
        if np.isfinite(v) and np.isfinite(tr):
            vals.append(v); trs.append(tr)
            v_sm, tr_sm = float(np.mean(vals[-args.es_smooth:])), float(np.mean(trs[-args.es_smooth:]))
            if best[1] is not None and (v > best[0] + args.div_tol or tr > best[3] + args.div_tol):   # finite blow-up: DIVERGENCE
                n_div += 1
                if retried:
                    base_lrm *= 0.5
                print(f"  [divergence] step {int(row[0])}: val_nll {v:+.4f} / train_nll {tr:+.4f} vs best smoothed {best[0]:+.4f} / {best[3]:+.4f} (tol {args.div_tol}): "
                      f"best state (step {int(best[2][0])}) restored with FRESH sampler keys, outer rate x {base_lrm:.4f}"
                      + (" (halved: second divergence without a new best)" if retried else ""), flush=True)
                _k = c[0][6]
                st_r = best[1][:6] + (jax.vmap(lambda k_: jax.random.fold_in(k_, n_div))(_k),) + best[1][7:11] + (jnp.asarray(base_lrm, jnp.float32),)
                c = (st_r, st_r); vals, trs = vals[:-1], trs[:-1]
                retried = True
                since += args.log_every
            elif v_sm < best[0]:
                best, since, retried = (v_sm, c[0], row, tr_sm), 0, False
            else:
                since += args.log_every
        else:
            since += args.log_every                                                       # non-finite block: already rolled back inside the block
        if since >= args.patience:
            stopped = True
            print(f"[early stop] no validation improvement for {since} steps (patience {args.patience}): stopping at step {int(row[0])}; "
                  f"best smoothed val_nll {best[0]:.4f} at step {int(best[2][0])} (streamed test_nll there {best[2][2]:.4f}) restored", flush=True)
            break
    if best[1] is None:
        raise SystemExit("[early stop] no block had a finite validation NLL: nothing to restore")
    if not stopped:
        print(f"[early stop] reached the maximum of {n_steps} steps; best smoothed val_nll {best[0]:.4f} at step {int(best[2][0])} (streamed test_nll there {best[2][2]:.4f}) restored", flush=True)
    if n_div:
        print(f"[early stop] {n_div} finite divergence(s); outer rate multiplier at the end {base_lrm:.4f}", flush=True)
    ES_INFO.update({"stopped_at": int(traj[-1][0]), "best_step": int(best[2][0]), "best_val_nll_smoothed": best[0], "best_test_nll_streamed": best[2][2],
                    "n_divergences": n_div, "lr_mult_end": base_lrm})
    return best[1], traj


ES_INFO = {}
record = {"runner": "spectral_runner_nystrom", "dataset": DATASET, "N": N, "D": D, "n_test": N_TE, "J": J, "K": KM, "Q": [SPEC_C, SPEC_G], "nu_x": NU_X, "nu_m": NU_M,
          "gibbs": GIBBS, "elly_head": ELLHEAD, "bw_full": args.bw_full, "u_warp": UW_J, "chains": N_CHAINS, "n_batches": n_m, "batch_rows": N_B,
          "shared_batches": args.shared_batches, "grad_batch_rows": G_B, "burn_collect": [args.burn, args.collect], "collect_every": COLLECT_EVERY,
          "refresh": {"every": args.refresh_every, "early_every": args.refresh_early_every, "early_until": args.refresh_early_until, "velocity": args.refresh_velocity},
          "optimiser": "muon_cosine", "lr": LR, "muon_adam_lr": LR_ADAM, "cosine_alpha": args.cosine_alpha, "muon_wd": args.muon_wd, "b_steps": args.b_steps,
          "encoder": None if NO_ENC else {"widths": list(ENC_WIDTHS), "act": args.enc_act, "prior_var_w": args.prior_var_w, "seed": args.enc_seed},
          "ell_x0": ELL_X0, "learn_ell_x": args.learn_ell_x,
          "transform": {"learnable": LEARN_TR, "kde_factor": args.kde_factor, "y_lower_bound": args.y_lower_bound, **({"knots": args.tr_knots, "smooth_sd": TR_SMOOTH_SD} if LEARN_TR else {})},
          "matmul": args.matmul, "zero_field": args.zero_field, "n_train_max": args.n_train_max, "trajectory": [],
          "early_stop": ({"val_frac": args.val_frac, "n_val": N_VAL2, "patience": args.patience, "seed": args.es_seed, "smooth": args.es_smooth, "div_tol": args.div_tol} if ES else None)}
t_train = time.time()
if args.b_steps > 0:
    _state, record["trajectory"] = train_phase(args.b_steps)
    tv, phi, st_tv, st_phi, xs_c, vs_c, keys_c, U_s, V_s, s_s, H_s = _state[:11]
print(f"training (Muon, cosine, {args.b_steps} steps{' max' if ES else ''}): {time.time() - t_train:.0f}s", flush=True)

# ---------------- scoring: continue the training chains, average the predictive over the stored states ----------------
EVAL_BURN = max(args.eval_sweeps // 4, 1)
N_EVAL_STATES = N_CHAINS * (args.eval_sweeps - EVAL_BURN) * ((2 * n_m) // COLLECT_EVERY)


@eqx.filter_jit
def score_weights(tv, phi_, xs, vs, keys, U, V, s, hg, n_sw=None, fn=None, m=None):
    """Posterior-mean predictive rows (n_val + n_test, Q + 2) over n_sw scoring sweeps (default --eval_sweeps, first quarter burn-in)."""
    n_sw = n_sw or args.eval_sweeps; e_burn = max(n_sw // 4, 1); n_st = N_CHAINS * (n_sw - e_burn) * ((2 * n_m) // COLLECT_EVERY)
    S, _ = amp_of(tv)
    B_te = B_test_of(tv)
    xs, vs, keys, _ = sweeps_all(tv, phi_, S, U, V, s, hg, xs, vs, keys, e_burn)
    if PCR:
        # stored states in blocks of at most --eval_sweeps - burn-in sweeps (the chains continue across blocks), so that the state memory does not
        # grow with n_sw; one block at the default budget
        n_col = n_sw - e_burn; bs = min(n_col, args.eval_sweeps - EVAL_BURN); nb, rem = divmod(n_col, bs)

        def block(c, n):
            xs, vs, keys, w = c
            xs, vs, keys, acc = sweeps_all(tv, phi_, S, U, V, s, hg, xs, vs, keys, n, lambda a, xi: (a[0].at[a[1]].set(xi), a[1] + 1),
                                           (jnp.zeros((n * ((2 * n_m) // COLLECT_EVERY),) + xs.shape[1:]), jnp.zeros((), jnp.int32)), COLLECT_EVERY)
            return xs, vs, keys, w + _pred_from_states(tv, phi_, S, acc[0].reshape((-1,) + xs.shape[1:]), B_te, fn, m)
        c = (xs, vs, keys, jnp.zeros((X_test.shape[0], M_PRED if fn is None else m)))
        c = jax.lax.scan(lambda c, _: (block(c, bs), None), c, None, length=nb)[0]
        if rem:
            c = block(c, rem)
        return c[3] / n_st
    K_te = phi_of(tv, phi_, X_test)
    _, _, _, acc = sweeps_all(tv, phi_, S, U, V, s, hg, xs, vs, keys, n_sw - e_burn, lambda a, xi: a + pred_w(fwd_F(K_te, xi, S), K_te, B_te),
                              jnp.zeros((X_test.shape[0], M_PRED)), COLLECT_EVERY)
    return jnp.sum(acc, axis=0) / n_st


def _tr_jnp(tr):
    """(inverse transform u -> y, log dT/dy at y) of a host transform as float32 jnp closures (the same interpolants)."""
    if isinstance(tr, GridTransform):
        fu, fy, fl = (jnp.asarray(a, jnp.float32) for a in (tr.fine_u, tr.fine_y, tr.fine_ld))
        return (lambda u: jnp.interp(jnp.clip(u, tr.eps, 1.0 - tr.eps), fu, fy)), (lambda y: jnp.interp(y, fy, fl))
    gu, gy, gd = (jnp.asarray(a, jnp.float32) for a in (tr.grid_u, tr.grid_y, tr.grid_density))
    return (lambda u: jnp.interp(jnp.clip(u, tr.eps, 1.0 - tr.eps), gu, gy)), (lambda y: jnp.log(jnp.maximum(jnp.interp(y, gy, gd), 1e-37)))


_interp_rows = jax.vmap(jnp.interp, in_axes=(0, 0, 0))
_interp_xs = jax.vmap(jnp.interp, in_axes=(None, 0, 0))


ROWS = {}                                                                                 # per-test-row scores (--save_rows)


def score_gpu(w, tr, c, n_fine=4097, chunk=8192):
    """Test metrics on the default JAX device (float32, row chunks): NLL and PIT exact from the predictive columns; per-row node positions in y
    (through the u-warp when c is given), RMSE of the mean, quantile-form CRPS on 2001 levels, CDE loss, photo-z median."""
    w = np.asarray(w, np.float64)
    pu, du_n, cdf_n = w[:, :Q], w[:, Q], w[:, Q + 1]
    pu = pu / (pu @ SPEC_W)[:, None]
    n = len(w)
    pc = pu.reshape(n, SPEC_C, SPEC_G)
    mass = np.sum(pc * SPEC_W.reshape(1, SPEC_C, SPEC_G), axis=-1)
    Fst = np.concatenate([np.zeros((n, 1)), np.cumsum(mass, axis=1)[:, :-1]], axis=1)
    F_nodes = (Fst[:, :, None] + np.einsum("gh,nch->ncg", SPEC_A_NODE, pc) / SPEC_C).reshape(n, -1)
    dens_y = du_n * np.exp(tr.log_deriv(y_te))
    ROWS.update(logp=np.log(np.clip(dens_y, 1e-300, None)), pit=np.clip(cdf_n, 0.0, 1.0))
    nll = float(-np.mean(np.log(np.clip(dens_y, 1e-300, None))))
    inv_T, ld_T = _tr_jnp(tr)
    uf = jnp.linspace(0.0, 1.0, n_fine)
    tau = jnp.asarray(np.linspace(1e-4, 1.0 - 1e-4, 2001), jnp.float32)
    su, sw = jnp.asarray(SPEC_U, jnp.float32), jnp.asarray(SPEC_W, jnp.float32)
    uext = jnp.concatenate([jnp.zeros(1), su, jnp.ones(1)])
    cw = np.zeros((n, 1)) if c is None else c

    @jax.jit
    def chunk_fn(pu_c, Fn_c, c_c, y_c, d_c):
        m = pu_c.shape[0]
        ufm = jnp.broadcast_to(uf, (m, n_fine))
        if c is None:                                                                     # no u-warp: v = u
            Wf, u_q, lw_q = ufm, jnp.broadcast_to(su, (m, Q)), jnp.zeros((m, Q))
        else:
            Wf = uw_eval_grid(c_c, ufm)[0].at[:, 0].set(0.0).at[:, -1].set(1.0)          # v = w_i(u) on the fine u grid
            u_q = _interp_xs(su, Wf, ufm)                                                 # node positions in u
            lw_q = uw_eval_grid(c_c, u_q)[1]
        y_q = inv_T(u_q)
        mean_y = jnp.sum(pu_c * sw * y_q, axis=1)
        cde_r = jnp.sum(pu_c ** 2 * sw * jnp.exp(ld_T(y_q) + lw_q), axis=1) - 2.0 * d_c
        Fe = jax.lax.cummax(jnp.concatenate([jnp.zeros((m, 1)), jnp.clip(Fn_c, 0.0, 1.0), jnp.ones((m, 1))], axis=1), axis=1)
        H = _interp_xs(tau, Fe / Fe[:, -1:], jnp.broadcast_to(uext, Fe.shape))            # v at the levels
        q = inv_T(_interp_rows(H, Wf, ufm))                                               # v -> u -> y
        crps_r = 2.0 * jnp.trapezoid(((y_c[:, None] < q).astype(jnp.float32) - tau[None, :]) * (q - y_c[:, None]), tau, axis=1)
        v_med = _interp_rows(jnp.full((m, 1), 0.5), Fn_c, jnp.broadcast_to(su, Fn_c.shape))[:, 0]
        med_y = inv_T(_interp_rows(v_med[:, None], Wf, ufm)[:, 0])
        return mean_y, cde_r, crps_r, med_y, jnp.exp(lw_q)

    nc = -(-n // chunk); pad = nc * chunk - n
    padr = lambda a: np.concatenate([a, np.repeat(a[-1:], pad, axis=0)]) if pad else a  # noqa: E731
    ins = [padr(np.asarray(a, np.float32)) for a in (pu, F_nodes, cw, y_te, dens_y)]
    outs = [chunk_fn(*(jnp.asarray(a[i * chunk:(i + 1) * chunk]) for a in ins)) for i in range(nc)]
    mean_y, cde_r, crps_r, med_y, slope = (np.concatenate([np.asarray(o[k], np.float64) for o in outs])[:n] for k in range(5))
    ROWS.update(crps=crps_r, cde=cde_r, mean=mean_y, median=med_y)
    pz = photoz_trio(med_y, y_te)
    ks = float(kstest(np.clip(cdf_n, 0.0, 1.0), "uniform").statistic)
    if c is not None:
        print(f"[u-warp] test rows: |c| rms per coefficient {np.round(np.sqrt(np.mean(c ** 2, 0)), 3).tolist()}; stretch w'(u) at the nodes: row-max median "
              f"{np.median(slope.max(1)):.3f} (90% {np.quantile(slope.max(1), 0.9):.3f}), row-min median {np.median(slope.min(1)):.3f} (10% {np.quantile(slope.min(1), 0.1):.3f})", flush=True)
    out = {"nll": nll, "rmse": float(np.sqrt(np.mean((mean_y - y_te) ** 2))), "crps": float(np.mean(crps_r)), "cde": float(np.mean(cde_r)), "pit_ks": ks, **pz}
    print(f"{'early-stopped point' if ES else 'final point':22s} nll={out['nll']:+.6f}  rmse={out['rmse']:.6f}  crps={out['crps']:.6f}  cde={out['cde']:+.5f}  pit_ks={ks:.4f}  "
          f"photo-z[dz/(1+y), median]: bias={pz['pz_bias']:+.5f} nmad={pz['pz_nmad']:.5f} outlier(>0.15)={pz['pz_outlier']:.4f}  [gauss {SPEC_C}x{SPEC_G}"
          f"{', per-row u-warp J=%d' % UW_J if c is not None else ''}, {jax.default_backend()} fp32]", flush=True)
    return out, mean_y, med_y


def enc_outputs(phi_, Xa, chunk=8192):
    """Encoder outputs of the rows Xa (host, chunked)."""
    enc = eqx.combine(phi_, enc_static)
    f = jax.jit(jax.vmap(enc))
    return np.concatenate([np.asarray(f(Xa[s0:s0 + chunk])) for s0 in range(0, Xa.shape[0], chunk)], axis=0)


t_sc = time.time()
w_test = np.asarray(score_weights(tv, phi, xs_c, vs_c, keys_c, U_s, V_s, s_s, H_s))[N_VAL2:]   # validation rows dropped
print(f"[score] {args.eval_sweeps} sweeps continued from the training chains ({EVAL_BURN} burn-in), {N_EVAL_STATES} states", flush=True)
TR_FINAL = transform_of(np.asarray(tv))
E_te = enc_outputs(phi, X_test[N_VAL2:])
UW_C = np.asarray(uw_coef(jnp.asarray(E_te[:, UW_IDX:UW_IDX + UW_J])), np.float64) if UW else None
record["test"], _mean_y, _med_y = score_gpu(w_test, TR_FINAL, UW_C)
_ref = ES_INFO.get("best_test_nll_streamed", record["trajectory"][-1][2] if record["trajectory"] else None)
if _ref is not None and abs(record["test"]["nll"] - _ref) > 0.01:
    print(f"[WARNING] scored test NLL {record['test']['nll']:.4f} differs from the streamed value {_ref:.4f} by more than 0.01", flush=True)
record["hyper"] = {"ell_m": float(jnp.exp(tv[I_LM])), "variance": float(jnp.exp(tv[I_V])), "ell_x": np.exp(np.asarray(tv[:D], np.float64)).tolist(),
                   "h": float(H_s[0]), "gamma": float(H_s[1]),
                   **({"transform": {"knots": TR_YG.tolist(), "log_dens": np.asarray(tv[I_TR:], np.float64).tolist(), "log_dens_init": TR_G0.tolist()}} if LEARN_TR else {})}
if NO_ENC:
    print(f"[kernel] ell_x {np.round(record['hyper']['ell_x'], 4).tolist()}  ell_m {record['hyper']['ell_m']:.4f}  var {record['hyper']['variance']:.3f}", flush=True)
else:
    eqx.tree_serialise_leaves(OUT.replace(".json", "_encoder.eqx"), eqx.combine(phi, enc_static))
    _E = enc_outputs(phi, X[:200000])
    _Xn = np.asarray(X[:200000])
    record["hyper"]["warp_rms_ratio"] = float(np.sqrt(np.mean((_E[:, :D] - _Xn) ** 2)) / np.sqrt(np.mean(_Xn ** 2)))
    print(f"[encoder] rms(e(x) - x) / rms(x) = {record['hyper']['warp_rms_ratio']:.4f}; saved {os.path.basename(OUT).replace('.json', '_encoder.eqx')}", flush=True)
    _la = np.clip(_E[:, AMP_IDX], -6.0, 6.0)
    print(f"[amplitude] log sigma(x) over the training rows: mean {_la.mean():+.3f} sd {_la.std():.3f} 5%/95% {np.quantile(_la, 0.05):+.3f}/{np.quantile(_la, 0.95):+.3f}", flush=True)
if ELLHEAD:
    _lc = np.clip(_E[:, ELLH_IDX], -3.0, 3.0)
    print(f"[ell_y head] log ell_y multiplier over the training rows: mean {_lc.mean():+.3f} sd {_lc.std():.3f} 5%/95% {np.quantile(_lc, 0.05):+.3f}/{np.quantile(_lc, 0.95):+.3f}", flush=True)
if GIBBS:
    _lg = args.gibbs_bound * np.tanh(_E[:, GB_IDX:GB_IDX + D] / args.gibbs_bound)
    record["hyper"]["gibbs_sd"] = np.round(_lg.std(0), 4).tolist()
    print(f"[gibbs] local log length-scale multipliers over the training rows: per-coordinate sd {record['hyper']['gibbs_sd']}; pooled 5%/50%/95% "
          f"{np.round(np.quantile(_lg, [0.05, 0.5, 0.95]), 3).tolist()}", flush=True)
if args.bw_full:
    _sv = float(np.exp(np.asarray(phi.log_s)[0])) * np.linalg.svd(np.eye(D) + np.asarray(phi.B).reshape(D, D), compute_uv=False)
    record["hyper"]["bandwidth_sv"] = np.round(_sv, 4).tolist()
    print(f"[bandwidth] global scale exp(s) = {float(np.exp(np.asarray(phi.log_s)[0])):.4f}; singular values of exp(s)(I + B): {np.round(_sv, 3).tolist()} "
          f"(effective ell_x per direction = {ELL_X0:.3f} / sv)", flush=True)
if LEARN_TR:
    _g = np.asarray(tv[I_TR:], np.float64); _dg = _g - TR_G0
    print(f"[transform] learned log-density vs KDE init: rms change {np.sqrt(np.mean(_dg ** 2)):.3f}, max |change| {np.abs(_dg).max():.3f} at y={TR_YG[np.argmax(np.abs(_dg))]:.3f}", flush=True)
if args.eval_budgets:
    # Production-budget check: the test predictive re-scored at several sweep budgets from the trained chains, twice per budget with independent
    # continuations (chain keys folded), so that the change with the budget can be compared with the replicate (Monte Carlo) spread.
    _lt = np.asarray(TR_FINAL.log_deriv(y_te), np.float64); _bud = {}
    for _b in [int(b) for b in args.eval_budgets.split(",")]:
        for _r in range(2):
            _k = keys_c if _r == 0 else jax.vmap(lambda k: jax.random.fold_in(k, 1000 + _b))(keys_c)
            _w = np.asarray(score_weights(tv, phi, xs_c, vs_c, _k, U_s, V_s, s_s, H_s, _b), np.float64)[N_VAL2:]
            _pu = _w[:, :Q] / (_w[:, :Q] @ SPEC_W)[:, None]
            _bud[(_b, _r)] = (np.log(np.clip(_w[:, Q], 1e-300, None)) + _lt, np.clip(_w[:, Q + 1], 0.0, 1.0), _pu)
    _bmax = max(b for b, _ in _bud); _ref = _bud[(_bmax, 0)]; record["eval_budgets"] = {}
    for (_b, _r), (_lp, _pit, _pu) in sorted(_bud.items()):
        _tv = 0.5 * np.sum(np.abs(_pu - _ref[2]) * SPEC_W, axis=1)
        _o = {"sweeps": _b, "replicate": _r, "nll": float(-np.mean(_lp)), "pit_ks": float(kstest(_pit, "uniform").statistic),
              "mean_abs_dlogp_vs_ref": float(np.mean(np.abs(_lp - _ref[0]))), "q99_abs_dlogp_vs_ref": float(np.quantile(np.abs(_lp - _ref[0]), 0.99)),
              "max_abs_dlogp_vs_ref": float(np.max(np.abs(_lp - _ref[0]))), "mean_tv_vs_ref": float(np.mean(_tv)), "max_tv_vs_ref": float(np.max(_tv))}
        record["eval_budgets"][f"{_b}_{_r}"] = _o
        print(f"[budget] {_b:4d} sweeps (rep {_r}): test NLL {_o['nll']:+.5f}  PIT-KS {_o['pit_ks']:.4f}  vs {_bmax} sweeps rep 0: |d log p| mean "
              f"{_o['mean_abs_dlogp_vs_ref']:.5f} q99 {_o['q99_abs_dlogp_vs_ref']:.4f} max {_o['max_abs_dlogp_vs_ref']:.4f}; TV of node densities mean "
              f"{_o['mean_tv_vs_ref']:.5f} max {_o['max_tv_vs_ref']:.4f}", flush=True)
if args.quad_audit:
    # Fixed-state quadrature audit: at posterior states from 2 further sweeps of the trained chains, per test row, the log-normaliser with the
    # production rule (SPEC_C cells x SPEC_G nodes) against 4x the cells, and the relative error of its gradient wrt the coefficient row P_n;
    # stratified by the learned per-object ell_y damping. Also the latent-field magnitude ||P_n|| (mean over states) on test and training rows.
    _nau = 2; _nst = N_CHAINS * _nau * ((2 * n_m) // COLLECT_EVERY)

    @eqx.filter_jit
    def _collect(tv, phi_, xs, vs, keys, U, V, s, hg):
        S, _ = amp_of(tv)
        _, _, _, acc = sweeps_all(tv, phi_, S, U, V, s, hg, xs, vs, keys, _nau, lambda a, xi: (a[0].at[a[1]].set(xi), a[1] + 1),
                                  (jnp.zeros((_nst // N_CHAINS,) + xs.shape[1:]), jnp.zeros((), jnp.int32)), COLLECT_EVERY)
        return acc[0].reshape((-1,) + xs.shape[1:])
    _xis = _collect(tv, phi, xs_c, vs_c, keys_c, U_s, V_s, s_s, H_s)[:16]
    _S, _ = amp_of(tv)
    _uR = ((np.arange(4 * SPEC_C)[:, None] + _t[None, :]) / (4 * SPEC_C)).reshape(-1)
    _EQR = jnp.asarray(_trig_rows(_uR).T, jnp.float32); _LWR = jnp.asarray(np.log(np.broadcast_to(_wt[None, :] / (4 * SPEC_C), (4 * SPEC_C, SPEC_G)).reshape(-1)), jnp.float32)

    @jax.jit
    def _audit_chunk(Kc, xis):
        def one(xi):
            P = fwd_F(Kc, xi, _S)
            _, lz, pn = LIK._nodes(P)
            Fr = P @ _EQR + _LWR[None, :]; mx = jnp.max(Fr, axis=1, keepdims=True); er = jnp.exp(Fr - mx); Sr = jnp.sum(er, axis=1, keepdims=True)
            lzr = mx[:, 0] + jnp.log(Sr[:, 0]); gq = pn @ SPEC_EQ.T; gr = (er / Sr) @ _EQR.T
            return lz - lzr, jnp.linalg.norm(gq - gr, axis=1) / jnp.maximum(jnp.linalg.norm(gr, axis=1), 1e-30), jnp.linalg.norm(P, axis=1)
        return jax.lax.map(one, xis)

    def _audit_rows(Xa):
        outs = []
        for i in range(0, Xa.shape[0], 8192):
            Kc = phi_of(tv, phi, jnp.asarray(Xa[i:i + 8192]))
            outs.append([np.asarray(o) for o in _audit_chunk(Kc, _xis)])
        return [np.concatenate([o[k] for o in outs], axis=1) for k in range(3)]       # each (n_states, n_rows)
    _nrow = min(50000, X_test.shape[0] - N_VAL2)
    _dz, _ge, _pn = _audit_rows(np.asarray(X_test[N_VAL2:N_VAL2 + _nrow]))
    _adz = np.abs(_dz).max(0); _qs = [0.5, 0.9, 0.99, 0.999]
    record["quad_audit"] = {"rows": _nrow, "states": int(_xis.shape[0]), "cells": SPEC_C, "cells_ref": 4 * SPEC_C,
                            "abs_dlogZ_quantiles": {str(q): float(np.quantile(_adz, q)) for q in _qs}, "abs_dlogZ_max": float(_adz.max()),
                            "signed_dlogZ_mean": float(_dz.mean()), "grad_rel_err_median": float(np.median(_ge)), "grad_rel_err_q999": float(np.quantile(_ge, 0.999)),
                            "grad_rel_err_max": float(_ge.max())}
    print(f"[quad audit] {_nrow} test rows x {_xis.shape[0]} states, {SPEC_C} vs {4 * SPEC_C} cells: |d log Z| (max over states) quantiles 50/90/99/99.9% "
          f"{[f'{np.quantile(_adz, q):.2e}' for q in _qs]}, max {_adz.max():.2e}; mean signed d log Z {_dz.mean():+.2e}; relative error of the "
          f"coefficient gradient median {np.median(_ge):.2e}, 99.9% {np.quantile(_ge, 0.999):.2e}, max {_ge.max():.2e}", flush=True)
    if ELLHEAD:
        _lm = np.clip(E_te[:_nrow, ELLH_IDX], -3.0, 3.0); _ed = np.quantile(_lm, np.linspace(0, 1, 11)); _bi = np.clip(np.searchsorted(_ed, _lm, side="right") - 1, 0, 9)
        record["quad_audit"]["by_damping_decile"] = [{"log_mult_range": [float(_ed[k]), float(_ed[k + 1])], "abs_dlogZ_max": float(_adz[_bi == k].max()),
                                                      "abs_dlogZ_q99": float(np.quantile(_adz[_bi == k], 0.99))} for k in range(10)]
        print("[quad audit] by decile of the learned log ell_y multiplier (range: max |d log Z|): " + "; ".join(
            f"[{_ed[k]:+.2f},{_ed[k + 1]:+.2f}]: {_adz[_bi == k].max():.1e}" for k in range(10)), flush=True)
    _pte = _pn.mean(0)
    _ptr = _audit_rows(np.asarray(X[:_nrow]))[2].mean(0)
    record["field_norm"] = {"test_quantiles": {str(q): float(np.quantile(_pte, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
                            "train_quantiles": {str(q): float(np.quantile(_ptr, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}
    print(f"[field] latent-field magnitude ||P_n|| (mean over states) 5/25/50/75/95%: test {np.round(np.quantile(_pte, [0.05, 0.25, 0.5, 0.75, 0.95]), 3).tolist()}, "
          f"training {np.round(np.quantile(_ptr, [0.05, 0.25, 0.5, 0.75, 0.95]), 3).tolist()}", flush=True)
if args.quad_prod:
    # Production-state quadrature check: the SAME states as the scored test predictive (same chain keys and sweeps), each state's density at
    # the observation normalised by the production rule and by rules with 4x and 16x the cells; per object the change of the predictive
    # log-density (mixture over the states, then the log), which also bounds nothing beyond these states.
    if not PCR:
        raise SystemExit("--quad_prod needs the stored-state predictive (--pred_chunk_rows > 0)")
    _qp = np.asarray(score_weights(tv, phi, xs_c, vs_c, keys_c, U_s, V_s, s_s, H_s, None, quad_ref_w, 3), np.float64)[N_VAL2:]
    _lt = np.asarray(TR_FINAL.log_deriv(y_te), np.float64)
    _lq = np.log(np.clip(_qp, 1e-300, None)) + _lt[:, None]                      # (n, 3) log p under the Q, 4Q and 16Q rules
    _d4, _d16, _dr = _lq[:, 1] - _lq[:, 0], _lq[:, 2] - _lq[:, 0], _lq[:, 2] - _lq[:, 1]
    _qq = [0.5, 0.9, 0.99, 0.999]
    _match = float(np.max(np.abs(_lq[:, 0] - np.log(np.clip(w_test[:, Q], 1e-300, None)) - _lt)))
    record["quad_prod"] = {"rows": int(len(_d4)), "states": int(N_EVAL_STATES), "cells": SPEC_C,
                           "nll": {"Q": float(-_lq[:, 0].mean()), "4Q": float(-_lq[:, 1].mean()), "16Q": float(-_lq[:, 2].mean())},
                           "max_abs_vs_scored_predictive": _match}
    for nm, dd in (("4Q_minus_Q", _d4), ("16Q_minus_Q", _d16), ("16Q_minus_4Q", _dr)):
        record["quad_prod"][nm] = {"mean_signed": float(dd.mean()), "mean_abs": float(np.abs(dd).mean()),
                                   "abs_quantiles": {str(q): float(np.quantile(np.abs(dd), q)) for q in _qq}, "max_abs": float(np.abs(dd).max()),
                                   "n_abs_gt_1e-4": int(np.sum(np.abs(dd) > 1e-4)), "n_abs_gt_1e-3": int(np.sum(np.abs(dd) > 1e-3))}
        print(f"[quad prod] {nm}: per-object d log p (production predictive, {N_EVAL_STATES} states, {len(dd)} test rows): mean signed {dd.mean():+.2e}, "
              f"mean |.| {np.abs(dd).mean():.2e}, |.| quantiles 50/90/99/99.9% {[f'{np.quantile(np.abs(dd), q):.1e}' for q in _qq]}, max {np.abs(dd).max():.2e}; "
              f"{int(np.sum(np.abs(dd) > 1e-4))} rows > 1e-4, {int(np.sum(np.abs(dd) > 1e-3))} > 1e-3", flush=True)
    print(f"[quad prod] test NLL with the production rule {-_lq[:, 0].mean():+.6f}, 4x cells {-_lq[:, 1].mean():+.6f}, 16x cells {-_lq[:, 2].mean():+.6f} "
          f"(production-rule column vs the scored predictive: max |d log p| {_match:.1e})", flush=True)
if args.save_rows:
    np.savez(OUT.replace(".json", "_rows.npz"), y=y_te, **ROWS)
    print(f"[saved] per-row test scores -> {os.path.basename(OUT).replace('.json', '_rows.npz')}", flush=True)
if args.save_pred:
    _pp = OUT.replace(".json", "_pred.npz")
    np.savez(_pp, w_test=np.asarray(w_test, np.float32), nodes_u=SPEC_U, weights=SPEC_W, y_test=y_te, mean_y=_mean_y, median_y=_med_y,
             **({"uw_c": UW_C.astype(np.float32)} if UW else {}), **({"tr_knots": TR_YG, "tr_log_dens": np.asarray(tv[I_TR:], np.float64)} if LEARN_TR else {}))
    print(f"[saved] test predictive -> {os.path.basename(_pp)} (w_test: node densities in v, density at y_n in u, CDF; uw_c: the per-row u-warp coefficients)", flush=True)
record["wall_seconds"], record["scoring_seconds"] = time.time() - t0, time.time() - t_sc
record.update(report("", "spectral_gp_nystrom", DATASET, N, N_TE, record["test"], time.time() - t0))
if ES:
    record["early_stop"].update(ES_INFO)
with open(OUT, "w") as f:
    json.dump(record, f, indent=1)
print(f"[saved] {OUT} ({time.time() - t0:.0f}s total)", flush=True)
