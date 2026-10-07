"""Controlled study of the vanilla finite-feature LGP on a small representation, in float64 (paper, Appendix "Sampler validation
and ablations"). Model: x -> Nystrom features of an RBF kernel on J anchors (quantiles of the training inputs, jitter 1e-3), response axis
K - 1 Fourier modes with A_k^2 = the RBF spectral density at pi k (constant mode omitted), composite Gauss-Legendre normaliser (K cells x 4
nodes), fixed KDE transform; hyperparameters theta = (log var, log ell_x, log ell_y); latent xi in R^{J x 2(K-1)}, prior N(0, I).

  validate   theta fixed (fitted by the sampling method or given). Reference: preconditioned MALA (exact for pi) with the Hessian at the mode
             as preconditioner. Compared against SMS-UBU in Kronecker-whitened coordinates (the runner's scheme, fixed R built at the mode)
             with independent, non-antithetic chains, for (gamma = 2, h = min(0.25, 0.5 lam^-1/2)) and its halvings, and for the regime of
             Theorem 1 with the local curvature in place of M_R (gamma = 8 sqrt(lambda_hat), h = 0.9 / (2 gamma)) and with the certified M_R at a fixed
             budget (at most 10x the sweeps). Functionals: posterior mean and sd of the field g(u, x) on a grid, the
             posterior-mean density on the grid, and the Fisher gradient E_pi grad_theta log p(y | xi, theta). Monte Carlo standard errors
             from the spread of independent chain means.
  learn      theta learned from the same initial value by (a) sampling + Fisher-identity gradients (SMS-UBU, warm-started chains), (b) the
             latent mode with plug-in gradients (MAP), (c) the Laplace approximation of the marginal likelihood (exact log-determinant,
             implicit derivative of the mode); each scored on the test rows by its own predictive (posterior mean / plug-in / Gaussian
             around the mode) and by the sampled predictive at its learned theta. --methods picks the methods; --learn_h_factor runs the
             sampler (in learning and in the sampled predictive) at a scaled step for the same simulated time.
  quadrature log-normaliser of sampled states with K cells vs 4K cells, at ell_y and at e^-3 ell_y (the shortest damped length scale).
  hcompare   theta fixed (--theta, else learned / --theta0). SMS-UBU (gamma = 2, the runner's default h times --h_factor) for the same
             simulated time at every step size (sweeps and burn-in x 1 / h_factor), independent chains; saves per-chain moments of every latent
             component and of the functionals to <out>.npz. Run once per step size (e.g. --h_factor 1, 0.5, 0.25, one GPU each).
  ghmc       theta fixed: reference chains of generalised HMC with the BCSS-2 integrator (Chok, Lee, Paulin and Vasil, arXiv:2509.09162)
             without adaptation, in the same whitened coordinates as SMS-UBU, Metropolis-adjusted (exact for pi); saves <out>.npz like hcompare.
  hsummary   --h_inputs a.npz,b.npz,c.npz (parts of one step size from different --seed runs are pooled; --h_ref ghmc.npz adds the comparison of
             every step size with the reference; R-hat and ESS per component from the chain spread): posterior means and variances of every latent component (and of the field on the grid) compared
             between neighbouring step sizes, with Monte Carlo errors from the chain spread; for an O(h^2) bias the h vs h/2 difference is 4x
             the h/2 vs h/4 difference.

Usage: python tools/small_lgp_study.py --target_npz datasets/sinus2000_test0.1_noval_raw1.npz --out results/small_lgp_seed0.json [--J 100 --K 50]
       python tools/small_lgp_study.py --target_npz ... --parts hcompare --theta 4.34,-1.92,-2.21 --h_factor 0.5 --out results/hc_h2.json
       python tools/small_lgp_study.py --target_npz ... --parts hsummary --h_inputs results/hc_h1.npz,results/hc_h2.npz,results/hc_h4.npz --out results/hc.json
"""
import argparse
import json
import math
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE); sys.path.insert(0, _ROOT)
p = argparse.ArgumentParser()
p.add_argument("--target_npz", required=True); p.add_argument("--out", required=True)
p.add_argument("--J", type=int, default=100); p.add_argument("--K", type=int, default=50)
p.add_argument("--n_b", type=int, default=4, help="SMS-UBU batches")
p.add_argument("--chains", type=int, default=8, help="independent chains per sampler configuration")
p.add_argument("--sweeps", type=int, default=2000, help="collection sweeps per chain (validation)")
p.add_argument("--burn", type=int, default=500, help="burn-in sweeps per chain (validation)")
p.add_argument("--mala_steps", type=int, default=20000); p.add_argument("--mala_burn", type=int, default=2000)
p.add_argument("--learn_steps", type=int, default=300); p.add_argument("--lr", type=float, default=0.03)
p.add_argument("--theta0", default="1.6,-1.2,-1.2", help="initial (log var, log ell_x, log ell_y)")
p.add_argument("--parts", default="learn,validate,quadrature")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--theta", default="", help="fixed (log var, log ell_x, log ell_y) for validate / hcompare (default: the learned sampling theta, else --theta0)")
p.add_argument("--h_factor", type=float, default=1.0, help="hcompare: step size h = h_factor * the default h; sweeps and burn-in scale as 1 / h_factor")
p.add_argument("--hc_chains", type=int, default=8); p.add_argument("--hc_sweeps", type=int, default=10000); p.add_argument("--hc_burn", type=int, default=1000)
p.add_argument("--learn_h_factor", type=float, default=1.0, help="learn / sampled predictive: SMS-UBU step h = factor * default h, sweeps per outer step and per state x 1 / factor (same simulated time)")
p.add_argument("--methods", default="sampling,map,laplace", help="learn: which methods to run")
p.add_argument("--hc_init", default="mode", choices=["mode", "prior"], help="hcompare / ghmc: chains start at the latent mode or at independent prior draws (dispersed)")
p.add_argument("--ghmc_steps", type=int, default=100000); p.add_argument("--ghmc_burn", type=int, default=10000); p.add_argument("--ghmc_every", type=int, default=5)
p.add_argument("--ghmc_chains", type=int, default=16); p.add_argument("--ghmc_gamma", type=float, default=2.0, help="friction of the partial momentum refresh")
p.add_argument("--ghmc_hmax0", type=float, default=1.0, help="start of the step-size ladder (h_max <- 0.8 h_max until acceptance >= 1 - h_max / 16)")
p.add_argument("--ghmc_pilot", type=int, default=300, help="steps per ladder rung")
p.add_argument("--h_ref", default="", help="hsummary: comma list of reference .npz files (ghmc) to compare every step size with")
p.add_argument("--traces", type=int, default=0, help="hcompare / ghmc: also keep this many equally spaced draws per chain of the functionals (field and "
               "normalised density on the grid, Fisher gradient) and of 256 fixed latent components, for rank-normalised R-hat / ESS (part diag)")
p.add_argument("--diag_inputs", default="", help="diag: comma list of trace .npz files (hcompare / ghmc with --traces)")
p.add_argument("--h_inputs", default="", help="hsummary: comma list of hcompare .npz files (any order)")
args = p.parse_args()

import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from common_data import load_split  # noqa: E402
from data.target_transform import KDETransform  # noqa: E402

t_start = time.time()
d_ = load_split(args.target_npz); X_np, y_tr = d_["train"]; Xt_np, y_te = d_["test"]
x_tr, x_te = X_np[:, 0], Xt_np[:, 0]
tr = KDETransform(bandwidth_factor=1.0).fit(y_tr)
U_TR, U_TE, LD_TE = tr.transform(y_tr), tr.transform(y_te), tr.log_deriv(y_te)
N, J, K = len(y_tr), args.J, args.K
KM = K - 1                                                                                 # modes 1..K-1
NG = 2 * KM
ANCH = jnp.asarray(np.quantile(x_tr, (np.arange(J) + 0.5) / J))
_gx, _gw = np.polynomial.legendre.leggauss(4)


def nodes(C):
    t, w = 0.5 * (_gx + 1.0), 0.5 * _gw
    u = ((np.arange(C)[:, None] + t[None, :]) / C).reshape(-1); wq = np.broadcast_to(w[None, :] / C, (C, 4)).reshape(-1)
    return jnp.asarray(u), jnp.asarray(wq)


UQ, WQ = nodes(K)
KK = jnp.arange(1, K, dtype=jnp.float64)
XT, XTE = jnp.asarray(x_tr), jnp.asarray(x_te)
UT, UTE, LDTE = jnp.asarray(U_TR), jnp.asarray(U_TE), jnp.asarray(LD_TE)


def amps(th, scale=1.0):
    ell = jnp.exp(th[2]) * scale                                                           # sqrt of the RBF spectral density at pi k (unit variance),
    return jnp.exp(0.5 * (0.5 * jnp.log(2 * jnp.pi) + jnp.log(ell) - 0.5 * (ell * jnp.pi * KK) ** 2))   # in log space: the density underflows


def psi(u, A):                                                                             # (n, 2 KM)
    th = jnp.pi * u[:, None] * KK[None, :]
    return jnp.concatenate([A * jnp.cos(th), -A * jnp.sin(th)], axis=1)


def feats(x, th):
    lx = jnp.exp(th[1])
    k = lambda a, b: jnp.exp(-0.5 * ((a[:, None] - b[None, :]) / lx) ** 2)  # noqa: E731
    L = jnp.linalg.cholesky(k(ANCH, ANCH) + 1e-3 * jnp.eye(J))
    return jnp.sqrt(jnp.exp(th[0])) * jax.scipy.linalg.solve_triangular(L, k(ANCH, x), lower=True).T   # (n, J)


def nll_rows(xi, th, x, u, scale=1.0, uq=None, wq=None):
    """Per-row -log p_u(u | x) (no transform Jacobian) of the finite-feature model."""
    uq = UQ if uq is None else uq; wq = WQ if wq is None else wq
    A = amps(th, scale); P = feats(x, th) @ xi                                             # (n, NG)
    return -jnp.sum(P * psi(u, A), 1) + jax.scipy.special.logsumexp(P @ psi(uq, A).T + jnp.log(wq)[None, :], axis=1)


def U_pot(xi, th, idx=None):
    if idx is None:
        return 0.5 * jnp.sum(xi ** 2) + jnp.sum(nll_rows(xi, th, XT, UT))
    return 0.5 * jnp.sum(xi ** 2) + jnp.sum(nll_rows(xi, th, XT[idx], UT[idx]))


grad_xi = jax.jit(jax.grad(U_pot), static_argnums=())
fisher = jax.jit(jax.grad(lambda th, xi: -jnp.sum(nll_rows(xi, th, XT, UT))))             # grad_theta log p(y | xi, theta)


@jax.jit
def hessian(xi, th):
    """Exact Hessian I + sum_n (phi_n phi_n^T) kron Sigma_n (d x d), d = J * NG, in vec order (j, a)."""
    A = amps(th); Ph = feats(XT, th); Psi = psi(UQ, A)
    lp = (Ph @ xi) @ Psi.T + jnp.log(WQ)[None, :]; p_ = jax.nn.softmax(lp, axis=1)
    m = p_ @ Psi
    Sig = jnp.einsum("nq,qa,qb->nab", p_, Psi, Psi) - m[:, :, None] * m[:, None, :]
    H = jnp.einsum("nj,nk,nab->jakb", Ph, Ph, Sig).reshape(J * NG, J * NG)
    return H + jnp.eye(J * NG), Sig.mean(0), Ph


def mode(th, xi0=None, iters=30):
    xi = jnp.zeros((J, NG)) if xi0 is None else xi0
    for _ in range(iters):
        g = grad_xi(xi, th); H, _, _ = hessian(xi, th)
        step = jnp.linalg.solve(H, g.reshape(-1)).reshape(J, NG)
        t, u0 = 1.0, U_pot(xi, th)
        while U_pot(xi - t * step, th) > u0 - 0.25 * t * jnp.vdot(g, step) and t > 1e-6:
            t *= 0.5
        xi = xi - t * step
        if float(jnp.linalg.norm(g)) < 1e-8:
            break
    return xi


# ---------------- Kronecker whitening (the runner's scheme) and certified constants ----------------
def kron_R(xi_ref, th):
    _, Sbar, Ph = hessian(xi_ref, th)
    G = Ph.T @ Ph
    lg, Uj = jnp.linalg.eigh(G); ls, Vk = jnp.linalg.eigh(0.5 * (Sbar + Sbar.T))
    lg, ls = jnp.clip(lg, 0, None), jnp.clip(ls, 0, None)
    s = jnp.sqrt(jnp.outer(lg, ls) + 1.0)
    s2 = float(jnp.sum(amps(th) ** 2))                                                      # sup_u ||psi(u)||^2
    MR = float(jnp.max((1.0 + s2 * lg[:, None]) / (s ** 2)))
    mR = float(1.0 / jnp.max(s ** 2))
    return (Uj, Vk, s), MR, mR


def to_xi(x, R):
    Uj, Vk, s = R
    return Uj @ (x / s) @ Vk.T


def pull(g, R):
    Uj, Vk, s = R
    return (Uj.T @ g @ Vk) / s


def lam_whitened(xi, th, R, iters=50, key=jax.random.PRNGKey(1)):
    hv = lambda d: jax.jvp(lambda z: grad_xi(z, th), (xi,), (d,))[1]  # noqa: E731
    v = jax.random.normal(key, (J, NG)); lam = 0.0
    for _ in range(iters):
        w = pull(hv(to_xi(v, R)), R); lam = float(jnp.vdot(v, w) / jnp.vdot(v, v)); v = w / jnp.linalg.norm(w)
    return lam


def cst(t, g):
    e = math.exp(-g * t); sv = math.sqrt((1 - e * e) / (2 * g)); a = ((1 - e) / g) / (math.sqrt(t) * sv)
    return t, e, sv, a, math.sqrt(max(1 - a * a, 0.0)), g


def u_step(c, x, v, key):
    t, e, sv, a, b_, g = c
    z = jax.random.normal(key, (2,) + x.shape)
    z1 = math.sqrt(t) * z[0]; z2 = sv * (a * z[0] + b_ * z[1])
    return x + (1 - e) / g * v + math.sqrt(2 / g) * (z1 - z2), e * v + math.sqrt(2 * g) * z2


def make_sweep(th, R, h, gam, n_b):
    HALF, FULL = cst(h / 2, gam), cst(h, gam)
    nbatch = N // n_b

    def kick(x, v, idx):
        xi = to_xi(x, R)
        g = jax.grad(lambda z: 0.5 * jnp.sum(z ** 2) + n_b * jnp.sum(nll_rows(z, th, XT[idx], UT[idx])))(xi)
        return v - h * pull(g, R)

    @jax.jit
    def sweep(x, v, key):
        key, kp, k0 = jax.random.split(key, 3)
        idxs = jax.random.permutation(kp, N)[: n_b * nbatch].reshape(n_b, nbatch)
        order = jnp.concatenate([idxs, idxs[::-1]], 0)
        x, v = u_step(HALF, x, v, k0)

        def body(c, inp):
            x, v, key = c; i, idx = inp
            key, ku = jax.random.split(key)
            v = kick(x, v, idx)
            last = i == 2 * n_b - 1
            x2, v2 = u_step(FULL, x, v, ku)
            x3, v3 = u_step(HALF, x, v, ku)
            return (jnp.where(last, x3, x2), jnp.where(last, v3, v2), key), None
        (x, v, key), _ = jax.lax.scan(body, (x, v, key), (jnp.arange(2 * n_b), order))
        return x, v, key
    return sweep


# ---------------- functionals ----------------
XG = jnp.asarray(np.quantile(x_tr, np.linspace(0.05, 0.95, 16))); UG = jnp.linspace(0.02, 0.98, 32)


def functionals(xi, th):
    A = amps(th); P = feats(XG, th) @ xi
    g = P @ psi(UG, A).T                                                                    # (16, 32) field
    logz = jax.scipy.special.logsumexp(P @ psi(UQ, A).T + jnp.log(WQ)[None, :], axis=1)
    dens = jnp.exp(g - logz[:, None])
    return g, dens, fisher(th, xi)


functionals = jax.jit(functionals)


def summarise(stats):
    """stats: list over chains of (sum_g, sum_g2, sum_dens, sum_f, n) -> means, sds, se (chain means as replicates)."""
    mg = np.stack([s[0] / s[4] for s in stats]); mg2 = np.stack([s[1] / s[4] for s in stats])
    md = np.stack([s[2] / s[4] for s in stats]); mf = np.stack([s[3] / s[4] for s in stats]); C = len(stats)
    sdg = np.sqrt(np.clip(mg2.mean(0) - mg.mean(0) ** 2, 0, None))
    return {"g_mean": mg.mean(0), "g_mean_se": mg.std(0, ddof=1) / np.sqrt(C), "g_sd": sdg,
            "g_sd_chains": np.sqrt(np.clip(mg2 - mg ** 2, 0, None)),
            "dens": md.mean(0), "dens_se": md.std(0, ddof=1) / np.sqrt(C), "fisher": mf.mean(0), "fisher_se": mf.std(0, ddof=1) / np.sqrt(C)}


def run_ubu(th, R, h, gam, x0s, key, burn, sweeps, n_b):
    sweep = make_sweep(th, R, h, gam, n_b); stats = []
    for c in range(len(x0s)):
        key, k1, k2 = jax.random.split(key, 3)
        x = x0s[c]; v = jax.random.normal(k1, x.shape); kk = k2
        for _ in range(burn):
            x, v, kk = sweep(x, v, kk)
        sg = sg2 = sd = sf = 0.0
        for _ in range(sweeps):
            x, v, kk = sweep(x, v, kk)
            g, dn, f = functionals(to_xi(x, R), th)
            sg, sg2, sd, sf = sg + np.asarray(g), sg2 + np.asarray(g) ** 2, sd + np.asarray(dn), sf + np.asarray(f)
        stats.append((sg, sg2, sd, sf, sweeps))
    return summarise(stats)


def run_mala(th, xi_star, key, chains, steps, burn):
    H, _, _ = hessian(xi_star, th); Lc = jnp.linalg.cholesky(H)                            # preconditioner P = H^-1 = Lc^-T Lc^-1
    Pg = lambda g: jax.scipy.linalg.cho_solve((Lc, True), g.reshape(-1)).reshape(J, NG)  # noqa: E731
    noise = lambda z: jax.scipy.linalg.solve_triangular(Lc.T, z.reshape(-1), lower=False).reshape(J, NG)  # noqa: E731

    @jax.jit
    def step(xi, key, eps):
        k1, k2 = jax.random.split(key)
        g = grad_xi(xi, th); mu = xi - 0.5 * eps ** 2 * Pg(g)
        prop = mu + eps * noise(jax.random.normal(k1, xi.shape))
        gp = grad_xi(prop, th); mup = prop - 0.5 * eps ** 2 * Pg(gp)
        def lq(a, m):                                                                      # log N(a; m, eps^2 P) up to a constant
            r = (a - m).reshape(-1); return -0.5 * jnp.dot(r, (H @ r)) / eps ** 2
        logr = -U_pot(prop, th) + U_pot(xi, th) + lq(xi, mup) - lq(prop, mu)
        acc = jnp.log(jax.random.uniform(k2)) < logr
        return jnp.where(acc, prop, xi), acc
    stats, accs, eps = [], [], 1.0
    for c in range(chains):
        key, k0 = jax.random.split(key)
        xi = xi_star + noise(jax.random.normal(k0, xi_star.shape)); a_hist = []
        for t in range(burn):
            key, kk = jax.random.split(key); xi, a = step(xi, kk, eps); a_hist.append(bool(a))
            if t % 100 == 99:
                ar = np.mean(a_hist[-100:]); eps *= math.exp(ar - 0.6)                    # tune towards 60% acceptance
        sg = sg2 = sd = sf = 0.0; na = 0
        for t in range(steps):
            key, kk = jax.random.split(key); xi, a = step(xi, kk, eps); na += int(a)
            if t % 5 == 0:
                g, dn, f = functionals(xi, th)
                sg, sg2, sd, sf = sg + np.asarray(g), sg2 + np.asarray(g) ** 2, sd + np.asarray(dn), sf + np.asarray(f)
        stats.append((sg, sg2, sd, sf, steps // 5)); accs.append(na / steps)
    out = summarise(stats); out["accept"] = float(np.mean(accs)); out["eps"] = eps
    return out


def compare(a, ref):
    """Differences of a sampler's functionals from the reference, in units of the combined Monte Carlo standard error."""
    z_g = np.abs(a["g_mean"] - ref["g_mean"]) / np.sqrt(a["g_mean_se"] ** 2 + ref["g_mean_se"] ** 2 + 1e-30)
    z_f = np.abs(a["fisher"] - ref["fisher"]) / np.sqrt(a["fisher_se"] ** 2 + ref["fisher_se"] ** 2 + 1e-30)
    return {"g_mean_maxabs": float(np.max(np.abs(a["g_mean"] - ref["g_mean"]))), "g_mean_z_max": float(z_g.max()),
            "g_mean_z_frac_gt2": float(np.mean(z_g > 2)), "g_sd_rel_err_median": float(np.median(np.abs(a["g_sd"] / ref["g_sd"] - 1))),
            "g_sd_rel_err_max": float(np.max(np.abs(a["g_sd"] / ref["g_sd"] - 1))),
            "dens_rel_err_max": float(np.max(np.abs(a["dens"] - ref["dens"]) / ref["dens"])),
            "fisher": a["fisher"].tolist(), "fisher_ref": ref["fisher"].tolist(), "fisher_se": a["fisher_se"].tolist(),
            "fisher_ref_se": ref["fisher_se"].tolist(), "fisher_z": z_f.tolist()}


# ---------------- predictive scores ----------------
def test_nll_states(xis, th):
    """Test NLL (y units) of the mean density over states."""
    lp = jnp.stack([-nll_rows(x, th, XTE, UTE) for x in xis])
    return float(-jnp.mean(jax.scipy.special.logsumexp(lp, axis=0) - math.log(len(xis)) + LDTE))


def sampled_states(th, key, n_states=200, h=None):
    xi_s = mode(th); R, MR, mR = kron_R(xi_s, th); lam = lam_whitened(xi_s, th, R)
    h = h or args.learn_h_factor * min(0.25, 0.5 / math.sqrt(max(lam, 1.0))); m = int(round(1 / args.learn_h_factor))
    sweep = make_sweep(th, R, h, 2.0, args.n_b); outs = []
    for c in range(4):
        key, k1, k2 = jax.random.split(key, 3)
        x = to_xi_inv(xi_s, R)
        v = jax.random.normal(k1, x.shape); kk = k2
        for _ in range(200 * m):
            x, v, kk = sweep(x, v, kk)
        for _ in range(n_states // 4):
            for _ in range(5 * m):
                x, v, kk = sweep(x, v, kk)
            outs.append(to_xi(x, R))
    return outs


def to_xi_inv(xi, R):
    Uj, Vk, s = R
    return (Uj.T @ xi @ Vk) * s


# ---------------- learning theta three ways ----------------
def learn(method, key):
    th = jnp.asarray([float(v) for v in args.theta0.split(",")]); m_ = jnp.zeros(3); v_ = jnp.zeros(3); b1, b2 = 0.9, 0.999
    hf = args.learn_h_factor; m = int(round(1 / hf))                                         # step factor; sweeps x m (same simulated time)
    xi_s = mode(th); R, _, _ = kron_R(xi_s, th); lam = lam_whitened(xi_s, th, R); h = hf * min(0.25, 0.5 / math.sqrt(max(lam, 1.0)))
    xs = [to_xi_inv(xi_s, R) for _ in range(4)]; vs = [jax.random.normal(jax.random.fold_in(key, c), xs[0].shape) for c in range(4)]
    hist = []
    for t in range(1, args.learn_steps + 1):
        if method == "sampling":
            if t % 10 == 1:                                                                # rebuild the whitening at the chain mean
                xbar = sum(to_xi(x, R) for x in xs) / len(xs); Rn, _, _ = kron_R(xbar, th)
                xs = [to_xi_inv(to_xi(x, R), Rn) for x in xs]; R = Rn; lam = lam_whitened(xbar, th, R); h = hf * min(0.25, 0.5 / math.sqrt(max(lam, 1.0)))
                vs = [jax.random.normal(jax.random.fold_in(key, 1000 * t + c), xs[0].shape) for c in range(4)]
            sweep = make_sweep(th, R, h, 2.0, args.n_b); g = jnp.zeros(3); ns = 0
            for c in range(4):
                kc = jax.random.fold_in(key, 7919 * t + c)
                for s_ in range(6 * m):
                    xs[c], vs[c], kc = sweep(xs[c], vs[c], kc)
                    if s_ >= 2 * m:
                        g = g + fisher(th, to_xi(xs[c], R)); ns += 1
            grad = -g / ns                                                                 # gradient of the negative log marginal likelihood
        elif method == "map":
            xi_s = mode(th, xi_s, iters=5); grad = -fisher(th, xi_s)
        else:                                                                              # Laplace
            xi_s = mode(th, xi_s, iters=5)
            Hs, _, _ = hessian(xi_s, th); Hs = jax.lax.stop_gradient(Hs); xs0 = jax.lax.stop_gradient(xi_s)

            def negL(th_):
                xt = xs0 - jnp.linalg.solve(Hs, grad_xi(xs0, th_).reshape(-1)).reshape(J, NG)   # implicit derivative of the mode
                Ht, _, _ = hessian(xt, th_)
                return U_pot(xt, th_) + 0.5 * jnp.linalg.slogdet(Ht)[1]
            grad = jax.grad(negL)(th)
        m_ = b1 * m_ + (1 - b1) * grad; v_ = b2 * v_ + (1 - b2) * grad ** 2
        th = th - args.lr * (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + 1e-8)
        if t % 25 == 0:
            hist.append([t] + np.asarray(th).tolist()); print(f"  [{method}] step {t}: theta {np.round(np.asarray(th), 4).tolist()}", flush=True)
    return th, hist


def own_nll(method, th, key):
    xi_s = mode(th)
    if method == "map":
        return test_nll_states([xi_s], th)
    if method == "laplace":
        H, _, _ = hessian(xi_s, th); Lc = jnp.linalg.cholesky(H)
        zs = jax.random.normal(key, (200, J * NG))
        xis = [xi_s + jax.scipy.linalg.solve_triangular(Lc.T, z, lower=False).reshape(J, NG) for z in zs]
        return test_nll_states(xis, th)
    return test_nll_states(sampled_states(th, key), th)


# ---------------- retained draws and rank-normalised diagnostics (Vehtari, Gelman, Simpson, Carpenter and Buerkner 2021) ----------------
TR_IDX = np.random.RandomState(12345).choice(J * NG, size=min(256, J * NG), replace=False)


def save_traces(path, TRC, kind, h):
    T = min(len(t) for t in TRC)
    st = lambda k: np.stack([np.stack([t[i][k] for i in range(T)]) for t in TRC])  # noqa: E731     (chains, draws, ...)
    np.savez(path, g=st(0), dens=st(1), fisher=st(2), xi=st(3), xi_idx=TR_IDX, kind=kind, h=h)
    print(f"  [traces] {len(TRC)} chains x {T} retained draws -> {path}", flush=True)


def _split(x):                                                                             # (F, M, N) -> (F, 2M, N // 2)
    n = x.shape[2] // 2
    return np.concatenate([x[:, :, :n], x[:, :, n:2 * n]], axis=1)


def _rank_norm(x):
    from scipy.stats import norm, rankdata
    F_, M_, N_ = x.shape; r = rankdata(x.reshape(F_, -1), axis=1, method="average")
    return norm.ppf((r - 0.375) / (M_ * N_ + 0.25)).reshape(x.shape)


def _rhat(x):                                                                              # classical R-hat of (F, M, N) chains
    N_ = x.shape[2]; W = x.var(axis=2, ddof=1).mean(1); B = N_ * x.mean(2).var(axis=1, ddof=1)
    return np.sqrt(((N_ - 1) / N_ * W + B / N_) / np.maximum(W, 1e-300))


def _ess(x):
    """ESS of (F, M, N) chains: multi-chain autocorrelation, Geyer's initial positive and monotone sequence."""
    F_, M_, N_ = x.shape
    xc = x - x.mean(2, keepdims=True)
    f = np.fft.rfft(xc, n=2 * N_, axis=2); ac = np.fft.irfft(f * np.conj(f), axis=2)[:, :, :N_] / N_          # (F, M, N) autocovariances
    W = x.var(axis=2, ddof=1).mean(1); vplus = (N_ - 1) / N_ * W + x.mean(2).var(axis=1, ddof=1)
    rho = 1.0 - (W[:, None] - ac.mean(1)) / np.maximum(vplus[:, None], 1e-300); rho[:, 0] = 1.0
    npair = N_ // 2; P = rho[:, :2 * npair].reshape(F_, npair, 2).sum(2)                  # Geyer pairs
    pos = np.cumprod(P > 0, axis=1).astype(bool); P = np.where(pos, P, 0.0)
    P = np.minimum.accumulate(np.where(pos, P, np.inf), axis=1); P = np.where(pos, P, 0.0)  # monotone
    tau = np.maximum(-1.0 + 2.0 * P.sum(1), 1.0 / np.log10(max(M_ * N_, 10)))
    return M_ * N_ / tau


def diag_block(x):
    """x: (F, M, N) draws of F functionals -> rank-normalised split R-hat (max of bulk and folded), bulk / tail ESS, MCSE of the mean and of
    the variance."""
    xs = _split(x); z = _rank_norm(xs)
    fold = _rank_norm(np.abs(xs - np.median(xs.reshape(xs.shape[0], -1), axis=1)[:, None, None]))
    rh = np.maximum(_rhat(z), _rhat(fold)); bulk = _ess(z)
    q05, q95 = (np.quantile(xs.reshape(xs.shape[0], -1), q, axis=1)[:, None, None] for q in (0.05, 0.95))
    tail = np.minimum(_ess((xs <= q05).astype(np.float64)), _ess((xs <= q95).astype(np.float64)))
    ess_m = _ess(xs); sd = xs.reshape(xs.shape[0], -1).std(1, ddof=1)
    c2 = (xs - xs.mean(axis=(1, 2), keepdims=True)) ** 2; ess_v = _ess(c2)
    return {"rhat": rh, "ess_bulk": bulk, "ess_tail": tail, "mean": xs.mean(axis=(1, 2)), "var": sd ** 2,
            "mcse_mean": sd / np.sqrt(ess_m), "mcse_var": c2.reshape(c2.shape[0], -1).std(1, ddof=1) / np.sqrt(ess_v)}


rec = {"target_npz": args.target_npz, "J": J, "K": K, "d": J * NG, "N": N, "n_b": args.n_b, "theta0": args.theta0}
key = jax.random.PRNGKey(args.seed); parts = args.parts.split(",")
th_fit = None
if "learn" in parts:
    rec["learn"] = {}
    for method in args.methods.split(","):
        t0 = time.time(); key, k1, k2, k3 = jax.random.split(key, 4)
        th, hist = learn(method, k1)
        rec["learn"][method] = {"theta": np.asarray(th).tolist(), "trajectory": hist, "seconds": time.time() - t0,
                                "test_nll_own": own_nll(method, th, k2), "test_nll_sampled": own_nll("sampling", th, k3)}
        print(f"[learn] {method}: theta {np.round(np.asarray(th), 4).tolist()} -> exp {np.round(np.exp(np.asarray(th)), 4).tolist()}; "
              f"test NLL own {rec['learn'][method]['test_nll_own']:+.4f}, sampled {rec['learn'][method]['test_nll_sampled']:+.4f} ({time.time() - t0:.0f}s)", flush=True)
        if method == "sampling":
            th_fit = th
if "validate" in parts:
    th = jnp.asarray([float(v) for v in args.theta.split(",")]) if args.theta else (th_fit if th_fit is not None else jnp.asarray([float(v) for v in args.theta0.split(",")]))
    xi_s = mode(th); R, MR, mR = kron_R(xi_s, th); lam = lam_whitened(xi_s, th, R)
    s2 = float(jnp.sum(amps(th) ** 2)); Ph = feats(XT, th)
    M1s = 8 * s2 ** 1.5 * float(jnp.sum(jnp.linalg.norm(Ph, axis=1) ** 3))
    rec["validate"] = {"theta": np.asarray(th).tolist(), "lambda_hat": lam, "M_R": MR, "m_R": mR, "s2": s2, "M1s": M1s}
    print(f"[validate] theta {np.round(np.asarray(th), 4).tolist()}; whitened lambda_hat {lam:.3f}; certified M_R {MR:.3g}, m_R {mR:.3g}, M_R/m_R {MR / mR:.3g}; "
          f"s^2 {s2:.4f}; M1s {M1s:.3g}", flush=True)
    t0 = time.time(); key, kr = jax.random.split(key)
    ref = run_mala(th, xi_s, kr, args.chains, args.mala_steps, args.mala_burn)
    rec["validate"]["mala"] = {"accept": ref["accept"], "eps": ref["eps"], "seconds": time.time() - t0, "fisher": ref["fisher"].tolist(),
                               "fisher_se": ref["fisher_se"].tolist()}
    print(f"[validate] MALA reference: acceptance {ref['accept']:.3f}, eps {ref['eps']:.3f}; Fisher {np.round(ref['fisher'], 3).tolist()} +- "
          f"{np.round(ref['fisher_se'], 3).tolist()} ({time.time() - t0:.0f}s)", flush=True)
    h0 = min(0.25, 0.5 / math.sqrt(max(lam, 1.0))); gloc = 8 * math.sqrt(max(lam, 1.0)); gth = 8 * math.sqrt(MR)
    configs = [("default", 2.0, h0), ("default_h/2", 2.0, h0 / 2), ("default_h/4", 2.0, h0 / 4),
               ("theorem_local", gloc, 0.9 / (2 * gloc)), ("theorem_local_h/2", gloc, 0.45 / (2 * gloc)),   # gamma = 8 sqrt(lambda_hat)
               ("theorem_certified", gth, 0.9 / (2 * gth))]                                               # gamma = 8 sqrt(M_R), fixed budget
    x0 = to_xi_inv(xi_s, R); rec["validate"]["sms_ubu"] = {}
    for name, gam, h in configs:
        t0 = time.time(); key, kc = jax.random.split(key)
        sweeps = args.sweeps if gam == 2.0 else min(10 * args.sweeps, max(args.sweeps, int(args.sweeps * gam / 2.0)))   # high friction mixes slower
        out = run_ubu(th, R, h, gam, [x0] * args.chains, kc, args.burn, sweeps, args.n_b)
        cmp_ = compare(out, ref); cmp_.update(gamma=gam, h=h, sweeps=sweeps, seconds=time.time() - t0)
        rec["validate"]["sms_ubu"][name] = cmp_
        print(f"[validate] SMS-UBU {name:12s} gamma {gam:6.2f} h {h:.4f}: field mean |diff| max {cmp_['g_mean_maxabs']:.4f} (z max {cmp_['g_mean_z_max']:.2f}, "
              f"{100 * cmp_['g_mean_z_frac_gt2']:.1f}% beyond 2 se); field sd rel. err median {cmp_['g_sd_rel_err_median']:.4f} max {cmp_['g_sd_rel_err_max']:.4f}; "
              f"density rel. err max {cmp_['dens_rel_err_max']:.4f}; Fisher z {np.round(cmp_['fisher_z'], 2).tolist()} ({time.time() - t0:.0f}s)", flush=True)
if "quadrature" in parts:
    th = jnp.asarray([float(v) for v in args.theta.split(",")]) if args.theta else (th_fit if th_fit is not None else jnp.asarray([float(v) for v in args.theta0.split(",")]))
    xi_s = mode(th); H, _, _ = hessian(xi_s, th); Lc = jnp.linalg.cholesky(H); key, kq = jax.random.split(key)
    xis = [xi_s + jax.scipy.linalg.solve_triangular(Lc.T, z, lower=False).reshape(J, NG) for z in jax.random.normal(kq, (20, J * NG))]
    uq4, wq4 = nodes(4 * K); rec["quadrature"] = {}
    for sc, name in ((1.0, "ell_y"), (math.exp(-3.0), "e^-3 ell_y")):
        diffs = [float(jnp.max(jnp.abs(nll_rows(x, th, XT, UT, sc) - nll_rows(x, th, XT, UT, sc, uq4, wq4)))) for x in xis]
        rec["quadrature"][name] = {"max_abs_logZ_diff": max(diffs), "median": float(np.median(diffs))}
        print(f"[quadrature] {name}: |log Z (K cells) - log Z (4K cells)| over training rows and 20 posterior states: max {max(diffs):.3g}, median {np.median(diffs):.3g}", flush=True)
        # the hyperparameter (Fisher) gradient sum_n grad_theta log p(u_n | xi, theta) with K vs 4K cells at the same states
        gq = jax.jit(lambda x, uq, wq: jax.grad(lambda t: -jnp.sum(nll_rows(x, t, XT, UT, sc, uq, wq)))(th))
        G = np.stack([np.asarray(gq(x, UQ, WQ)) for x in xis]); G4 = np.stack([np.asarray(gq(x, uq4, wq4)) for x in xis])
        rel = np.abs(G - G4) / np.maximum(np.abs(G4), 1e-12); sd = G4.std(0)
        rec["quadrature"][name].update(fisher_abs_diff_max=np.abs(G - G4).max(0).tolist(), fisher_rel_diff_max=rel.max(0).tolist(),
                                       fisher_sd_over_states=sd.tolist())
        print(f"[quadrature] {name}: Fisher gradient (log var, log ell_x, log ell_y), K vs 4K cells: max |diff| {np.round(np.abs(G - G4).max(0), 6).tolist()}, "
              f"max relative diff {np.round(rel.max(0), 6).tolist()}; spread over the posterior states (sd) {np.round(sd, 3).tolist()}", flush=True)
if "hcompare" in parts:
    # One step size of the h / h/2 / h/4 check: SMS-UBU (gamma 2, fixed Kronecker whitening at the mode) at h = h_factor * h_default for the
    # same simulated time (sweeps and burn-in x 1 / h_factor); per chain, the sums of every latent component and its square and of the
    # functionals, so that hsummary can compare posterior means and variances component by component between step sizes.
    th = jnp.asarray([float(v) for v in args.theta.split(",")]) if args.theta else (th_fit if th_fit is not None else jnp.asarray([float(v) for v in args.theta0.split(",")]))
    xi_s = mode(th); R, _, _ = kron_R(xi_s, th); lam = lam_whitened(xi_s, th, R)
    h0 = min(0.25, 0.5 / math.sqrt(max(lam, 1.0))); h = args.h_factor * h0
    burn, sweeps = int(round(args.hc_burn / args.h_factor)), int(round(args.hc_sweeps / args.h_factor))
    sweep = make_sweep(th, R, h, 2.0, args.n_b); x0 = to_xi_inv(xi_s, R); key = jax.random.fold_in(key, int(round(1e6 * args.h_factor)))
    S1, S2, G1, G2, D1, F1, F2 = [], [], [], [], [], [], []
    TRC = []
    t0 = time.time()
    for c in range(args.hc_chains):
        key, k1, k2, k3 = jax.random.split(key, 4)
        x = x0 if args.hc_init == "mode" else to_xi_inv(jax.random.normal(k3, (J, NG)), R)   # dispersed start: a prior draw
        v = jax.random.normal(k1, x.shape); kk = k2
        for _ in range(burn):
            x, v, kk = sweep(x, v, kk)
        s1 = jnp.zeros((J, NG)); s2 = jnp.zeros((J, NG)); g1 = g2 = d1 = f1 = f2 = 0.0
        stride = max(1, sweeps // args.traces) if args.traces else 0; tr_c = []
        for it in range(sweeps):
            x, v, kk = sweep(x, v, kk)
            xi = to_xi(x, R); s1 = s1 + xi; s2 = s2 + xi ** 2
            g, dn, f = functionals(xi, th); g1, g2, d1, f1, f2 = g1 + g, g2 + g ** 2, d1 + dn, f1 + f, f2 + f ** 2
            if stride and (it + 1) % stride == 0 and len(tr_c) < args.traces:
                tr_c.append((np.asarray(g, np.float32).ravel(), np.asarray(dn, np.float32).ravel(), np.asarray(f), np.asarray(xi, np.float32).ravel()[TR_IDX]))
        if stride:
            TRC.append(tr_c)
        for L_, v_ in ((S1, s1), (S2, s2), (G1, g1), (G2, g2), (D1, d1), (F1, f1), (F2, f2)):
            L_.append(np.asarray(v_) / sweeps)
        print(f"  [hcompare] h {h:.5f}: chain {c + 1}/{args.hc_chains} done ({time.time() - t0:.0f}s)", flush=True)
    npz = os.path.splitext(args.out)[0] + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(npz)), exist_ok=True)
    np.savez(npz, h=h, h0=h0, h_factor=args.h_factor, sweeps=sweeps, burn=burn, lam=lam, theta=np.asarray(th), xi_m=np.stack(S1), xi_m2=np.stack(S2),
             g_m=np.stack(G1), g_m2=np.stack(G2), dens=np.stack(D1), fisher=np.stack(F1), fisher2=np.stack(F2), init=args.hc_init, kind="sms-ubu")
    if TRC:
        save_traces(os.path.splitext(args.out)[0] + "_traces.npz", TRC, "sms-ubu", h)
    rec["hcompare"] = {"init": args.hc_init, "theta": np.asarray(th).tolist(), "lambda_hat": lam, "h0": h0, "h": h, "h_factor": args.h_factor, "sweeps": sweeps, "burn": burn,
                       "chains": args.hc_chains, "gamma": 2.0, "seconds": time.time() - t0, "npz": npz}
    print(f"[hcompare] h {h:.5f} (h_factor {args.h_factor}, lambda_hat {lam:.3f}): {args.hc_chains} chains x ({burn} burn + {sweeps} sweeps) -> {npz} "
          f"({time.time() - t0:.0f}s)", flush=True)
if "ghmc" in parts:
    # Reference sampler: generalised HMC (Metropolis-adjusted kinetic Langevin) with one BCSS-2 step per accept / reject decision, as in Chok,
    # Lee, Paulin and Vasil (arXiv:2509.09162), without adaptation: in the same Kronecker-whitened coordinates as SMS-UBU (fixed R at the
    # mode), full-batch potential U(R x), O B A B A B O with the palindromic BCSS-2 splitting (b1 = (3 - sqrt 3) / 6, b2 = 1 - 2 b1, a = 1/2),
    # partial momentum refresh exp(-gamma h / 2) per O half-step, momentum flip on rejection; step h = c h_max with c = 1 w.p. 0.75 and
    # c ~ Beta(1, 3) otherwise; h_max fixed before sampling by the ladder h_max <- 0.8 h_max until the acceptance rate is >= 1 - h_max / 16.
    # Exact for pi at every step size; per-chain moments saved in the hcompare format.
    th = jnp.asarray([float(v) for v in args.theta.split(",")]) if args.theta else (th_fit if th_fit is not None else jnp.asarray([float(v) for v in args.theta0.split(",")]))
    xi_s = mode(th); R, _, _ = kron_R(xi_s, th); lam = lam_whitened(xi_s, th, R)
    vg = jax.value_and_grad(lambda x: U_pot(to_xi(x, R), th))
    B1 = (3.0 - math.sqrt(3.0)) / 6.0; B2 = 1.0 - 2.0 * B1; GAM = args.ghmc_gamma

    def gstep(st, key, hmax):
        x, v, U0, g0 = st
        kc, kb, k1, k2, ku = jax.random.split(key, 5)
        c = jnp.where(jax.random.uniform(kc) < 0.75, 1.0, jax.random.beta(kb, 1.0, 3.0))
        h = c * hmax; a = jnp.exp(-0.5 * GAM * h); sq = jnp.sqrt(1.0 - a * a)
        v = a * v + sq * jax.random.normal(k1, v.shape); v0 = v
        v = v - B1 * h * g0
        xm = x + 0.5 * h * v; _, gm = vg(xm)
        v = v - B2 * h * gm
        x1 = xm + 0.5 * h * v; U1, g1 = vg(x1)
        v = v - B1 * h * g1
        dE = (U1 + 0.5 * jnp.sum(v * v)) - (U0 + 0.5 * jnp.sum(v0 * v0))
        acc = jnp.isfinite(dE) & (jnp.log(jax.random.uniform(ku)) < -dE)
        x, U0, g0 = jnp.where(acc, x1, x), jnp.where(acc, U1, U0), jnp.where(acc, g1, g0)
        v = jnp.where(acc, v, -v0)
        v = a * v + sq * jax.random.normal(k2, v.shape)
        return (x, v, U0, g0), acc

    vstep = jax.vmap(gstep, in_axes=(0, 0, None))

    def block(st, key, hmax, n):
        def body(c, k):
            st_, a = vstep(c[0], jax.random.split(k, args.ghmc_chains), hmax)
            return (st_, c[1] + a.astype(jnp.float32)), None
        (st, na), _ = jax.lax.scan(body, (st, jnp.zeros(args.ghmc_chains)), jax.random.split(key, n))
        return st, na
    block = jax.jit(block, static_argnums=(3,))
    vfun = jax.jit(jax.vmap(lambda x: functionals(to_xi(x, R), th)))
    vxi = jax.jit(jax.vmap(lambda x: to_xi(x, R)))

    def init_state(key):
        ks = jax.random.split(key, args.ghmc_chains)
        xs = jnp.stack([to_xi_inv(xi_s, R) if args.hc_init == "mode" else to_xi_inv(jax.random.normal(k, (J, NG)), R) for k in ks])
        U, g = jax.vmap(vg)(xs)
        return (xs, jax.random.normal(jax.random.fold_in(key, 7), xs.shape), U, g)
    key, k0 = jax.random.split(key); st = init_state(k0); t0 = time.time()
    hmax = args.ghmc_hmax0; ladder = []
    while True:                                                                             # step-size ladder, then fixed
        key, kp = jax.random.split(key)
        st_p, na = block(st, kp, hmax, args.ghmc_pilot)
        acc_rate = float(jnp.mean(na)) / args.ghmc_pilot; ladder.append((hmax, acc_rate))
        print(f"  [ghmc] ladder h_max {hmax:.4f}: acceptance {acc_rate:.4f} (target >= {1 - hmax / 16:.4f})", flush=True)
        if acc_rate >= 1.0 - hmax / 16.0 or hmax < 1e-4:
            st = st_p; break
        hmax *= 0.8
    key, kb = jax.random.split(key)
    for i in range(0, args.ghmc_burn, 1000):
        key, kb = jax.random.split(key); st, _ = block(st, kb, hmax, min(1000, args.ghmc_burn - i))
    C_ = args.ghmc_chains; s1 = jnp.zeros((C_, J, NG)); s2 = jnp.zeros((C_, J, NG)); g1 = g2 = d1 = f1 = f2 = 0.0; nacc = 0.0
    nb = args.ghmc_steps // args.ghmc_every
    stride = max(1, nb // args.traces) if args.traces else 0; TRC = [[] for _ in range(C_)]
    for b in range(nb):
        key, kb = jax.random.split(key); st, na = block(st, kb, hmax, args.ghmc_every); nacc = nacc + na
        xi = vxi(st[0]); s1 = s1 + xi; s2 = s2 + xi ** 2
        g, dn, f = vfun(st[0]); g1, g2, d1, f1, f2 = g1 + g, g2 + g ** 2, d1 + dn, f1 + f, f2 + f ** 2
        if stride and (b + 1) % stride == 0 and len(TRC[0]) < args.traces:
            gn, dnn, fn, xn = (np.asarray(a_) for a_ in (g, dn, f, xi))
            for c_ in range(C_):
                TRC[c_].append((gn[c_].astype(np.float32).ravel(), dnn[c_].astype(np.float32).ravel(), fn[c_], xn[c_].astype(np.float32).ravel()[TR_IDX]))
        if (b + 1) % max(1, nb // 10) == 0:
            print(f"  [ghmc] {(b + 1) * args.ghmc_every} / {args.ghmc_steps} steps, acceptance {float(jnp.mean(nacc)) / ((b + 1) * args.ghmc_every):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    acc_rate = float(jnp.mean(nacc)) / (nb * args.ghmc_every)
    npz = os.path.splitext(args.out)[0] + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(npz)), exist_ok=True)
    cv = lambda a: np.asarray(a) / nb  # noqa: E731
    np.savez(npz, h=0.0, h_max=hmax, sweeps=nb, burn=args.ghmc_burn, lam=lam, theta=np.asarray(th), xi_m=cv(s1), xi_m2=cv(s2), g_m=cv(g1), g_m2=cv(g2),
             dens=cv(d1), fisher=cv(f1), fisher2=cv(f2), init=args.hc_init, kind="ghmc", acceptance=acc_rate)
    if stride:
        save_traces(os.path.splitext(args.out)[0] + "_traces.npz", TRC, "ghmc", hmax)
    rec["ghmc"] = {"theta": np.asarray(th).tolist(), "lambda_hat": lam, "h_max": hmax, "ladder": ladder, "acceptance": acc_rate, "steps": args.ghmc_steps,
                   "burn": args.ghmc_burn, "every": args.ghmc_every, "chains": C_, "gamma": GAM, "init": args.hc_init, "seconds": time.time() - t0, "npz": npz}
    print(f"[ghmc] GHMC-BCSS-2 reference: h_max {hmax:.4f}, acceptance {acc_rate:.4f}, {C_} chains x ({args.ghmc_burn} burn + {args.ghmc_steps} steps, "
          f"every {args.ghmc_every}) -> {npz} ({time.time() - t0:.0f}s)", flush=True)
if "hsummary" in parts:
    # Component-by-component comparison of posterior means and variances between neighbouring step sizes. Monte Carlo standard errors from
    # the spread of the independent chains; bias estimates are noise-corrected root-mean-squares in units of the posterior sd. Under an
    # O(h^2) bias the difference between h and h/2 is 4x the difference between h/2 and h/4.
    groups = {}                                                                             # parts of one step size (run with different --seed) pooled
    for f in args.h_inputs.split(","):
        r = dict(np.load(f)); k = round(float(r["h"]), 10)
        if k in groups:
            for kk in ("xi_m", "xi_m2", "g_m", "g_m2", "dens", "fisher", "fisher2"):
                if kk in r and kk in groups[k]:
                    groups[k][kk] = np.concatenate([groups[k][kk], r[kk]], 0)
        else:
            groups[k] = r
    runs = sorted(groups.values(), key=lambda r: -float(r["h"]))
    print(f"[hsummary] step sizes {[round(float(r['h']), 5) for r in runs]} with {[r['xi_m'].shape[0] for r in runs]} chains", flush=True)

    def moments(r, m1, m2):
        C = m1.shape[0]; m = m1.mean(0); var_c = m2 - m1 ** 2; var = m2.mean(0) - m ** 2
        return m, m1.std(0, ddof=1) / np.sqrt(C), var, var_c.std(0, ddof=1) / np.sqrt(C)

    def pair(a, b, m1, m2):
        ma, sa, va, sva = moments(a, a[m1], a[m2]); mb, sb, vb, svb = moments(b, b[m1], b[m2])
        sd = np.sqrt(np.clip(0.5 * (va + vb), 1e-300, None)); dm = ma - mb; se2 = sa ** 2 + sb ** 2
        z = dm / np.sqrt(se2 + 1e-300); dv = va / vb - 1; sev = np.sqrt(sva ** 2 + svb ** 2) / np.clip(vb, 1e-300, None); zv = dv / (sev + 1e-300)
        bias_mean = math.sqrt(max(float(np.mean((dm ** 2 - se2) / sd ** 2)), 0.0)); noise_mean = math.sqrt(float(np.mean(se2 / sd ** 2)))
        bias_var = math.sqrt(max(float(np.mean(dv ** 2 - sev ** 2)), 0.0)); noise_var = math.sqrt(float(np.mean(sev ** 2)))
        return {"mean_diff_rms_sd": float(np.sqrt(np.mean((dm / sd) ** 2))), "mean_diff_max_sd": float(np.max(np.abs(dm / sd))),
                "mean_bias_rms_sd": bias_mean, "mean_noise_rms_sd": noise_mean, "mean_z_frac_gt2": float(np.mean(np.abs(z) > 2)),
                "mean_z_max": float(np.max(np.abs(z))), "var_rel_diff_rms": float(np.sqrt(np.mean(dv ** 2))), "var_rel_diff_median": float(np.median(np.abs(dv))),
                "var_rel_diff_max": float(np.max(np.abs(dv))), "var_bias_rms": bias_var, "var_noise_rms": noise_var,
                "var_z_frac_gt2": float(np.mean(np.abs(zv) > 2)), "var_z_max": float(np.max(np.abs(zv)))}
    def diag(r, m1, m2):
        """R-hat and effective sample size per component from the chain means and within-chain variances (chain means as batch means)."""
        C = r[m1].shape[0]; W = np.clip((r[m2] - r[m1] ** 2).mean(0), 1e-300, None); Bm = r[m1].var(0, ddof=1)
        rhat = np.sqrt((W + Bm) / W); ess = C * (W + Bm) / np.clip(Bm, 1e-300, None)
        return {"rhat_median": float(np.median(rhat)), "rhat_max": float(rhat.max()), "ess_min": float(ess.min()), "ess_q01": float(np.quantile(ess, 0.01)),
                "ess_median": float(np.median(ess))}

    def label(r):
        return "GHMC" if str(r.get("kind", "")) == "ghmc" else f"h={float(r['h']):.5f}"
    rec["hsummary"] = {"h": [float(r["h"]) for r in runs], "sweeps": [int(r["sweeps"]) for r in runs], "pairs": {}, "diagnostics": {}}
    for r in runs:
        dg = {"latent": diag(r, "xi_m", "xi_m2"), "field": diag(r, "g_m", "g_m2")}
        if "fisher2" in r:
            dg["fisher"] = diag(r, "fisher", "fisher2")
        rec["hsummary"]["diagnostics"][label(r)] = dg
        print(f"[hsummary] {label(r)} ({r['xi_m'].shape[0]} chains, init {str(r.get('init', 'mode'))}): " + "; ".join(
            f"{k} R-hat median {v['rhat_median']:.4f} max {v['rhat_max']:.4f}, ESS min {v['ess_min']:.0f} 1% {v['ess_q01']:.0f} median {v['ess_median']:.0f}"
            for k, v in dg.items()), flush=True)
    refs = []
    for f in [f for f in args.h_ref.split(",") if f]:
        refs.append(dict(np.load(f)))
    if refs:                                                                                # pooled reference chains
        ref = refs[0]
        for r in refs[1:]:
            for kk in ("xi_m", "xi_m2", "g_m", "g_m2", "dens", "fisher", "fisher2"):
                ref[kk] = np.concatenate([ref[kk], r[kk]], 0)
    pairs_ = list(zip(runs[:-1], runs[1:])) + ([(r, ref) for r in runs] if refs else [])
    for a, b in pairs_:
        nm = f"{label(a)} vs {label(b)}"
        out = {"latent": pair(a, b, "xi_m", "xi_m2"), "field": pair(a, b, "g_m", "g_m2")}
        fa, fb = a["fisher"], b["fisher"]; dfi = fa.mean(0) - fb.mean(0)
        sef = np.sqrt(fa.var(0, ddof=1) / fa.shape[0] + fb.var(0, ddof=1) / fb.shape[0])
        out["fisher"] = {"diff": dfi.tolist(), "z": (dfi / sef).tolist(), "value": fb.mean(0).tolist()}
        da, db = a["dens"].mean(0), b["dens"].mean(0); out["density_rel_diff_max"] = float(np.max(np.abs(da - db) / db))
        rec["hsummary"]["pairs"][nm] = out
        for k in ("latent", "field"):
            o = out[k]
            print(f"[hsummary] {nm} {k:6s}: mean diff rms {o['mean_diff_rms_sd']:.4f} sd (noise-corrected bias {o['mean_bias_rms_sd']:.4f}, MC noise "
                  f"{o['mean_noise_rms_sd']:.4f}), max {o['mean_diff_max_sd']:.3f} sd, {100 * o['mean_z_frac_gt2']:.1f}% |z| > 2; variance rel. diff rms "
                  f"{o['var_rel_diff_rms']:.4f} (bias {o['var_bias_rms']:.4f}, noise {o['var_noise_rms']:.4f}), median {o['var_rel_diff_median']:.4f}, "
                  f"{100 * o['var_z_frac_gt2']:.1f}% |z| > 2", flush=True)
        print(f"[hsummary] {nm} Fisher diff {np.round(dfi, 4).tolist()} (z {np.round(dfi / sef, 2).tolist()}); density rel. diff max {out['density_rel_diff_max']:.4f}", flush=True)
    if len(runs) >= 3 and all(str(r.get("kind", "")) != "ghmc" for r in runs[:3]):
        ks = list(rec["hsummary"]["pairs"])
        for k in ("latent", "field"):
            b1, b2 = rec["hsummary"]["pairs"][ks[0]][k], rec["hsummary"]["pairs"][ks[1]][k]
            ok_m = b2["mean_bias_rms_sd"] > b2["mean_noise_rms_sd"]; ok_v = b2["var_bias_rms"] > b2["var_noise_rms"]          # resolved above the MC noise
            r_m = b1["mean_bias_rms_sd"] / b2["mean_bias_rms_sd"] if ok_m else None
            r_v = b1["var_bias_rms"] / b2["var_bias_rms"] if ok_v else None
            rec["hsummary"][f"ratio_{k}"] = {"mean": r_m, "var": r_v}
            fr = lambda r: f"{r:.2f}" if r is not None else "n/a (h/2 vs h/4 bias below the MC noise)"  # noqa: E731
            print(f"[hsummary] {k}: bias ratio (h vs h/2) / (h/2 vs h/4): means {fr(r_m)}, variances {fr(r_v)} (4 for an O(h^2) bias)", flush=True)
if "diag" in parts:
    # Rank-normalised, folded split R-hat, bulk / tail ESS and ESS-based Monte Carlo standard errors from the retained draws of every input
    # run; then each run against the first input (the reference): differences of means and variances per functional in units of the
    # combined MCSE, for the Fisher gradient, the field and the normalised density on the grid, and 256 latent components.
    runs = [(f, np.load(f)) for f in args.diag_inputs.split(",") if f]
    rec["diag"] = {"runs": {}, "vs_ref": {}}
    D_ = {}
    for f, z in runs:
        nm = os.path.basename(f).replace("_traces.npz", ""); D_[nm] = {}
        for grp in ("fisher", "g", "dens", "xi"):
            x = np.moveaxis(np.asarray(z[grp], np.float64).reshape(z[grp].shape[0], z[grp].shape[1], -1), 2, 0)   # (F, M, N)
            D_[nm][grp] = diag_block(x)
        o = {grp: {"rhat_max": float(d["rhat"].max()), "rhat_frac_gt_1.01": float(np.mean(d["rhat"] > 1.01)), "ess_bulk_min": float(d["ess_bulk"].min()),
                   "ess_tail_min": float(d["ess_tail"].min()), "ess_bulk_median": float(np.median(d["ess_bulk"]))} for grp, d in D_[nm].items()}
        o["chains"], o["draws"], o["kind"], o["h"] = int(z["g"].shape[0]), int(z["g"].shape[1]), str(z["kind"]), float(z["h"])
        rec["diag"]["runs"][nm] = o
        print(f"[diag] {nm} ({o['kind']}, h {o['h']:.4f}, {o['chains']} chains x {o['draws']} draws): " + "; ".join(
            f"{grp}: R-hat max {v['rhat_max']:.4f} ({100 * v['rhat_frac_gt_1.01']:.1f}% > 1.01), ESS bulk min {v['ess_bulk_min']:.0f} (median "
            f"{v['ess_bulk_median']:.0f}), tail min {v['ess_tail_min']:.0f}" for grp, v in o.items() if isinstance(v, dict)), flush=True)
    ref = os.path.basename(runs[0][0]).replace("_traces.npz", "")
    for nm in list(D_)[1:]:
        o = {}
        for grp in ("fisher", "g", "dens", "xi"):
            a, b = D_[nm][grp], D_[ref][grp]
            zm = (a["mean"] - b["mean"]) / np.sqrt(a["mcse_mean"] ** 2 + b["mcse_mean"] ** 2)
            zv = (a["var"] - b["var"]) / np.sqrt(a["mcse_var"] ** 2 + b["mcse_var"] ** 2)
            o[grp] = {"mean_z_max": float(np.abs(zm).max()), "mean_z_frac_gt2": float(np.mean(np.abs(zm) > 2)), "var_z_max": float(np.abs(zv).max()),
                      "var_z_frac_gt2": float(np.mean(np.abs(zv) > 2)), "var_rel_diff_rms": float(np.sqrt(np.mean((a["var"] / b["var"] - 1) ** 2))),
                      "mean_diff_rms_sd": float(np.sqrt(np.mean((a["mean"] - b["mean"]) ** 2 / b["var"])))}
            if grp == "fisher":
                o[grp].update(diff=(a["mean"] - b["mean"]).tolist(), z=zm.tolist(), mcse=a["mcse_mean"].tolist(), mcse_ref=b["mcse_mean"].tolist())
        rec["diag"]["vs_ref"][f"{nm}_vs_{ref}"] = o
        print(f"[diag] {nm} vs {ref}: " + "; ".join(f"{grp}: mean |z| max {v['mean_z_max']:.2f} ({100 * v['mean_z_frac_gt2']:.1f}% > 2), var |z| max "
                                                    f"{v['var_z_max']:.2f} ({100 * v['var_z_frac_gt2']:.1f}% > 2), var rel diff rms {v['var_rel_diff_rms']:.4f}"
                                                    for grp, v in o.items()) + f"; Fisher diff {np.round(o['fisher']['diff'], 3).tolist()} "
              f"(z {np.round(o['fisher']['z'], 2).tolist()})", flush=True)
if "sigma" in parts:
    # The gradient spread of Theorem 1 at the latent mode for the controlled problem: the uniform bound 2 s N max ||phi_n|| used in the theorem,
    # and, for comparison, the spread of 20 random partitions into n_b equal batches, in xi and in whitened coordinates (R^T grad).
    th = jnp.asarray([float(v) for v in args.theta.split(",")]) if args.theta else jnp.asarray([float(v) for v in args.theta0.split(",")])
    xi_s = mode(th); R, MR, mR = kron_R(xi_s, th)
    s_ = float(jnp.sqrt(jnp.sum(amps(th) ** 2))); Ph = feats(XT, th); phmax = float(jnp.max(jnp.linalg.norm(Ph, axis=1)))
    bound = 2.0 * s_ * N * phmax
    gl = jax.jit(jax.vmap(lambda i: jax.grad(lambda z: jnp.sum(nll_rows(z, th, XT[i][None], UT[i][None])))(xi_s)))(jnp.arange(N))   # (N, J, NG)
    meas, measw = [], []
    for r_ in range(20):
        perm = np.random.RandomState(r_).permutation(N)[: (N // args.n_b) * args.n_b].reshape(args.n_b, -1)
        gi = [xi_s / args.n_b + jnp.sum(gl[jnp.asarray(b_)], axis=0) for b_ in perm]
        meas.append(math.sqrt(args.n_b * sum(float(jnp.sum(g_ ** 2)) for g_ in gi)))
        measw.append(math.sqrt(args.n_b * sum(float(jnp.sum(pull(g_, R) ** 2)) for g_ in gi)))
    rec["sigma"] = {"theta": np.asarray(th).tolist(), "s": s_, "max_phi_norm": phmax, "N": N, "n_b": args.n_b, "bound": bound, "M_R": MR, "m_R": mR,
                    "extra_term_bound": math.sqrt(mR) * bound / MR, "sqrt_d": math.sqrt(J * NG), "measured_xi_mean": float(np.mean(meas)),
                    "measured_xi_max": float(np.max(meas)), "measured_whitened_mean": float(np.mean(measw)), "measured_whitened_max": float(np.max(measw))}
    print(f"[sigma] s {s_:.4f}, max ||phi_n|| {phmax:.4f}, N {N}: uniform bound 2 s N max||phi_n|| = {bound:.4g}; sqrt(m_R) bound / M_R = "
          f"{rec['sigma']['extra_term_bound']:.3g} against sqrt(d) = {math.sqrt(J * NG):.1f}; measured spread over 20 random partitions: xi coordinates "
          f"mean {np.mean(meas):.1f} (max {np.max(meas):.1f}), whitened mean {np.mean(measw):.1f} (max {np.max(measw):.1f})", flush=True)
rec["seconds"] = time.time() - t_start
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(rec, open(args.out, "w"), indent=1, default=lambda o: np.asarray(o).tolist())
print(f"[saved] {args.out} ({rec['seconds']:.0f}s)", flush=True)
