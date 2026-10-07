"""1-D BIMODAL SINUSOID dataset (data/bimodalsinus.py of the repository) in the runner's split format: x ~ U(-1, 1),
y = x +- sin(x / 0.15) + N(0, 0.1^2) with the sign drawn uniformly, so p(y | x) is an equal-weight two-component Gaussian
mixture whose modes cross wherever sin(x / 0.15) = 0. One covariate, no measurement errors: the smallest case that
exercises the whole conditional-density model (D_in = 1, so a normalizing-flow encoder is a 1 -> 1 monotone warp).

Writes datasets/sinus_test0.1_noval_raw1.npz (X z-scored by the training rows, y raw) with the runners' split rule
(seed 0, 10% test, a token 20-row validation set that the runners pool back), and prints the exact NLL of the generating
process on the test rows: the reference every model is scored against.

--subsets 400,2000,10000 also writes NESTED training subsets datasets/sinus<n>_test0.1_noval_raw1.npz: the first n rows of
RandomState(0).permutation of the 18,000 pooled training + validation rows (so every subset contains the smaller ones), the
SAME 2,000 test rows and the same x scaling as the full split, and no validation rows (the Table-1 splits of the
paper; scripts/run_sinusoid.sh).

Usage:  python tools/make_sinusoid_dataset.py [--n 20000] [--seed 42] [--subsets 400,2000,10000] [--out_dir datasets]
"""
import argparse
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__)); _ROOT = os.path.dirname(_HERE)
p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=20000)
p.add_argument("--seed", type=int, default=42, help="seed of the generating process (42 = the repository's dataset)")
p.add_argument("--test_frac", type=float, default=0.1)
p.add_argument("--name", default="sinus", help="dataset name in the output file (e.g. sinus50k for --n 50000, so the default split is not overwritten)")
p.add_argument("--subsets", default="", help="comma-separated sizes of nested training subsets to write as well (e.g. 400,2000,10000); empty = none")
p.add_argument("--out_dir", default=os.path.join(_ROOT, "datasets"))
p.add_argument("--split_seed", type=int, default=0, help="seed of the test split and of the subset order (0 = the default split; > 0 adds _seed<s> "
               "to the file names); the generated data (--seed) is the same")
args = p.parse_args()

SCALE, NOISE = 0.15, 0.1
rng = np.random.default_rng(args.seed)
X = rng.uniform(-1.0, 1.0, size=(args.n, 1))
shift = np.sin(X[:, 0] / SCALE)
comp = rng.integers(0, 2, size=args.n)
y = np.where(comp == 0, X[:, 0] + shift, X[:, 0] - shift) + rng.normal(0.0, NOISE, size=args.n)

n = args.n; rs = np.random.RandomState(args.split_seed); perm = rs.permutation(n); n_te = int(round(args.test_frac * n))
te, rest = perm[:n_te], perm[n_te:]; va, tr = rest[:20], rest[20:]
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
Xs = (X - mu) / sd
SFX = f"_test{args.test_frac:g}_noval" + (f"_seed{args.split_seed}" if args.split_seed else "")
out = os.path.join(args.out_dir, f"{args.name}{SFX}_raw1.npz")
os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez(out, X_tr=Xs[tr], y_tr=y[tr], X_va=Xs[va], y_va=y[va], X_te=Xs[te], y_te=y[te], x_mu=mu, x_sd=sd, scale=SCALE, noise=NOISE)   # x = Xs * x_sd + x_mu

xte = X[te, 0]; sh = np.sin(xte / SCALE)                                                  # exact NLL of the generating process
dens = 0.5 * (np.exp(-0.5 * ((y[te] - (xte + sh)) / NOISE) ** 2) + np.exp(-0.5 * ((y[te] - (xte - sh)) / NOISE) ** 2)) / (NOISE * np.sqrt(2 * np.pi))
print(f"{args.name}: {n} rows, train {len(tr)} / val {len(va)} / test {len(te)}, D=1; y range [{y.min():.3f}, {y.max():.3f}]; "
      f"TRUE NLL on the test rows {float(-np.mean(np.log(dens))):+.4f} (the attainable optimum) -> {out}", flush=True)

if args.subsets:                                                                          # nested training subsets, same test rows
    pool = np.concatenate([tr, va]); order = np.random.RandomState(args.split_seed).permutation(len(pool))
    for m in [int(v) for v in args.subsets.split(",")]:
        assert m <= len(pool), f"subset {m} > {len(pool)} pooled training rows"
        sub = pool[order[:m]]
        o = os.path.join(args.out_dir, f"{args.name}{m}{SFX}_raw1.npz")
        np.savez(o, X_tr=Xs[sub], y_tr=y[sub], X_va=Xs[va][:0], y_va=y[va][:0], X_te=Xs[te], y_te=y[te], x_mu=mu, x_sd=sd, scale=SCALE, noise=NOISE)
        print(f"  nested subset: train {m} / val 0 / test {len(te)} -> {o}", flush=True)
