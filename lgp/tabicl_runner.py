"""TabICL (v2 regressor, pip `tabicl`) baseline on the shared split file (see common_data.py), scored EXACTLY against the model's own
predictive distribution: 999 Vincentized quantiles -> QuantileDistribution (monotone spline, exponential tails) gives log_prob, cdf,
crps and mean analytically; CDE loss on a 400-point grid; photo-z trio from the median quantile.
The training context is every training row by default (--n_train_max caps it with a seed-0 subsample). The context is encoded once at fit
time (--kv_cache repr: cached column-embedding projections and row representations), the test rows are predicted in chunks of --pred_chunk
rows, and each chunk is scored on the GPU, so large test sets (DESI: 434k rows) fit in memory.
"""
import argparse
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from common_data import load_split, report  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("dataset", help="label for the output")
p.add_argument("--target_npz", required=True, help="split file (X_tr, y_tr, X_va, y_va, X_te, y_te)")
p.add_argument("--n_train_max", type=int, default=0, help="cap on the training context (seed-0 subsample); 0 = all rows")
p.add_argument("--n_estimators", type=int, default=8, help="TabICL ensemble size (library default 8)")
p.add_argument("--device", default="auto", help="auto = cuda when available")
p.add_argument("--kv_cache", default="repr", choices=["none", "kv", "repr"], help="TabICL fit-time cache of the context (repr: ~24x smaller than kv)")
p.add_argument("--pred_chunk", type=int, default=8192, help="test rows per predict call")
p.add_argument("--tail", default="exp", choices=["exp", "gpd"], help="tail extrapolation of the quantile distribution")
p.add_argument("--save_quantiles", default="", help="optional .npz to store the 999 test quantiles")
p.add_argument("--out", default="", help="JSON summary file")
args = p.parse_args()
t_start = time.time()

_d = load_split(args.target_npz, n_train_max=args.n_train_max)
X_tr, y_tr = _d["train"]
X_te, y_te = _d["test"]

import torch  # noqa: E402
from tabicl import TabICLRegressor  # noqa: E402
from tabicl._model.quantile_dist import QuantileDistribution  # noqa: E402

dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"{args.dataset}: context {X_tr.shape} (of {_d['n_full_train']}) test {X_te.shape}; TabICL regressor, {args.n_estimators} estimators, "
      f"kv_cache {args.kv_cache}, device {dev}", flush=True)
t0 = time.time()
reg = TabICLRegressor(n_estimators=args.n_estimators, device=dev, kv_cache=(False if args.kv_cache == "none" else args.kv_cache))
reg.fit(X_tr, y_tr)
print(f"  fit: {time.time() - t0:.0f}s; checkpoint {reg.checkpoint_version}", flush=True)

zg = np.linspace(y_te.min() - 0.15 * np.ptp(y_te), y_te.max() + 0.15 * np.ptp(y_te), 400)          # CDE loss: int p^2 on a grid (400 pts)
dz = zg[1] - zg[0]
logp, cdf, crps, mean, mean_lib, int_p2, median, qs = ([] for _ in range(8))
t1 = time.time(); n = len(y_te); n_ch = -(-n // args.pred_chunk)
for c, s0 in enumerate(range(0, n, args.pred_chunk)):
    out = reg.predict(X_te[s0:s0 + args.pred_chunk], output_type=["raw_quantiles", "mean"])
    q = np.asarray(out["raw_quantiles"], np.float64)                                               # (rows, 999), original y units
    mean_lib.append(np.asarray(out["mean"], np.float64)); median.append(q[:, (q.shape[1] - 1) // 2])  # the 0.5 quantile (999 levels -> index 499)
    if args.save_quantiles:
        qs.append(q.astype(np.float32))
    dist = QuantileDistribution(torch.tensor(q, dtype=torch.float64, device=dev), tail_type=args.tail)
    yt = torch.tensor(y_te[s0:s0 + args.pred_chunk], dtype=torch.float64, device=dev)
    with torch.no_grad():
        logp.append(dist.log_prob(yt).cpu().numpy()); cdf.append(dist.cdf(yt).cpu().numpy())
        crps.append(dist.crps(yt).cpu().numpy()); mean.append(dist.mean().cpu().numpy())
        ip2 = torch.zeros_like(yt); prev = None
        for z in zg:
            d = torch.exp(dist.log_prob(torch.full_like(yt, float(z))))
            if prev is not None:
                ip2 += 0.5 * (d ** 2 + prev ** 2) * dz
            prev = d
        int_p2.append(ip2.cpu().numpy())
    if (c + 1) % max(1, n_ch // 10) == 0 or c + 1 == n_ch:
        print(f"    {min(s0 + args.pred_chunk, n)}/{n} test rows, running NLL {-np.concatenate(logp).mean():+.4f} ({time.time() - t1:.0f}s)", flush=True)
logp, cdf, crps, mean, mean_lib, int_p2, median = (np.concatenate(a) for a in (logp, cdf, crps, mean, mean_lib, int_p2, median))
cde = float(np.mean(int_p2 - 2.0 * np.exp(logp)))
from algorithms.calibration_metrics import photoz_trio  # noqa: E402
pz = photoz_trio(median, y_te)
rmse = float(np.sqrt(np.mean((mean - y_te) ** 2)))
rmse_lib = float(np.sqrt(np.mean((mean_lib - y_te) ** 2)))
nll = float(-np.mean(logp))
ks = float(np.max(np.abs(np.sort(cdf) - np.arange(1, len(cdf) + 1) / len(cdf))))
cov90 = float(np.mean((cdf >= 0.05) & (cdf <= 0.95)))
print(f"TabICL [{reg.checkpoint_version}, {args.n_estimators} estimators] on {args.dataset}:")
print(f"  RMSE {rmse:.4f}  NLL {nll:+.4f}  CRPS {float(np.mean(crps)):+.4f}  PIT_KS {ks:+.4f}  coverage_90 {cov90:+.4f}   "
      f"[exact quantile distribution: 999 levels, {args.tail} tails; RMSE of the library mean {rmse_lib:.4f}; total {time.time() - t0:.0f}s]")
print(f"  CDE {cde:+.4f} (grid-400)  photo-z[dz/(1+y), median]: bias {pz['pz_bias']:+.5f} (median {pz['pz_bias_median']:+.5f})  NMAD {pz['pz_nmad']:.5f}  "
      f"outlier(>0.15) {pz['pz_outlier']:.4f}")
if args.save_quantiles:
    np.savez(args.save_quantiles, quantiles=np.concatenate(qs), y_te=y_te, mean=mean)
report(args.out, "tabicl2", args.dataset, len(y_tr), len(y_te),
       {"nll": nll, "rmse": rmse, "crps": float(np.mean(crps)), "cde": cde, "pit_ks": ks, "pz_bias": pz["pz_bias"], "pz_nmad": pz["pz_nmad"], "pz_outlier": pz["pz_outlier"]},
       time.time() - t_start, {"checkpoint": str(reg.checkpoint_version), "n_estimators": args.n_estimators, "coverage_90": cov90, "kv_cache": args.kv_cache})
print("done", flush=True)
