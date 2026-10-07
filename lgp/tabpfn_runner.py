"""TabPFN-3 baseline on the shared split file (see common_data.py), scored EXACTLY against its native bar-distribution predictive
(piecewise-constant density on the 5000 bars, piecewise-linear CDF, closed-form CRPS, exact PIT, CDE loss, photo-z trio).
Default checkpoint: checkpoints/tabpfn-v3-regressor-v3_default.ckpt (tools/download_tabpfn_weights.sh). Needs `pip install tabpfn torch`.
The training context is capped at --n_train_max rows (default 100k, the model's practical limit; seed-0 subsample).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from common_data import load_split, report  # noqa: E402
from algorithms.calibration_metrics import photoz_trio  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("dataset", help="label for the output")
p.add_argument("--target_npz", required=True, help="split file (X_tr, y_tr, X_va, y_va, X_te, y_te)")
p.add_argument("--n_train_max", type=int, default=100_000, help="cap on the training context (seed-0 subsample); 0 = all rows")
p.add_argument("--log_y", action="store_true", help="fit and score in log-y units")
p.add_argument("--ckpt", default=os.path.join(_HERE, "checkpoints", "tabpfn-v3-regressor-v3_default.ckpt"))
p.add_argument("--model_version", default="v3", choices=["v3", "v3.5", "v3.5-fast"], help="v3: the checkpoint file at --ckpt; v3.5 / v3.5-fast: the package's "
               "version selection (weights fetched to ~/.cache/tabpfn after the one-time licence acceptance; needs TABPFN_TOKEN in a non-interactive shell)")
p.add_argument("--device", default="auto", help="'cuda', 'cpu' or 'auto'")
p.add_argument("--pred_chunk", type=int, default=8192, help="test rows per predict call (the full bar output of all rows at once needs GBs)")
p.add_argument("--fit_mode", default="auto", choices=["auto", "fit_preprocessors", "fit_with_cache"],
               help="fit_with_cache: encode the training context ONCE (TabPFN-3.5's explicit KV cache, int8: ~1.4 GB per estimator for 450k rows) and reuse "
               "it for every test chunk; fit_preprocessors: re-encode the context per predict call. auto = fit_with_cache for v3.5, fit_preprocessors for v3")
p.add_argument("--ignore_limits", action="store_true", help="ignore_pretraining_limits=True: allow contexts beyond the 1M rows (and the feature count) TabPFN was pretrained for")
p.add_argument("--memory_saving", default="auto", choices=["auto", "true", "false"], help="TabPFN memory_saving_mode (batches the large internal computations)")
p.add_argument("--cache_on_cpu", action="store_true", help="fit_with_cache: keep the key-value cache in host memory (keep_cache_on_device=False)")
p.add_argument("--kv_cache_precision", default="int8", choices=["auto", "int8", "fp8"], help="precision of the cached keys/values under fit_with_cache")
p.add_argument("--gp_val_frac", type=float, default=0.0, help="drop the SAME validation rows the GP runner holds out with --val_frac (seed --gp_es_seed), so the context equals the GP's training rows")
p.add_argument("--gp_es_seed", type=int, default=0)
p.add_argument("--p_floor", type=float, default=-1.0, help="floor on a bar's probability when evaluating the DENSITY at y (NLL, CDE): TabPFN maps every "
               "ensemble member onto the shared borders by differencing a float32 CDF, so tail bars below its resolution come out EXACTLY 0 (log 0 = -inf) or one "
               "rounding step; -1 = auto: one float32 step near 1 averaged over the fitted ensemble, 2^-24 / n_estimators_ (2^-27 for 8 members); 0 = no floor")
p.add_argument("--stable_obs", action="store_true", help="also recompute, in float64 log space from every member's own logits, the mass of the shared "
               "bar holding each test observation (TabPFN maps the members onto the shared bars by differencing a float32 CDF); reports the "
               "NLL with these masses in place of TabPFN's (same predictor, stable arithmetic) and the per-object changes")
p.add_argument("--save_rows", action="store_true", help="save per-test-row exact metrics (nll, int p^2, pit, crps, median) as <out>_rows.npz")
p.add_argument("--out", default="", help="JSON summary file")
args = p.parse_args()
t_start = time.time()

_d = load_split(args.target_npz, n_train_max=args.n_train_max)
X_tr, y_tr = _d["train"]
X_te, y_te = _d["test"]
if args.gp_val_frac > 0:                                                                  # spectral_runner_full.py's split: permutation(seed) of the pooled rows, first round(frac n) = validation
    _nv = int(round(args.gp_val_frac * len(y_tr)))
    _keep = np.random.RandomState(args.gp_es_seed).permutation(len(y_tr))[_nv:]
    X_tr, y_tr = X_tr[_keep], y_tr[_keep]
    print(f"  context = the GP's training rows: {_nv} validation rows (--val_frac {args.gp_val_frac}, seed {args.gp_es_seed}) dropped", flush=True)
if args.log_y:
    y_tr, y_te = np.log(y_tr), np.log(y_te)
print(f"{args.dataset}{' (log-y)' if args.log_y else ''}: context n={len(y_tr)} (of {_d['n_full_train']}), test n={len(y_te)}, D={X_tr.shape[1]}", flush=True)

import torch  # noqa: E402
from tabpfn import TabPFNRegressor  # noqa: E402

dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
fit_mode = args.fit_mode if args.fit_mode != "auto" else ("fit_preprocessors" if args.model_version == "v3" else "fit_with_cache")
_fit_kw = {"fit_mode": fit_mode, **({"kv_cache_precision": args.kv_cache_precision} if fit_mode == "fit_with_cache" else {}),
           **({"ignore_pretraining_limits": True} if args.ignore_limits else {}),
           **({"memory_saving_mode": args.memory_saving == "true"} if args.memory_saving != "auto" else {}),
           **({"keep_cache_on_device": False} if (args.cache_on_cpu and fit_mode == "fit_with_cache") else {})}
if args.model_version == "v3":
    model = TabPFNRegressor(model_path=args.ckpt, device=dev, **_fit_kw)
else:
    from tabpfn.constants import ModelVersion  # noqa: E402
    model = TabPFNRegressor.create_default_for_version({"v3.5": ModelVersion.V3_5, "v3.5-fast": ModelVersion.V3_5_FAST}[args.model_version], device=dev, **_fit_kw)
    print(f"  TabPFN {args.model_version}: {os.path.basename(str(model.model_path))}, n_estimators {model.n_estimators}", flush=True)
print(f"  fit_mode {fit_mode}" + (f" (kv cache {args.kv_cache_precision})" if fit_mode == "fit_with_cache" else "") + f"; regressor arguments {_fit_kw}", flush=True)
t_fit = time.time()
model.fit(X_tr, y_tr)
print(f"  fit ({'context encoded and cached' if fit_mode == 'fit_with_cache' else 'preprocessors only'}): {time.time() - t_fit:.0f}s", flush=True)

# ---- --stable_obs: per member, the shared-bar mass at the observation from the member's logits, in float64 log space ----
STABLE = {"idx": None, "logm": [], "n_long": 0}
if args.stable_obs:
    import tabpfn.regressor as _tr
    _orig_translate = _tr.translate_probs_across_borders
    assert not getattr(model, "average_before_softmax", False), "--stable_obs assumes average_before_softmax = False"

    def _stable_mass(logits, frm, to, idx, span=64):
        """log of the probability that a member (logits over the bars frm) puts on the shared bar [to[i], to[i+1]], i = idx per row:
        exact overlap of the two bar sets, summed in log space (no CDF differencing)."""
        L = torch.log_softmax(logits.to(torch.float64), dim=-1)                          # (n, nb)
        f = frm.to(torch.float64); t = to.to(torch.float64); nb = f.shape[0] - 1; w = torch.clamp(f[1:] - f[:-1], min=1e-300)
        lo, hi = t[idx], t[idx + 1]
        k1 = torch.clamp(torch.searchsorted(f, lo, right=True) - 1, 0, nb - 1); k2 = torch.clamp(torch.searchsorted(f, hi, right=True) - 1, 0, nb - 1)
        s1 = torch.clamp((lo - f[k1]) / w[k1], 0.0, 1.0); s2 = torch.clamp((hi - f[k2]) / w[k2], 0.0, 1.0)
        r = torch.arange(L.shape[0], device=L.device)
        same = k1 == k2
        neg = torch.tensor(-torch.inf, dtype=torch.float64, device=L.device)
        part1 = torch.where(same, L[r, k1] + torch.log(torch.clamp(s2 - s1, min=0.0)), L[r, k1] + torch.log(torch.clamp(1.0 - s1, min=0.0)))
        part3 = torch.where(same, neg, L[r, k2] + torch.log(torch.clamp(s2, min=0.0)))
        mid_idx = k1[:, None] + 1 + torch.arange(span, device=L.device)[None, :]
        mid_ok = mid_idx < k2[:, None]
        mid = torch.logsumexp(torch.where(mid_ok, L.gather(1, torch.clamp(mid_idx, max=nb - 1)), neg), dim=1)
        long_ = (k2 - k1 - 1) > span
        if bool(long_.any()):                                                            # long spans: the rest of the middle sum by cumsum
            STABLE["n_long"] += int(long_.sum())
            P = torch.exp(L); C = torch.cat([torch.zeros_like(P[:, :1]), torch.cumsum(P, dim=1)], dim=1)
            rest = (C[r, k2] - C[r, torch.clamp(k1 + 1 + span, max=nb)]).clamp_min(0.0)
            mid = torch.where(long_, torch.logaddexp(mid, torch.log(rest)), mid)
        out = torch.logsumexp(torch.stack([part1, mid, part3]), dim=0)
        out = torch.where(lo >= f[-1], neg, torch.where(hi <= f[0], neg, out))          # outside the member's support: no mass
        return out

    def _patched_translate(logits, *, frm, to, **kw):
        res = _orig_translate(logits, frm=frm, to=to, **kw)
        idx = STABLE["idx"]
        if idx is not None:
            lg = logits.reshape(-1, logits.shape[-1])
            assert lg.shape[0] == idx.shape[0], (lg.shape, idx.shape)
            STABLE["cur"].append(_stable_mass(lg, frm.to(lg.device), to.to(lg.device), idx.to(lg.device)))
        return res
    _tr.translate_probs_across_borders = _patched_translate
    _o1 = model.predict(X_te[:1], output_type="full")                                     # the shared borders (raw y units) -> bar index of every y
    _bd0 = _o1["criterion"].borders
    _bd0 = (_bd0.detach().cpu().numpy() if isinstance(_bd0, torch.Tensor) else np.asarray(_bd0)).flatten().astype(np.float64)
    STABLE["bar"] = np.clip(np.searchsorted(_bd0, y_te, side="right") - 1, 0, len(_bd0) - 2)

# ---- predictive of the test set in row chunks (the full output of all rows at once needs several GB per estimator) ----
CH = args.pred_chunk
t_pred = time.time()
logits_chunks, mean_chunks, borders = [], [], None
for a0 in range(0, len(y_te), CH):
    if args.stable_obs:
        STABLE["idx"] = torch.as_tensor(STABLE["bar"][a0:a0 + CH], dtype=torch.long); STABLE["cur"] = []
    out = model.predict(X_te[a0:a0 + CH], output_type="full")
    if args.stable_obs:
        _m = torch.stack(STABLE["cur"])                                                   # (members (x repeated calls), n)
        STABLE["logm"].append((torch.logsumexp(_m, dim=0) - math.log(_m.shape[0])).cpu().numpy()); STABLE["idx"] = None
    lg = out["logits"]
    lg = lg if isinstance(lg, torch.Tensor) else torch.as_tensor(np.asarray(lg))
    logits_chunks.append(lg.detach().to(dev, torch.float32))
    mean_chunks.append(np.asarray(out["mean"] if "mean" in out else model.predict(X_te[a0:a0 + CH], output_type="mean")).reshape(-1))
    if borders is None:
        bd = out["criterion"].borders
        borders = (bd.detach().cpu().numpy() if isinstance(bd, torch.Tensor) else np.asarray(bd)).flatten().astype(np.float64)
mean_pred = np.concatenate(mean_chunks)
print(f"  predicted {len(y_te)} test rows in chunks of {CH} ({time.time() - t_pred:.0f}s); {len(borders) - 1} bars", flush=True)
rmse = float(np.sqrt(np.mean((mean_pred - y_te) ** 2)))


# ---- EXACT metrics from the bar distribution (piecewise-constant density, piecewise-linear CDF), in torch on the GPU ----
def exact_bar_metrics_torch(logits_list, borders, y, device, p_floor=0.0):
    """Per test row: NLL, CRPS, PIT = F(y), int p^2 and the median, all exact for the bar distribution (density P_j / w_j on bar j,
    CDF linear within bars), computed in float64 on `device` chunk by chunk."""
    bd = torch.as_tensor(borders, dtype=torch.float64, device=device)
    bw = torch.clamp(bd[1:] - bd[:-1], min=1e-12)
    B = bw.shape[0]
    kk = torch.arange(B, device=device)[None, :]

    def seg(Fa, Fz, c, length):                                                          # int over a segment where F goes linearly Fa -> Fz
        d = Fz - Fa
        lin = (Fa - c) ** 2 * length
        cub = ((Fz - c) ** 3 - (Fa - c) ** 3) / (3.0 * torch.where(d.abs() > 1e-12, d, torch.ones_like(d))) * length
        return torch.where(d.abs() > 1e-12, cub, lin)

    outs = {k: [] for k in ("nll", "crps", "pit", "ip2", "median", "logS", "pj")}
    pos = 0
    for lg in logits_list:
        for a0 in range(0, lg.shape[0], 4096):
            L = lg[a0:a0 + 4096].to(torch.float64)
            P = torch.softmax(L, dim=-1)                                                  # (n, B) bar probabilities
            yy = torch.as_tensor(y[pos:pos + L.shape[0]], dtype=torch.float64, device=device); pos += L.shape[0]
            n = P.shape[0]; rows = torch.arange(n, device=device)
            Fb = torch.cat([torch.zeros((n, 1), dtype=torch.float64, device=device), torch.cumsum(P, dim=1)], dim=1)   # CDF at borders
            j = torch.clamp(torch.searchsorted(bd, yy, right=True) - 1, 0, B - 1)         # bar containing y
            Pj = P[rows, j]
            dens = torch.clamp(Pj, min=p_floor) / bw[j]                                 # float32 tail resolution of TabPFN's CDF differencing
            Fy = Fb[rows, j] + Pj * (yy - bd[j]) / bw[j]
            F0, F1 = Fb[:, :-1], Fb[:, 1:]
            left = seg(F0, F1, 0.0, bw[None, :]); right = seg(F0, F1, 1.0, bw[None, :])
            tot = torch.sum(torch.where(kk < j[:, None], left, torch.zeros_like(left)) + torch.where(kk > j[:, None], right, torch.zeros_like(right)), dim=1)
            tot = tot + seg(Fb[rows, j], Fy, 0.0, yy - bd[j]) + seg(Fy, Fb[rows, j + 1], 1.0, bd[j + 1] - yy)
            k = torch.clamp(torch.searchsorted(Fb, torch.full((n, 1), 0.5, dtype=torch.float64, device=device)).squeeze(1), 1, B)   # first border with F >= 1/2
            Fk0, Fk1 = Fb[rows, k - 1], Fb[rows, k]
            med = bd[k - 1] + (0.5 - Fk0) / torch.clamp(Fk1 - Fk0, min=1e-300) * bw[k - 1]
            outs["nll"].append(-torch.log(torch.clamp(dens, min=1e-300))); outs["crps"].append(tot); outs["pit"].append(Fy)
            outs["ip2"].append(torch.sum(P ** 2 / bw[None, :], dim=1)); outs["median"].append(med)
            outs["logS"].append(torch.log(torch.sum(torch.clamp(P, min=p_floor), dim=1))); outs["pj"].append(Pj)   # renormaliser of the floored bars
    return {k: torch.cat(v).cpu().numpy() for k, v in outs.items()}


t_sc = time.time()
_n_est = getattr(model, "n_estimators_", None) or (model.n_estimators if isinstance(getattr(model, "n_estimators", None), int) else 8)
P_FLOOR = (2.0 ** -24 / _n_est) if args.p_floor < 0 else args.p_floor
_ex = exact_bar_metrics_torch(logits_chunks, borders, y_te, dev, P_FLOOR)
nll_ex_i, crps_ex_i, pit_ex, median_ex = _ex["nll"], _ex["crps"], _ex["pit"], _ex["median"]
nll_ex, crps_ex = float(nll_ex_i.mean()), float(crps_ex_i.mean())
_ex0 = exact_bar_metrics_torch(logits_chunks, borders, y_te, dev, 0.0)["nll"]            # unfloored, only to count the affected rows
_n_zero = int(np.sum(_ex0 > 600.0))
print(f"  bar-probability floor {P_FLOOR:.3e} (= 2^-24 / {_n_est} estimators, TabPFN's float32 CDF-differencing resolution): {_n_zero} of {len(y_te)} "
      f"test rows had EXACTLY zero bar probability at y; their NLL is now {np.round(nll_ex_i[_ex0 > 600.0], 2).tolist() if _n_zero else []} "
      f"(was 690.8 = the 1e-300 clip); mean NLL unfloored {float(np.mean(np.minimum(_ex0, 690.7755))):+.4f}", flush=True)
_logS = _ex["logS"]; _near = int(np.sum(_ex["pj"] < 100.0 * P_FLOOR)) if P_FLOOR > 0 else 0
print(f"  floored-bar renormaliser log S = log sum_b max(P_b, floor): mean {_logS.mean():.2e}, max {_logS.max():.2e}; NLL with the renormalised "
      f"floored density {nll_ex + float(_logS.mean()):+.6f} (reported {nll_ex:+.6f}); {_near} test rows have P at y below 100 floor steps "
      f"(within the float32 resolution of TabPFN's CDF differencing), contributing {float(np.sum(nll_ex_i[_ex['pj'] < 100.0 * P_FLOOR])) / len(y_te):+.5f} to the mean NLL", flush=True)
cde_ex = float(np.mean(_ex["ip2"] - 2.0 * np.exp(-nll_ex_i)))                                    # exact: int p^2 = sum_j P_j^2 / w_j
pz = photoz_trio(median_ex, y_te)
ks_ex = float(np.max(np.abs(np.sort(pit_ex) - np.arange(1, len(pit_ex) + 1) / len(pit_ex))))
cov90_ex = float(np.mean((pit_ex >= 0.05) & (pit_ex <= 0.95)))
print(f"  exact-bar scoring of {len(y_te)} rows on {dev} in {time.time() - t_sc:.1f}s", flush=True)
_ckpt_name = os.path.basename(args.ckpt) if args.model_version == "v3" else f"{args.model_version} ({os.path.basename(str(model.model_path))})"
print(f"TabPFN [{_ckpt_name}] on {args.dataset}"
      f"{' (log-y units)' if args.log_y else ''}:")
print(f"  RMSE {rmse:.4f}  NLL {nll_ex:+.4f}  CRPS {crps_ex:+.4f}  PIT_KS {ks_ex:+.4f}  coverage_90 {cov90_ex:+.4f}   [exact bar distribution: "
      f"{len(borders) - 1} bins, borders [{borders[0]:.3g}, {borders[-1]:.3g}]]")
print(f"  CDE {cde_ex:+.4f}  photo-z[dz/(1+y), median]: bias {pz['pz_bias']:+.5f} (median {pz['pz_bias_median']:+.5f})  NMAD {pz['pz_nmad']:.5f}  "
      f"outlier(>0.15) {pz['pz_outlier']:.4f}   [exact bar distribution]")
report(args.out, "tabpfn3" if args.model_version == "v3" else "tabpfn" + args.model_version.replace("v", "").replace("-", "_"), args.dataset, len(y_tr), len(y_te),
       {"nll": nll_ex, "rmse": rmse, "crps": crps_ex, "cde": cde_ex, "pit_ks": ks_ex, "pz_bias": pz["pz_bias"], "pz_nmad": pz["pz_nmad"], "pz_outlier": pz["pz_outlier"]},
       time.time() - t_start, {"checkpoint": _ckpt_name, "coverage_90": cov90_ex, "fit_mode": fit_mode})
if args.stable_obs:
    # the same predictor with the observation's bar mass from the stable computation: the logits of the other bars are TabPFN's (their
    # softmax normaliser is dominated by the bulk, which float32 resolves); unfloored, so no row can sit on the floor
    _lm = np.concatenate(STABLE["logm"]); _pos = 0
    _t = getattr(model, "ensemble_softmax_temperature_", 1.0)
    for lg in logits_chunks:                                                             # in place: the reported scores are already computed
        n_ = lg.shape[0]
        lg[torch.arange(n_, device=lg.device), torch.as_tensor(STABLE["bar"][_pos:_pos + n_], device=lg.device)] = \
            torch.as_tensor(_lm[_pos:_pos + n_] / _t, dtype=lg.dtype, device=lg.device)
        _pos += n_
    _st = exact_bar_metrics_torch(logits_chunks, borders, y_te, dev, 0.0)
    d_i = _st["nll"] - nll_ex_i                                                         # stable minus reported, per object
    _flag = _ex["pj"] < 100.0 * P_FLOOR
    _ctl = np.random.RandomState(0).choice(np.where(~_flag)[0], size=min(1000, int((~_flag).sum())), replace=False)
    STAB = {"nll_reported": nll_ex, "nll_stable": float(_st["nll"].mean()), "n_flagged": int(_flag.sum()),
            "flagged_mean_change": float(d_i[_flag].mean()) if _flag.any() else 0.0, "max_abs_change": float(np.abs(d_i).max()),
            "max_abs_change_flagged": float(np.abs(d_i[_flag]).max()) if _flag.any() else 0.0,
            "max_abs_change_unflagged": float(np.abs(d_i[~_flag]).max()), "control_max_abs_change": float(np.abs(d_i[_ctl]).max()),
            "n_rows_changed_gt_1e-3": int(np.sum(np.abs(d_i) > 1e-3)), "n_long_spans": STABLE["n_long"],
            "ensemble_softmax_temperature": float(getattr(model, "ensemble_softmax_temperature_", 1.0))}
    print(f"  [stable obs] mean NLL reported {nll_ex:+.6f} -> stable {STAB['nll_stable']:+.6f} (change {STAB['nll_stable'] - nll_ex:+.2e}); "
          f"{STAB['n_flagged']} flagged rows (P at y < 100 floor steps): mean change {STAB['flagged_mean_change']:+.4f}, max |change| "
          f"{STAB['max_abs_change_flagged']:.4f}; unflagged max |change| {STAB['max_abs_change_unflagged']:.2e} (control sample {STAB['control_max_abs_change']:.2e}); "
          f"{STAB['n_rows_changed_gt_1e-3']} rows change by > 1e-3; {STAB['n_long_spans']} long spans", flush=True)
    if args.out:
        _js = json.load(open(args.out)); _js["stable_obs"] = STAB; json.dump(_js, open(args.out, "w"), indent=1)
        np.savez(args.out.replace(".json", "_stable_rows.npz"), nll_reported=nll_ex_i, nll_stable=_st["nll"], flagged=_flag, y_te=np.asarray(y_te))
if args.save_rows and args.out:
    np.savez(args.out.replace(".json", "_rows.npz"), nll=np.asarray(nll_ex_i), ip2=np.asarray(_ex["ip2"]), pit=np.asarray(pit_ex), crps=np.asarray(crps_ex_i),
             median=np.asarray(median_ex), y_te=np.asarray(y_te))
    print(f"  per-row metrics saved to {args.out.replace('.json', '_rows.npz')}", flush=True)
print("done", flush=True)
