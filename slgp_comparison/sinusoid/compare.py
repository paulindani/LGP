"""Bimodal sinusoid: our vanilla GP vs SLGP on seeds 42-45 x n = 400, 2,000, 10,000 (2,000 test rows per seed), against the TRUE density
p0(y | x) = 0.5 N(y; x + sin(x / 0.15), 0.1^2) + 0.5 N(y; x - sin(x / 0.15), 0.1^2).

Every SLGP fit uses the exact basis scheme (the model that is fitted is the model that is scored), selected by the extended held-out search
(sinusoid/run_slgp.py). Per (model, seed, n), from the runners' exports (common_data.save_pred: per-row log density, PIT, CRPS; the CDF
on the split's shared y grid) and JSON:
  NLL, CRPS, RMSE, PIT-KS, CDE loss; held-out excess NLL = NLL - NLL of p0 on the same rows (a finite-sample score; for the
  bounded-support SLGP it is not an estimate of a finite population KL divergence, which is infinite against the Gaussian-mixture truth);
  the number of test rows outside the SLGP support; binned squared Hellinger distance to p0 per test input,
  H2_bin = 1 - sum_b sqrt(P_b Q_b) over the bins of the shared grid plus the two tails (convention H2 = 1/2 int (sqrt p - sqrt q)^2;
  binning can only lower it), averaged over the test inputs, also on every 2nd and 4th grid point (coarsening check);
  the fit's wall time; the SLGP scorer's grid refinement (1,401 vs 2,801 / 5,601 response points), the Laplace Hessian / whitening check
  and the NUTS diagnostics recorded by slgp_runner.py --checks; a NUTS fit whose coefficient R-hat exceeds 1.05 is not averaged
  (listed under unconverged_nuts).
Tables: mean +- sd over the seeds per (model, n); paired NLL differences against our GP per seed.
Writes reported/sinusoid_summary.json and reported/sinusoid_table.tex.
Usage: python sinusoid/compare.py
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import norm

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "common"))
from metrics import pit_ks  # noqa: E402
from paths import REPORTED as REP, RUNS  # noqa: E402
SEEDS, NS = (42, 43, 44, 45), (400, 2000, 10000)
SCALE, NOISE = 0.15, 0.1
MODELS = [("gp", "LGP, stationary", "gp/vanilla_s{s}_n{n}"),
          ("slgp_heur", "SLGP, package defaults, MAP", "slgp/heur_map_s{s}_n{n}"),
          ("slgp_map", "SLGP, tuned, MAP", "slgp/tuned_map_s{s}_n{n}"),
          ("slgp_laplace", "SLGP, tuned, Laplace", "slgp/tuned_laplace_s{s}_n{n}"),
          ("slgp_nuts", "SLGP, tuned, NUTS", "slgp/tuned_mcmc_s{s}_n{n}")]


def split(s, n):
    z = np.load(os.path.join(RUNS, "data", "sinusoid", f"seed{s}", f"sinus{n}_test0.1_noval_raw1.npz"))
    return z["X_te"][:, 0] * z["x_sd"][0] + z["x_mu"][0], z["y_te"]


def true_cdf(x, g):
    sh = np.sin(x / SCALE)[:, None]
    return 0.5 * (norm.cdf((g[None, :] - (x[:, None] + sh)) / NOISE) + norm.cdf((g[None, :] - (x[:, None] - sh)) / NOISE))


def true_logpdf(x, y):
    sh = np.sin(x / SCALE)
    return np.log(0.5 * (norm.pdf(y, x + sh, NOISE) + norm.pdf(y, x - sh, NOISE)))


def hellinger2(F, F0):
    """Per row 1 - sum sqrt(p q) over the grid's bins plus the two tails; F, F0: (n, G) CDFs on the same grid."""
    p = np.concatenate([F[:, :1], np.diff(F, axis=1), 1.0 - F[:, -1:]], axis=1).clip(0.0, None)
    q = np.concatenate([F0[:, :1], np.diff(F0, axis=1), 1.0 - F0[:, -1:]], axis=1).clip(0.0, None)
    return 1.0 - np.sqrt(p * q).sum(1)


def done_seconds(tmpl, s, n):
    """Wall time of the job from the queue record (scripts/gpu_queue.py: <state>/<name>.done), else None."""
    name = os.path.basename(tmpl.format(s=s, n=n))
    for f in glob.glob(os.path.join(RUNS, "*_state", f"*{name}*.done")) + glob.glob(os.path.join(RUNS, "sinusoid", "*", "jobs", f"{name}.json")):
        try:
            t = open(f).read()
            return float(json.loads(t)["wall_seconds"]) if f.endswith(".json") else float(t.split("seconds")[1])
        except Exception:  # noqa: BLE001
            pass
    return None


RHAT_MAX = 1.05                                                                           # NUTS fits above this coefficient R-hat are excluded
cells, truth, unconverged = {}, {}, {}
for s in SEEDS:
    for n in NS:
        x, y = split(s, n)
        truth[(s, n)] = float(-true_logpdf(x, y).mean())
        for key, label, tmpl in MODELS:
            f = os.path.join(RUNS, "sinusoid", tmpl.format(s=s, n=n) + "_pred.npz")
            if not os.path.exists(f):
                continue
            q = np.load(f)
            assert np.allclose(q["test_y"], y), f"{f}: test rows do not match the split"
            js = json.load(open(os.path.join(RUNS, "sinusoid", tmpl.format(s=s, n=n) + ".json")))
            nuts = (js.get("checks") or {}).get("nuts")
            if nuts and nuts["rhat_max"] > RHAT_MAX:                                          # not converged: reported apart, not averaged
                unconverged[f"{key}_s{s}_n{n}"] = {"nll": float(-q["test_logpdf"].mean()), "rhat_max": nuts["rhat_max"],
                                                   "ess_bulk_min": nuts["ess_bulk_min"], "pred_functional_rhat": nuts["pred_functional_rhat"]}
                print(f"[excluded] {key} seed {s} n {n}: NUTS coefficient R-hat {nuts['rhat_max']:.3f} > {RHAT_MAX} (bulk ESS {nuts['ess_bulk_min']:.0f})")
                continue
            Fm, F0 = q["test_cdf"].astype(np.float64), true_cdf(x, q["y_grid"])
            h2 = {k: float(hellinger2(Fm[:, ::k], F0[:, ::k]).mean()) for k in (1, 2, 4)}
            lp = q["test_logpdf"]
            cells[(key, s, n)] = {"nll": float(-lp.mean()), "excess_nll": float(-lp.mean()) - truth[(s, n)],
                                  "crps": float(q["test_crps"].mean()), "rmse": float(np.sqrt(np.mean((q["test_mean"] - y) ** 2))),
                                  "pit_ks": pit_ks(q["test_pit"]), "cde": js.get("cde", float("nan")), "hellinger2": h2[1],
                                  "hellinger2_grid_half": h2[2], "hellinger2_grid_quarter": h2[4], "grid_points": int(len(q["y_grid"])),
                                  "n_outside_support": js.get("slgp_n_test_outside_range"),
                                  "fit_seconds": js.get("slgp_fit_seconds", js.get("seconds")), "wall_seconds": done_seconds(tmpl, s, n) or js.get("seconds"),
                                  "checks": js.get("checks"), "lp": lp}

METRICS = ("nll", "excess_nll", "crps", "rmse", "pit_ks", "cde", "hellinger2", "hellinger2_grid_half", "hellinger2_grid_quarter", "fit_seconds", "wall_seconds")


def _fmt_t(sec):
    return f"${sec:.0f}$\\,s" if sec < 120 else (f"${sec / 60:.0f}$\\,min" if sec < 7200 else f"${sec / 3600:.1f}$\\,h")


summary = {"true_nll": {f"s{s}_n{n}": v for (s, n), v in truth.items()}, "models": {}, "checks": {}, "unconverged_nuts": unconverged,
           "rhat_max_rule": RHAT_MAX}
tex = []
for n in NS:
    print(f"\nn = {n}  (true-density NLL, mean over seeds: {np.mean([truth[(s, n)] for s in SEEDS]):+.4f})")
    tex.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{$N={n:,}$}}}} \\\\".replace(",", "{,}"))
    for key, label, _ in MODELS:
        ok = [cells[(key, s, n)] for s in SEEDS if (key, s, n) in cells]
        if not ok:
            continue
        rec = {"n_seeds": len(ok), "seeds": [s for s in SEEDS if (key, s, n) in cells]}
        for k in METRICS:
            v = [c[k] for c in ok if c.get(k) is not None]
            rec[k] = float(np.mean(v)) if v else float("nan")
            rec[k + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        rec["n_outside_support"] = int(sum(c["n_outside_support"] or 0 for c in ok)) if key != "gp" else None
        pair = [float(np.mean(cells[("gp", s, n)]["lp"] - cells[(key, s, n)]["lp"])) for s in rec["seeds"] if ("gp", s, n) in cells]
        rec["paired_nll_vs_lgp"] = [float(np.mean(pair)), float(np.std(pair, ddof=1)) if len(pair) > 1 else 0.0, len(pair)] if pair else None
        summary["models"][f"{key}_n{n}"] = rec
        chk = [c["checks"] for c in ok if c.get("checks")]
        if chk:
            summary["checks"][f"{key}_n{n}"] = chk
        pv = rec["paired_nll_vs_lgp"]
        print(f"{label:34s} {len(ok)} seeds  NLL {rec['nll']:+.4f} +- {rec['nll_sd']:.4f}  excess {rec['excess_nll']:.4f}  H2 {rec['hellinger2']:.4f} "
              f"(half grid {rec['hellinger2_grid_half']:.4f}, quarter {rec['hellinger2_grid_quarter']:.4f})  CRPS {rec['crps']:.4f}  PIT {rec['pit_ks']:.4f}  "
              f"fit {rec['fit_seconds']:.0f}s" + (f"  vs LGP {pv[0]:+.4f} +- {pv[1]:.4f}" if pv and key != "gp" else "")
              + (f"  outside support {rec['n_outside_support']}" if rec["n_outside_support"] is not None else ""))
        dl = (f"${pv[0]:+.3f}\\pm{pv[1]:.3f}$" if pv[2] > 1 else f"${pv[0]:+.3f}$") if pv and key != "gp" else "---"
        tex.append(f"{label} & ${rec['nll']:+.3f}$ & ${rec['excess_nll']:.3f}$ & ${rec['hellinger2']:.4f}$ & ${rec['crps']:.4f}$ & "
                   f"${rec['pit_ks']:.3f}$ & {dl} & {_fmt_t(rec['fit_seconds'])} & {len(ok)} \\\\")
sel = {}
for s in SEEDS:
    for n in (400, 2000):
        f = os.path.join(RUNS, "sinusoid", "slgp", f"select_s{s}_n{n}.json")
        if os.path.exists(f):
            r = json.load(open(f))
            sel[f"s{s}_n{n}"] = {"selected": r["selected"], "seconds": r["seconds"], "n_grid": len(r["grid"]), "n_failed": r["n_failed"],
                                 "on_grid_boundary": r.get("on_grid_boundary")}
summary["selection"] = sel
print("\nselections:", json.dumps({k: (v["selected"]["ell"], v["selected"]["sigma2_mult"], round(v["seconds"]),
                                     [b for b, t in (v["on_grid_boundary"] or {}).items() if t]) for k, v in sel.items()}))
os.makedirs(REP, exist_ok=True)
json.dump(summary, open(os.path.join(REP, "sinusoid_summary.json"), "w"), indent=1)
open(os.path.join(REP, "sinusoid_table.tex"), "w").write("\n".join(tex) + "\n")
print(f"wrote {REP}/sinusoid_summary.json, sinusoid_table.tex")
