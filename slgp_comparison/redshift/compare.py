"""Happy A -> B scaling curve: our GP (stationary, full) vs SLGP (package defaults and tuned; MAP, Laplace, NUTS) on nested training
subsets of A, scored on the shared 10,000-row subset of B (redshift/make_subsets.py te_index; our GP is also scored on all of B).

Per run: NLL, CRPS, RMSE, PIT-KS on the 10,000 rows (exact per-row exports, common_data.save_pred), wall time and peak memory
(job records of common/jobs.py), or its timeout / failure. The SLGP search cost (at n = 1k) is reported separately; the tuned curve is
conditional on that selection. Writes reported/redshift_summary.json, reported/redshift_table.tex and the figure
reported/figures/redshift_scaling.{png,pdf} (NLL against n and against fit time).
Usage: python redshift/compare.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "common"))
from metrics import pit_ks  # noqa: E402
from paths import REPORTED as REP, RUNS  # noqa: E402
NS = (1000, 5000, 10000, 25000, 74950)
# key, label, run name template, colour slot, marker  (categorical slots in fixed order; markers as the second encoding)
MODELS = [("gp_stationary", "LGP, stationary", "gp/stationary_n{n}", "#2a78d6", "o"),
          ("gp_full", "LGP, full model", "gp/full_n{n}", "#eda100", "D"),
          ("slgp_heur_map", "SLGP, package defaults, MAP", "slgp/heur_map_n{n}", "#eb6834", "s"),
          ("slgp_heur_laplace", "SLGP, package defaults, Laplace", "slgp/heur_laplace_n{n}", "#e87ba4", "v"),
          ("slgp_map", "SLGP, tuned, MAP", "slgp/tuned_map_n{n}", "#1baf7a", "^"),
          ("slgp_laplace", "SLGP, tuned, Laplace", "slgp/tuned_laplace_n{n}", "#008300", "P"),
          ("slgp_nuts", "SLGP, tuned, NUTS", "slgp/tuned_mcmc_n{n}", "#4a3aa7", "X"),
          ("slgp_map_1000", "SLGP, tuned, MAP, 1,000 basis functions", "slgp/rank_map_nfreq500_n{n}", "#e34948", "*")]
te_index = np.load(os.path.join(RUNS, "data", "happy", "happy_n1000_t10k.npz"))["te_index"]
y_sub = np.load(os.path.join(RUNS, "data", "happy", "happy_n1000_t10k.npz"))["y_te"]

res = {}
for key, label, tmpl, _, _ in MODELS:
    for n in NS:
        name = tmpl.format(n=n)
        f = os.path.join(RUNS, "happy", name + "_pred.npz")
        jf = os.path.join(RUNS, "happy", os.path.dirname(name), "jobs", os.path.basename(name) + ".json")
        rec = json.load(open(jf)) if os.path.exists(jf) else None
        if not os.path.exists(f):
            if rec and rec["status"] != "ok":
                res[(key, n)] = {"status": rec["status"], "wall_seconds": rec["wall_seconds"], "peak_rss_mb": rec["peak_rss_mb"]}
            continue
        q = np.load(f)
        js = json.load(open(os.path.join(RUNS, "happy", name + ".json")))
        fit_s = js["slgp_fit_seconds"] if "slgp_fit_seconds" in js else js["wall_seconds"] - js.get("scoring_seconds", 0.0)
        full = len(q["test_y"]) != len(te_index)
        sel = te_index if full else np.arange(len(te_index))
        assert np.allclose(q["test_y"][sel], y_sub), f"{f}: test rows do not match the shared subset"
        lp = q["test_logpdf"][sel]
        r = {"status": "ok", "nll": float(-lp.mean()), "crps": float(q["test_crps"][sel].mean()),
             "rmse": float(np.sqrt(np.mean((q["test_mean"][sel] - y_sub) ** 2))), "pit_ks": pit_ks(q["test_pit"][sel]),
             "wall_seconds": rec["wall_seconds"] if rec else None, "fit_seconds": fit_s,
             "peak_rss_mb": rec["peak_rss_mb"] if rec else None,
             "peak_gpu_mb": rec.get("peak_gpu_mb") if rec else None}
        if full:
            r["nll_all_B"] = float(-q["test_logpdf"].mean())
        res[(key, n)] = r
# peak GPU memory of our model: from the reruns into runs/happy/gp_mem/ (run_gp.py --mem_rerun; the first runs' records lack it)
for key, tmpl in (("gp_stationary", "stationary_n{n}"), ("gp_full", "full_n{n}")):
    for n in NS:
        f = os.path.join(RUNS, "happy", "gp_mem", "jobs", tmpl.format(n=n) + ".json")
        if (key, n) in res and os.path.exists(f) and json.load(open(f)).get("status") == "ok":
            res[(key, n)]["peak_gpu_mb"] = json.load(open(f))["peak_gpu_mb"]

sel_f = os.path.join(RUNS, "happy", "slgp", "select_n1000.json")
selection = json.load(open(sel_f)) if os.path.exists(sel_f) else None
summary = {"n_test": int(len(te_index)), "runs": {f"{k}_n{n}": {kk: v for kk, v in r.items()} for (k, n), r in res.items()},
           "selection": {"selected": selection["selected"], "seconds": selection["seconds"], "n_grid": len(selection["grid"])} if selection else None}
os.makedirs(REP, exist_ok=True)
json.dump(summary, open(os.path.join(REP, "redshift_summary.json"), "w"), indent=1)

tex = []
print(f"Happy A -> B, {len(te_index)} shared test rows of B")
print(f"{'model':40s} {'n':>6s} {'NLL':>8s} {'CRPS':>7s} {'RMSE':>7s} {'PIT-KS':>7s} {'fit s':>7s} {'wall s':>7s} {'RSS MB':>7s}")
for n in NS:
    tex.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{$N={n:,}$}}}} \\\\".replace(",", "{,}"))
    for key, label, *_ in MODELS:
        r = res.get((key, n))
        if r is None:
            continue
        if r["status"] != "ok":
            print(f"{label:40s} {n:6d} {r['status']:>8s} after {r['wall_seconds']:.0f} s")
            tex.append(f"{label} & \\multicolumn{{4}}{{l}}{{{r['status']} after {r['wall_seconds'] / 60:.0f} min}} & & \\\\")
            continue
        print(f"{label:40s} {n:6d} {r['nll']:+8.4f} {r['crps']:7.4f} {r['rmse']:7.4f} {r['pit_ks']:7.4f} {r['fit_seconds']:7.0f} "
              f"{r['wall_seconds'] or 0:7.0f} {r['peak_rss_mb'] or 0:7.0f}" + (f"   (all of B: {r['nll_all_B']:+.4f})" if "nll_all_B" in r else ""))
        tex.append(f"{label} & ${r['nll']:+.4f}$ & ${r['crps']:.4f}$ & ${r['pit_ks']:.3f}$ & ${r['fit_seconds'] / 60:.1f}$ & "
                   f"${(r['peak_rss_mb'] or 0) / 1024:.1f}$ \\\\")
if selection:
    print(f"SLGP search at n = 1k: {len(selection['grid'])} grid points, {selection['seconds'] / 60:.1f} min, selected {selection['selected']}")
open(os.path.join(REP, "redshift_table.tex"), "w").write("\n".join(tex) + "\n")

# ---- figure: NLL against n and against wall time; timeouts marked at their stopping time ----
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
for key, label, _, col, mk in MODELS:
    pts = [(n, res[(key, n)]) for n in NS if (key, n) in res and res[(key, n)]["status"] == "ok"]
    if not pts:
        continue
    axs[0].plot([n for n, _ in pts], [r["nll"] for _, r in pts], color=col, marker=mk, ms=5, lw=1.6, label=label)
    axs[1].plot([r["fit_seconds"] / 60 for _, r in pts], [r["nll"] for _, r in pts], color=col, marker=mk, ms=5, lw=1.6)
    for n in NS:
        r = res.get((key, n))
        if r and r["status"] in ("timeout", "fail"):
            axs[1].axvline(r["wall_seconds"] / 60, color=col, ls=":", lw=1.0)
            axs[1].text(r["wall_seconds"] / 60, 0.02, f" {r['status']} (n = {n:,})", rotation=90, color=INK, fontsize=7,
                        transform=axs[1].get_xaxis_transform(), va="bottom")
axs[0].set_xscale("log"); axs[1].set_xscale("log")
axs[0].set_xlabel("training galaxies n"); axs[1].set_xlabel("fit time (min; LGP: one A100, with compilation; SLGP: 2 CPU cores)")
axs[0].set_ylabel(f"test NLL ({len(te_index):,} galaxies of B)")
for ax in axs:
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.1, 1, 1))
os.makedirs(os.path.join(REP, "figures"), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(REP, "figures", f"redshift_scaling.{ext}"), dpi=200, bbox_inches="tight")
print(f"wrote {REP}/redshift_summary.json, redshift_table.tex, figures/redshift_scaling.png")
