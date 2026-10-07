"""The numbers of the paper's Section 7 and Appendix I from the outputs of reproduce/jobs/{main,review}.txt (lgp/results/{seeds,review}).
Prints one block per check; missing outputs are skipped with a note.
Usage: python reproduce/summarize_review.py [--results lgp/results]
"""
import argparse
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--results", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lgp", "results"))
a = p.parse_args()
S, R = os.path.join(a.results, "seeds"), os.path.join(a.results, "review")


def js(path):
    try:
        return json.load(open(path))
    except Exception:  # noqa: BLE001
        return None


def head(t):
    print(f"\n== {t}")


head("paired GP - TabPFN-3.5 test NLL per seed (same test rows), mean and sd over seeds")
for ds in ("sinus400", "sinus2000", "sinus10000", "sdss", "desi"):
    d = [js(f"{S}/{ds}_gp_seed{s}.json") for s in range(4)], [js(f"{S}/{ds}_tabpfn35_seed{s}.json") for s in range(4)]
    v = [g["nll"] - t["nll"] for g, t in zip(*d) if g and t]
    if v:
        print(f"{ds:11s} {np.mean(v):+.4f} (sd {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.4f}, {len(v)} seeds): {np.round(v, 4).tolist()}")
for ds in ("happyAB", "teddyAB"):
    t = js(f"{S}/{ds}_tabpfn35_seed0.json"); g = [js(f"{S}/{ds}_gp_seed{s}.json") for s in range(4)]
    if t and any(g):
        v = [x["nll"] - t["nll"] for x in g if x]
        print(f"{ds:11s} {np.mean(v):+.4f} (GP seed sd {np.std([x['nll'] for x in g if x], ddof=1):.4f}; TabPFN-3.5 does not depend on the seed)")

head("transform-only baseline (latent field off) vs the full model, seed 0")
for ds in ("happyAB", "teddyAB", "sdss", "desi"):
    z, f = js(f"{R}/{ds}_zero_field.json"), js(f"{S}/{ds}_gp_seed0.json")
    if z and f:
        print(f"{ds:8s} transform-only NLL {z['nll']:+.4f} PIT-KS {z['pit_ks']:.4f}   full {f['nll']:+.4f} PIT-KS {f['pit_ks']:.4f}   gap {z['nll'] - f['nll']:.3f}")

head("DESI with matched data and the learning curve")
for nm in ("desi_gp_n100k", "desi_gp_n500k", "desi_gp_n1000k", "desi_gp_n500k_10x64"):
    r = js(f"{R}/{nm}.json")
    if r:
        es = r.get("early_stop") or {}
        print(f"{nm:22s} test NLL {r['nll']:+.4f} PIT-KS {r['pit_ks']:.4f}  best smoothed val NLL {es.get('best_val_nll_smoothed', float('nan')):+.4f} "
              f"(step {es.get('best_step')})")
t = js(f"{S}/desi_tabpfn35_seed0.json")
if t:
    print(f"{'TabPFN-3.5 (500k)':22s} test NLL {t['nll']:+.4f} PIT-KS {t['pit_ks']:.4f}")

head("prediction budget (20 vs 100 vs 200 sweeps, two replicates) and quadrature audits")
for ds in ("happyAB", "teddyAB", "sdss", "desi"):
    r = js(f"{R}/{ds}_gp_audit.json")
    if not r:
        continue
    for k, o in sorted((r.get("eval_budgets") or {}).items(), key=lambda kv: (int(kv[0].split("_")[0]), kv[0])):
        print(f"{ds:8s} budget {k:6s}: NLL {o['nll']:+.5f}  PIT-KS {o['pit_ks']:.4f}  mean |d log p| vs 200 rep 0 {o['mean_abs_dlogp_vs_ref']:.5f}")
    q = r.get("quad_audit")
    if q:
        print(f"{ds:8s} quadrature (16 states x {q['rows']} rows): |d log Z| max over states, 99.9% {q['abs_dlogZ_quantiles']['0.999']:.1e}, max {q['abs_dlogZ_max']:.1e}; "
              f"gradient rel. error max {q['grad_rel_err_max']:.1e}" + (f"; damping range [{q['by_damping_decile'][0]['log_mult_range'][0]:+.2f}, "
                                                                        f"{q['by_damping_decile'][-1]['log_mult_range'][1]:+.2f}]" if q.get("by_damping_decile") else ""))
    qp = r.get("quad_prod")
    if qp:
        print(f"{ds:8s} production predictive ({qp['states']} states, {qp['rows']} rows): NLL Q / 4Q / 16Q {qp['nll']['Q']:+.6f} / {qp['nll']['4Q']:+.6f} / "
              f"{qp['nll']['16Q']:+.6f}; per-object |d log p| 4Q-Q max {qp['4Q_minus_Q']['max_abs']:.1e} (99.9% {qp['4Q_minus_Q']['abs_quantiles']['0.999']:.1e}), "
              f"16Q-4Q max {qp['16Q_minus_4Q']['max_abs']:.1e}")
    fn = r.get("field_norm")
    if fn:
        print(f"{ds:8s} field norm ||P_n|| median: test {fn['test_quantiles']['0.5']:.1f}, training {fn['train_quantiles']['0.5']:.1f}")
for nm in ("happyAD_gp", "teddyAD_gp", "happyAC_gp", "teddyAC_gp"):
    r = js(f"{R}/{nm}.json")
    if r and r.get("field_norm"):
        fn = r["field_norm"]
        print(f"{nm:10s} field norm median test / training {fn['test_quantiles']['0.5'] / fn['train_quantiles']['0.5']:.2f}, 5% quantile "
              f"{fn['test_quantiles']['0.05'] / fn['train_quantiles']['0.05']:.2f}")

head("covariate shift (train A, test C / D): GP vs TabPFN-3.5")
for ds in ("happy", "teddy"):
    for t in "CD":
        g, tp = js(f"{R}/{ds}A{t}_gp.json"), js(f"{R}/{ds}A{t}_tabpfn35.json")
        if g and tp:
            print(f"{ds} A->{t}: GP {g['nll']:+.4f} (PIT {g['pit_ks']:.4f})  TabPFN-3.5 {tp['nll']:+.4f} (PIT {tp['pit_ks']:.4f})  gap {g['nll'] - tp['nll']:+.4f}")

head("TabPFN-3.5 stable re-scoring of the observation's bar (float64, from the members' logits)")
for f in sorted(glob.glob(f"{R}/*tabpfn35*.json")):
    r = js(f)
    st = r and r.get("stable_obs")
    if st:
        print(f"{os.path.basename(f)[:-5]:30s} NLL reported {st['nll_reported']:+.6f} stable {st['nll_stable']:+.6f} ({st['nll_stable'] - st['nll_reported']:+.1e}); "
              f"{st['n_flagged']} flagged rows, max |change| {st['max_abs_change']:.3f}")

head("representation checks (Happy A->B)")
for nm in ("happyAB_K50", "happyAB_K200", "happyAB_cells200", "happyAB_J500", "happyAB_J2000"):
    r = js(f"{R}/{nm}.json")
    if r:
        print(f"{nm:18s} test NLL {r['nll']:+.4f}")

head("evaluation audit: CRPS ensemble and Flow-Spline")
v = [js(f"{S}/desi_crps_seed{r}.json") for r in range(5)]
print("DESI CRPS ensemble, five runs: " + ", ".join(f"{x['nll']:+.4f}" for x in v if x))
for nm in ("desi_crps_norange", "sdss_flow_spline_exact"):
    r = js(f"{R}/{nm}.json")
    if r:
        print(f"{nm}: NLL {r['nll']:+.4f}")

head("controlled problem (sinusoid N = 2,000, J = 100, K = 50): learning, sampler validation, gradient spread")
for s in range(4):
    r = js(f"{R}/small_lgp_seed{s}.json")
    if r and r.get("learn"):
        print(f"seed {s}: " + "; ".join(f"{m}: own {o['test_nll_own']:+.3f} sampled {o['test_nll_sampled']:+.3f} sigma2 {np.exp(o['theta'][0]):.0f} "
                                       f"ell {np.round(np.exp(o['theta'][1:]), 3).tolist()}" for m, o in r["learn"].items()))
for s in range(4):
    r = js(f"{R}/small_lgp_h2_seed{s}.json")
    if r and r.get("learn"):
        o = r["learn"]["sampling"]; print(f"learning at h/2, seed {s}: test NLL {o['test_nll_sampled']:+.4f}, sigma2 {np.exp(o['theta'][0]):.1f}")
for nm in ("hc_summary", "init_summary", "ghmc_init_summary", "small10"):
    r = js(f"{R}/{nm}.json")
    if r and r.get("hsummary"):
        for k, o in r["hsummary"].get("pairs", {}).items():
            fi = o.get("fisher", {})
            print(f"{nm} {k}: latent mean diff rms {o['latent']['mean_diff_rms_sd']:.4f} sd (bias {o['latent']['mean_bias_rms_sd']:.4f}), "
                  f"var rel diff rms {o['latent']['var_rel_diff_rms']:.4f} (bias {o['latent']['var_bias_rms']:.4f}); "
                  f"Fisher diff {np.round(fi.get('diff', []), 3).tolist()} z {np.round(fi.get('z', []), 2).tolist()}")
r = js(f"{R}/sampler_diag.json")
if r and r.get("diag"):
    for nm, o in r["diag"]["runs"].items():
        print(f"diag {nm}: " + "; ".join(f"{g}: R-hat max {v['rhat_max']:.3f}, ESS bulk min {v['ess_bulk_min']:.0f}, tail min {v['ess_tail_min']:.0f}"
                                         for g, v in o.items() if isinstance(v, dict)))
    for nm, o in r["diag"]["vs_ref"].items():
        print(f"diag {nm}: " + "; ".join(f"{g}: mean |z| max {v['mean_z_max']:.1f}, var |z| max {v['var_z_max']:.1f}, var rel diff {v['var_rel_diff_rms']:.4f}"
                                         for g, v in o.items()))
r = js(f"{R}/sigma_bound.json")
if r and r.get("sigma"):
    o = r["sigma"]
    print(f"gradient spread: bound 2 s N max||phi|| = {o['bound']:.4g} -> sqrt(m_R) bound / M_R = {o['extra_term_bound']:.3g} vs sqrt(d) = {o['sqrt_d']:.1f}; "
          f"measured {o['measured_xi_mean']:.1f} (whitened {o['measured_whitened_mean']:.1f}); M_R {o['M_R']:.3g}, m_R {o['m_R']:.3g}")
