"""Table of every results/*.json (one row per dataset x model)."""
import glob, json, os
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "*.json")))]
rows = [r for r in rows if "nll" in r]
print(f"{'dataset':8s} {'model':14s} {'n_train':>8s} {'NLL':>8s} {'RMSE':>8s} {'CRPS':>8s} {'CDE':>8s} {'PIT-KS':>7s} {'NMAD':>8s} {'outl':>6s} {'s':>6s}")
for r in sorted(rows, key=lambda r: (r["dataset"], r["model"])):
    print(f"{r['dataset']:8s} {r['model']:14s} {r['n_train']:8d} {r['nll']:+8.4f} {r['rmse']:8.5f} {r['crps']:8.5f} {r['cde']:+8.3f} {r['pit_ks']:7.4f} {r['pz_nmad']:8.5f} {r['pz_outlier']:6.4f} {r['seconds']:6.0f}")
