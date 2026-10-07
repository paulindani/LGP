"""Merge partial SLGP searches (common/select_slgp.py run on disjoint parts of one grid, e.g. one sigma2 multiplier each, with the same
held-out split) into one selection file: the grid point with the lowest held-out NLL over all parts, the union of the grids, the summed
search time. Flags a selection on the boundary of the grid.
Usage: python common/merge_selection.py --out select.json part1.json part2.json ...
"""
import argparse
import json

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("parts", nargs="+")
args = p.parse_args()
P = [json.load(open(f)) for f in args.parts]
grid = [g for q in P for g in q["grid"]]
ok = [g for g in grid if np.isfinite(g["holdout_nll"])]
best = min(ok, key=lambda g: g["holdout_nll"])
D = len(P[0]["selected"]["ell"].split(",")) - 1
sel = {"ell": ",".join([f"{best['ell_t']:g}"] + [f"{best['ell_x']:g}"] * D), "ell_t": best["ell_t"], "ell_x": best["ell_x"],
       "sigma2_mult": best["sigma2_mult"], "sigma2": best["sigma2"], "holdout_nll": best["holdout_nll"]}
edge = {k: best[k] in (min(g[k] for g in grid), max(g[k] for g in grid)) for k in ("ell_t", "ell_x", "sigma2_mult")}
json.dump({"selected": sel, "grid": grid, "n_fit": P[0]["n_fit"], "n_hold": P[0]["n_hold"], "seconds": float(sum(q["seconds"] for q in P)),
           "n_failed": len(grid) - len(ok), "on_grid_boundary": edge, "parts": args.parts}, open(args.out, "w"), indent=1)
print(f"{args.out}: ell_t {best['ell_t']:g} ell_x {best['ell_x']:g} sigma2 x{best['sigma2_mult']:g} (held-out NLL {best['holdout_nll']:.4f}; "
      f"{len(ok)}/{len(grid)} points; boundary {[k for k, v in edge.items() if v]})")
