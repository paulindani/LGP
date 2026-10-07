"""Flow-Spline baseline (the conditional neural spline flow of the tabular CDE benchmark of Izbicki et al., hal-05755173; model, training
and tuning ported from github.com/rizbicki/tabDensityComparisons, see algorithms/flow_spline.py) on the shared split file (see
common_data.py). As in the benchmark the features are standardised by the training rows and the hyperparameters are chosen by random
search (--n_configs draws, --n_folds-fold CV on the training rows, CDE loss of their gridded density), then refitted on all training
rows; --n_configs 0 skips the search and fits the hyperparameters given on the command line (defaults = the authors' defaults).
Scored EXACTLY from the flow's own density (algorithms/flow_spline.py exact_scores): NLL, PIT and median in closed form; mean, CRPS and
int p^2 by quadrature in the base space. The benchmark's own protocol (200-point grid on the training range +- 5%, renormalised on
the grid, interpolated at the test target) is reported next to it as nll_paper_grid / cde_paper_grid.
"""
import argparse
import json
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("dataset", help="label for the output")
p.add_argument("--target_npz", required=True, help="split file (X_tr, y_tr, X_va, y_va, X_te, y_te)")
p.add_argument("--n_train_max", type=int, default=0, help="cap on the training rows (seed-0 subsample); 0 = all rows")
p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
p.add_argument("--seed", type=int, default=42, help="seed of the search, the CV folds, the initialisation and the validation split (the authors' code runs with 42)")
p.add_argument("--n_configs", type=int, default=8, help="random-search draws; 0 = no search, fit the hyperparameters below")
p.add_argument("--n_folds", type=int, default=3, help="CV folds of the search")
p.add_argument("--n_bins", type=int, default=8, help="spline bins per layer (with --n_configs 0; searched over 4, 8, 12)")
p.add_argument("--n_layers", type=int, default=2, help="spline layers (with --n_configs 0; searched over 2, 3, 4)")
p.add_argument("--hidden_units", type=int, default=64, help="width of the two hidden layers of every conditioner (with --n_configs 0; searched over 32, 64, 128)")
p.add_argument("--lr", type=float, default=2e-3, help="Adam learning rate (with --n_configs 0; searched over 1e-3, 2e-3, 5e-3)")
p.add_argument("--weight_decay", type=float, default=1e-5, help="Adam L2 weight decay (with --n_configs 0; searched over 1e-6, 1e-5, 1e-4)")
p.add_argument("--n_epochs", type=int, default=120, help="cap on the epochs of every fit")
p.add_argument("--step_budget", type=int, default=2500, help="epochs = min(n_epochs, max(15, ceil(step_budget / steps per epoch)))")
p.add_argument("--patience", type=int, default=12, help="early stopping: epochs without a 1e-4 gain of the validation NLL (10%% of the training rows)")
p.add_argument("--n_nodes", type=int, default=2001, help="quadrature nodes of the exact scorer (base nodes + as many response nodes)")
p.add_argument("--cpu_threads", type=int, default=4, help="BLAS / OpenMP / torch threads; 0 = no cap")
p.add_argument("--keep_val", action="store_true", help="use the split file's val rows (not pooled) for the search and the early stopping; "
               "every training row is fitted (the benchmark protocol)")
p.add_argument("--search_seed", type=int, default=-1, help="seed of the random search (-1 = --seed); fixed across members, the search is "
               "the same for every seed")
p.add_argument("--search_cache", default="", help="JSON holding the chosen configuration: read if present, else written after the search")
p.add_argument("--tune_exact", action="store_true", help="select the configuration by the CDE loss of the exact flow density instead of the 200-point grid")
p.add_argument("--pred_out", default="", help="export the test (and, with --keep_val, val) predictive: common_data.save_pred")
p.add_argument("--out", default="", help="JSON summary file")
args = p.parse_args()
t_start = time.time()
if args.cpu_threads > 0:                                                           # before numpy / torch start their thread pools
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = str(args.cpu_threads)

import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from common_data import load_split, pred_grid, report, save_pred  # noqa: E402
from algorithms.calibration_metrics import photoz_trio  # noqa: E402

_d = load_split(args.target_npz, n_train_max=args.n_train_max, keep_val=args.keep_val)
X_tr, y_tr = _d["train"]
X_va, y_va = _d["val"]
X_te, y_te = _d["test"]
_mu, _sd = X_tr.mean(0), X_tr.std(0)
_sd[_sd == 0] = 1.0
X_tr, X_va, X_te = (X_tr - _mu) / _sd, (X_va - _mu) / _sd, (X_te - _mu) / _sd       # the benchmark's StandardScaler (undoes the median-gap scales of the _mg files)
_val_kw = {"X_val": X_va, "z_val": y_va} if args.keep_val else {}
SEARCH_SEED = args.seed if args.search_seed < 0 else args.search_seed

import torch  # noqa: E402
from algorithms.flow_spline import (FLOW_SPACE, cdf_on_grid, exact_scores, fit_flow_spline, flow_torch_device, grid_density, grid_scores,  # noqa: E402
                                    paper_grid, tune_flow_spline)

if args.cpu_threads > 0:
    torch.set_num_threads(args.cpu_threads)
dev = flow_torch_device(args.device)
_gpu = f" ({torch.cuda.get_device_name(0)}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})" if dev.type == "cuda" else ""
_val_desc = f"val {X_va.shape} (the split file's, not pooled) " if args.keep_val else ""
print(f"{args.dataset}: train {X_tr.shape} (of {_d['n_full_train']}) {_val_desc}test {X_te.shape}; Flow-Spline, device {dev}{_gpu}, "
      f"seed {args.seed} (search seed {SEARCH_SEED})", flush=True)

fit_kw = dict(device=args.device, n_epochs=args.n_epochs, step_budget=args.step_budget, patience=args.patience)
t0 = time.time()
trials, tune_cde = [], None
if args.n_configs > 0 and args.search_cache and os.path.exists(args.search_cache):
    _c = json.load(open(args.search_cache))
    hyper, tune_cde, trials = _c["hyper"], _c["tune_cde"], _c["trials"]
    print(f"  search result read from {args.search_cache}: {hyper} (val CDE {tune_cde:.4f})", flush=True)
elif args.n_configs > 0:
    print(f"  random search: {args.n_configs} configurations x {'the val block' if args.keep_val else str(args.n_folds) + ' folds'} over {FLOW_SPACE}", flush=True)
    hyper, tune_cde, trials = tune_flow_spline(X_tr, y_tr, n_configs=args.n_configs, n_folds=args.n_folds, random_state=SEARCH_SEED, exact_cde=args.tune_exact,
                                               **_val_kw, **fit_kw)
    if args.search_cache:
        _tmp = f"{args.search_cache}.tmp{os.getpid()}"
        json.dump({"hyper": hyper, "tune_cde": tune_cde, "trials": trials, "search_seed": SEARCH_SEED, "keep_val": args.keep_val}, open(_tmp, "w"), indent=1)
        os.replace(_tmp, args.search_cache)
else:
    hyper = {k: getattr(args, k) for k in FLOW_SPACE}
t_tune = time.time() - t0
t0 = time.time()
fit = fit_flow_spline(X_tr, y_tr, random_state=args.seed, **hyper, **_val_kw, **fit_kw)
t_fit = time.time() - t0
val_nll = fit.best_val + float(np.log(fit.z_scale))
print(f"  fitted {hyper} in {t_fit:.0f}s (search {t_tune:.0f}s): {fit.n_fit} fit + {fit.n_val} validation rows, batch {fit.batch_size}, "
      f"{fit.epochs_run} of at most {fit.max_epochs} epochs, best epoch {fit.best_epoch} with validation NLL {val_nll:+.4f}; "
      f"tail bound {fit.tail_bound:.3f} sd", flush=True)

t0 = time.time()
sc = exact_scores(fit, X_te, y_te, n_nodes=args.n_nodes)
logp, pit = sc["logp"], sc["pit"]
nll = float(-np.mean(logp))
rmse = float(np.sqrt(np.mean((sc["mean"] - y_te) ** 2)))
crps = float(np.mean(sc["crps"]))
cde = float(np.mean(sc["int_p2"] - 2.0 * np.exp(logp)))
ks = float(np.max(np.abs(np.sort(pit) - np.arange(1, len(pit) + 1) / len(pit))))
cov90 = float(np.mean((pit >= 0.05) & (pit <= 0.95)))
pz = photoz_trio(sc["median"], y_te)
zg = paper_grid(y_tr)                                                              # the benchmark's protocol, for comparison with the paper
pg = grid_scores(grid_density(fit, X_te, zg), zg, y_te)
t_score = time.time() - t0
print(f"Flow-Spline [{'tuned' if args.n_configs > 0 else 'fixed hyperparameters'}] on {args.dataset}:")
print(f"  RMSE {rmse:.4f}  NLL {nll:+.4f}  CRPS {crps:+.4f}  PIT_KS {ks:+.4f}  coverage_90 {cov90:+.4f}   [exact flow density, {args.n_nodes} + {args.n_nodes} "
      f"quadrature nodes; scoring {t_score:.0f}s]")
print(f"  CDE {cde:+.4f}  photo-z[dz/(1+y), median]: bias {pz['pz_bias']:+.5f} (median {pz['pz_bias_median']:+.5f})  NMAD {pz['pz_nmad']:.5f}  "
      f"outlier(>0.15) {pz['pz_outlier']:.4f}")
print(f"  the paper's protocol (200-point grid on [{zg[0]:.4g}, {zg[-1]:.4g}], renormalised): NLL {-pg['log_lik']:+.4f}  CDE {pg['cde']:+.4f}  "
      f"[{pg['n_outside']} of {len(y_te)} test targets outside the grid, each scored log 1e-10]")
if args.pred_out:
    _grid = pred_grid(args.target_npz)
    _blocks = {"test": dict(y=y_te, mean=sc["mean"], logpdf=logp, pit=pit, crps=sc["crps"], cdf=cdf_on_grid(fit, X_te, _grid))}
    if args.keep_val:
        _sv = exact_scores(fit, X_va, y_va, n_nodes=args.n_nodes)
        _blocks["val"] = dict(y=y_va, mean=_sv["mean"], logpdf=_sv["logp"], pit=_sv["pit"], crps=_sv["crps"], cdf=cdf_on_grid(fit, X_va, _grid))
    save_pred(args.pred_out, _grid, "flow_spline", _blocks)
    print(f"  [saved] {' + '.join(_blocks)} predictive -> {args.pred_out} ({len(_grid)}-point grid)", flush=True)
report(args.out, "flow_spline", args.dataset, len(y_tr), len(y_te),
       {"nll": nll, "rmse": rmse, "crps": crps, "cde": cde, "pit_ks": ks, "pz_bias": pz["pz_bias"], "pz_nmad": pz["pz_nmad"], "pz_outlier": pz["pz_outlier"]},
       time.time() - t_start,
       {"coverage_90": cov90, "nll_paper_grid": -pg["log_lik"], "cde_paper_grid": pg["cde"], "n_test_outside_grid": pg["n_outside"],
        "hyper": hyper, "tuned": args.n_configs > 0, "tune_exact": args.tune_exact, "keep_val": args.keep_val, "search_seed": SEARCH_SEED, "n_val": len(y_va), "tune_cde": tune_cde, "tune_trials": trials, "seed": args.seed, "device": str(dev),
        "n_epochs": args.n_epochs, "step_budget": args.step_budget, "patience": args.patience, "tail_bound": fit.tail_bound,
        "n_fit": fit.n_fit, "n_val": fit.n_val, "batch_size": fit.batch_size, "max_epochs": fit.max_epochs, "epochs_run": fit.epochs_run,
        "best_epoch": fit.best_epoch, "val_nll": val_nll, "tune_seconds": t_tune, "fit_seconds": t_fit, "score_seconds": t_score})
print("done", flush=True)
