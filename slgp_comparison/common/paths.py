"""Paths of the SLGP comparison, in one place. Everything the experiment runs is inside this folder (EXP), except three files of the
repository's lgp/ folder, found under REPO_ROOT (README.md, "Dependencies"):
tools/make_sinusoid_dataset.py, tools/rescale_features_by_median_gap.py and datasets/happy_A_test_B_raw10_mg_logerrcols_soft5.npz.

Environment variables:
  REPO_ROOT   the lgp/ folder of the repository (default: ../lgp next to this folder)
  JAX_PY      the Python interpreter with jax / equinox / optax for the GP runner (default: python)
  GP_RUNNER   the GP runner (default: vendor/spectral_runner_nystrom.py; any runner with --pred_out and --keep_val works)
"""
import os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.environ.get("REPO_ROOT", os.path.join(os.path.dirname(EXP), "lgp"))
RUNS = os.path.join(EXP, "runs")
REPORTED = os.path.join(EXP, "reported")
JAX_PY = os.environ.get("JAX_PY", "python")
GP_RUNNER = os.environ.get("GP_RUNNER", os.path.join(EXP, "vendor", "spectral_runner_nystrom.py"))
SLGP_RUNNER = os.path.join(EXP, "slgp", "slgp_runner.py")
