# vendor/: the GP code the appendix runs used

Byte-identical copies of the GP code the appendix runs used (an earlier version of `../lgp/`):

- `spectral_runner_nystrom.py`
- `common_data.py`
- `algorithms/calibration_metrics.py`
- `data/target_transform.py`

They are here so that this folder runs, and reproduces the appendix, as it was run.

**Difference from `../lgp/`.** The model, the sampler and the hyperparameter updates are the same. The runner here has two extra
options, and `common_data.py` the matching `load_split(keep_val=...)`, `pred_grid()` and `save_pred()`:

- `--keep_val`: early stopping on the split file's own validation rows, instead of rows carved at random from the training rows.
  The temperature experiment needs it to stop on held-out stations.
- `--pred_out`: exports the predictive per test row: exact log density and PIT at y, mean, CRPS, and the CDF on a shared y grid.
  Every comparison script reads this export.

A runner with these two options can be used instead: set `GP_RUNNER=/path/to/spectral_runner_nystrom.py`.
