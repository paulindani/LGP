"""[values | per-feature error sds] split file from an input-error file (tools/add_input_errors.py output): the error sds are the square roots
of the diagonal of the feature-space covariances C_i, so they are in the units of the (median-gap scaled) value features. This is the
_raw10_mg_errcols layout that tools/make_logerr_soft.py turns into the soft5 inputs.
Usage:  python tools/make_errcols.py datasets/sdss_test0.1_noval_raw5_mg_err.npz datasets/sdss_test0.1_noval_raw10_mg_errcols.npz
"""
import sys

import numpy as np

inp, out = sys.argv[1], sys.argv[2]
z = np.load(inp)
arr = {}
for k in ("tr", "va", "te"):
    arr[f"X_{k}"] = np.concatenate([z[f"X_{k}"], np.sqrt(np.einsum("iaa->ia", z[f"C_{k}"]))], axis=1)
    arr[f"y_{k}"] = z[f"y_{k}"]
np.savez(out, **arr)
print(f"{inp} -> {out}: X_tr {arr['X_tr'].shape}, X_te {arr['X_te'].shape}", flush=True)
