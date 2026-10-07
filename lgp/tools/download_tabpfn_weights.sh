#!/bin/sh
# Fetch TabPFN regressor weights from Hugging Face (all of them UNGATED: plain curl, no account or token).
#   sh tools/download_tabpfn_weights.sh          TabPFN-3   default regressor (233 MB) -> checkpoints/  (tabpfn_runner.py --model_version v3, the default)
#   sh tools/download_tabpfn_weights.sh v3.5     TabPFN-3.5 default regressor (876 MB) -> ~/.cache/tabpfn/ (tabpfn_runner.py --model_version v3.5)
#   sh tools/download_tabpfn_weights.sh v2.5     TabPFN-2.5 default regressor -> checkpoints/
# The v3.5 weights go to the tabpfn package's cache (with the config.json the package expects), because TabPFNRegressor.create_default_for_version
# looks them up there; the package's own downloader asks for a TABPFN_TOKEN, the Hugging Face repository does not.
# All weights are released by Prior Labs for research and evaluation use only (see the model cards).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case "$1" in
  v3.5)
    D=${TABPFN_MODEL_CACHE_DIR:-$HOME/.cache/tabpfn}; mkdir -p "$D"; cd "$D"
    F=tabpfn-v3.5-20260909.safetensors; URL="https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/main/$F"
    [ -f config.json ] || printf '{\n    "model_name": "TabPFN-v3.5"\n}\n' > config.json ;;
  v2.5)
    mkdir -p "$ROOT/checkpoints"; cd "$ROOT/checkpoints"
    F=tabpfn-v2.5-regressor-v2.5_default.ckpt; URL="https://huggingface.co/Prior-Labs/tabpfn_2_5/resolve/main/$F" ;;
  *)
    mkdir -p "$ROOT/checkpoints"; cd "$ROOT/checkpoints"
    F=tabpfn-v3-regressor-v3_default.ckpt; URL="https://huggingface.co/Prior-Labs/tabpfn_3/resolve/main/$F" ;;
esac
[ -f "$F" ] && { echo "$F already present in $(pwd)"; exit 0; }
curl -L -o "$F" "$URL"
echo "downloaded $F -> $(pwd)"
