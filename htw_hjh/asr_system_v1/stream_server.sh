#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="$root"
cd "$root"
export PATH="$workspace/.venv/bin:$PATH"
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
export NLTK_DATA="${NLTK_DATA:-$workspace/model/nltk_data}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export PYTHONHASHSEED="${PYTHONHASHSEED:-20260904}" TSASR_SEED="${TSASR_SEED:-20260904}"
export TSASR_SCRATCH_DIR="${TSASR_SCRATCH_DIR:-/dev/shm/tsasr-f210-$UID}"
mkdir -p "$TSASR_SCRATCH_DIR"
if [[ -z "${CANN_ENV:-}" ]]; then CANN_ENV=/usr/local/Ascend/cann/set_env.sh; fi
if [[ -f "$CANN_ENV" ]]; then source "$CANN_ENV"; fi
source "$root/scripts/nano_fused_env.sh" "$@"
source "$root/scripts/nano_fsmn_env.sh" "$@"
exec "$workspace/.venv/bin/python" "$root/stream_server.py" \
  --model-root "${TSASR_MODEL_ROOT:-$workspace/model}" \
  --lstm-manifest "${TSASR_LSTM_MANIFEST:-$root/runtime_assets/fast_pipeline/dae/manifest.json}" \
  --redim-manifest "${TSASR_REDIM_MANIFEST:-$root/runtime_assets/redim/manifest.json}" \
  "$@"
