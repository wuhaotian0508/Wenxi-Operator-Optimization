#!/usr/bin/env bash
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
export PATH="$root/.venv/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}" NLTK_DATA="$root/model/nltk_data"
export TSASR_SEED=20260904 PYTHONHASHSEED=20260904
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}"
export TSASR_LSTM_MANIFEST="${TSASR_LSTM_MANIFEST:-$root/output/f210/lstm_manifest_tensor.json}"
export TSASR_REDIM_MANIFEST="${TSASR_REDIM_MANIFEST:-$root/output/f210/redim/manifest.json}"
export TSASR_PREFETCH_PRESENCE="${TSASR_PREFETCH_PRESENCE:-1}"
export TSASR_NANO_NUM_BEAMS="${TSASR_NANO_NUM_BEAMS:-4}"
export TSASR_PRESENCE_PARALLEL="${TSASR_PRESENCE_PARALLEL:-serial}"
export TSASR_DAE_LOAD_MODE="${TSASR_DAE_LOAD_MODE:-standard}"
export TSASR_SCRATCH_DIR="${TSASR_SCRATCH_DIR:-/dev/shm/tsasr-f210}"
mkdir -p "$TSASR_SCRATCH_DIR"
export TSASR_INTEROP_THREADS="${TSASR_INTEROP_THREADS:-1}"
cd "$root"
exec "${PYTHON:-$root/.venv/bin/python}" scripts/benchmark_f210_full.py "$@"
