#!/usr/bin/env bash
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
export PATH="$root/.venv/bin:$PATH"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}" NLTK_DATA="$root/model/nltk_data"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTHONUNBUFFERED=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TE_PARALLEL_COMPILER=1 MAX_COMPILE_CORE_NUMBER=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TSASR_SEED=20260904 PYTHONHASHSEED=20260904
cd "$root"
exec "${PYTHON:-$root/.venv/bin/python}" scripts/optimize_f210_latency.py "$@"
