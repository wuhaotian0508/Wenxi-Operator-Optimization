#!/usr/bin/env bash
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}" NLTK_DATA="$root/model/nltk_data"
cd "$root"
exec "${PYTHON:-$root/.venv/bin/python}" scripts/benchmark_assistant_realtime.py
