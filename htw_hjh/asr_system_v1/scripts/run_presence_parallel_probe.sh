#!/bin/bash
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
source /usr/local/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export TSASR_NANO_PREPACK=1 TSASR_NANO_ENCODER_PREPACK=1 TSASR_NANO_PACK_PROJECTIONS=1
export TSASR_NANO_JOINT_ROPE=1 TSASR_NANO_GROUPED_ATTENTION=1 TSASR_NANO_FUSED_RMS=1 TSASR_NANO_FSMN_C0=1
export TSASR_NANO_BEAM_BACKEND=shared
source scripts/nano_fused_env.sh --nano-fused-rms
source scripts/nano_fsmn_env.sh
exec .venv/bin/python -u scripts/probe_presence_parallel.py "$@"
