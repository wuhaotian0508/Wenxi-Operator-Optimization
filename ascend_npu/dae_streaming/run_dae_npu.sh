#!/usr/bin/env bash
# Run the DAE split/prefetch benchmark on the Orange Pi NPU.
# Usage: run_dae_npu.sh --out out.json [other dae_split_pi.py args]
# Env: TSASR_PREFETCH_PRESENCE=0/1, TSASR_REUSE_DAE_CUE=0/1
set -euo pipefail
source /usr/local/Ascend/cann/set_env.sh >/dev/null 2>&1
cd /home/HwHiAiUser/work/htw_hjh/asr
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export NLTK_DATA="$PWD/model/nltk_data"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TSASR_OP_CACHE=/dev/shm/tsasr-op-cache
export TSASR_SCRATCH_DIR=/dev/shm/tsasr-f210
export TSASR_PREFETCH_PRESENCE="${TSASR_PREFETCH_PRESENCE:-1}"
export TSASR_REUSE_DAE_CUE="${TSASR_REUSE_DAE_CUE:-0}"
export TSASR_REDIM_MANIFEST="$PWD/output/f210/redim/manifest.json"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
mkdir -p "$TSASR_OP_CACHE" "$TSASR_SCRATCH_DIR"
# The board's /dev/davinci_manager is HwBaseUser-only after the 2026-11-11
# reboot; redirect that one node inside this process (see davinci_redirect.c).
LD_PRELOAD=/dev/shm/davinci_redirect.so \
  .venv/bin/python /home/HwHiAiUser/work/liuzhengxiang/dae_split_pi.py \
  --device npu:0 "$@"
