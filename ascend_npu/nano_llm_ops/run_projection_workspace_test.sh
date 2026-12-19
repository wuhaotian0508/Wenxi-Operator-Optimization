#!/usr/bin/env bash
set -eo pipefail
cd /home/caibinghao/nano-pocketllm
source /usr/local/Ascend/cann/set_env.sh
source /home/caibinghao/nano-pocketllm/fused_opp/vendors/nano_perf/bin/set_env.bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export TE_PARALLEL_COMPILER=1 MAX_COMPILE_CORE_NUMBER=1
exec /home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python -u test_projection_workspace_npu.py
