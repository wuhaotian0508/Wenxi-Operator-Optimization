#!/usr/bin/env bash
set -eo pipefail
cd /home/caibinghao/nano-pocketllm
source /usr/local/Ascend/cann/set_env.sh
source /home/caibinghao/nano-pocketllm/fused_opp/vendors/nano_perf/bin/set_env.bash
export PATH=/home/HwHiAiUser/work/htw_hjh/asr/.venv/bin:$PATH
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4
exec /home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python -u infer_torch_npu.py "$@"
