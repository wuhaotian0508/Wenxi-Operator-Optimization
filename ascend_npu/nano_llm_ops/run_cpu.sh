#!/usr/bin/env bash
set -eo pipefail
cd /home/caibinghao/nano-pocketllm
source /usr/local/Ascend/cann/set_env.sh
set -u
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4
exec /home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python -u experiment.py --device cpu "$@"
