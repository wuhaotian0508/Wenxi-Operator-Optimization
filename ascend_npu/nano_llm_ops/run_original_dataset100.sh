#!/bin/bash
cd /home/caibinghao/nano-pocketllm || exit 1
source /usr/local/Ascend/cann/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=/home/caibinghao/nano-pocketllm/.mplconfig
export XDG_CACHE_HOME=/home/caibinghao/.cache
/home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python -u benchmark_original_dataset.py
result=$?
printf '%s\n' "$result" > original_dataset100.exitcode
exit "$result"
