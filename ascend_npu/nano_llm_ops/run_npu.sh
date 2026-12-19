#!/usr/bin/env bash
set -eo pipefail
cd /home/caibinghao/nano-pocketllm
source /usr/local/Ascend/cann/set_env.sh
npu-smi info
: "${POCKETLLM_CUSTOM_OPP_DIR:?Set this to the PocketLLM custom-op vendor directory containing op_api/}"
source "$POCKETLLM_CUSTOM_OPP_DIR/bin/set_env.bash"
set -u
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=4
cmake -S . -B build-ascend -DPOCKETLLM_CUDA=OFF -DPOCKETLLM_ASCEND=ON \
  -DPOCKETLLM_ASCEND_HOME=/usr/local/Ascend/cann \
  -DPOCKETLLM_CUSTOM_OPP_DIR="$POCKETLLM_CUSTOM_OPP_DIR"
cmake --build build-ascend --target nano_bridge -j2
exec /home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python -u experiment.py \
  --device npu:0 --library "$PWD/build-ascend/pocketllm/src/libpocketllm.so" "$@"
