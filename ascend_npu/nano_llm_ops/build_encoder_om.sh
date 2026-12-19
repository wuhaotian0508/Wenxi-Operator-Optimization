#!/usr/bin/env bash
set -eo pipefail
cd /home/caibinghao/nano-pocketllm
source /usr/local/Ascend/cann/set_env.sh
export PATH=/home/HwHiAiUser/work/htw_hjh/asr/.venv/bin:$PATH
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TE_PARALLEL_COMPILER=2 MAX_COMPILE_CORE_NUMBER=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ -f encoder_64.om && "${1:-}" != --force ]]; then
  echo 'Using existing encoder_64.om; pass --force to rebuild.'
  exit 0
fi
if [[ ! -f encoder_64.onnx ]]; then
  python export_encoder_om.py --frames 64
fi
atc --model=encoder_64.onnx --framework=5 --output=encoder_64 \
  --soc_version=Ascend310B1 --input_format=ND --precision_mode=allow_fp32_to_fp16 \
  --op_compiler_cache_mode=enable --op_compiler_cache_dir="$PWD/atc_op_cache" --log=error
