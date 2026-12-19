#!/usr/bin/env bash
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
cd "$root"
python="${PYTHON:-$root/.venv/bin/python}"
frames="${FRAMES:-64}"
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-1}" MAX_COMPILE_CORE_NUMBER="${MAX_COMPILE_CORE_NUMBER:-1}"
export PATH="$(dirname "$python"):$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 PYTHONUNBUFFERED=1
"$python" -m pip install onnx==1.17.0 numpy==1.26.4
"$python" scripts/export_ctc_onnx.py --frames "$frames" --output "output/ctc_${frames}.onnx"
atc --model="output/ctc_${frames}.onnx" --framework=5 --output="output/ctc_${frames}" \
    --soc_version=Ascend310B1 --precision_mode=allow_fp32_to_fp16 --log=warning
