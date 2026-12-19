#!/usr/bin/env bash
# Compile sequentially: concurrent ATC jobs exhaust this board's RAM.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
python="${PYTHON:-$root/.venv/bin/python}"
export PATH="$(dirname "$python"):$PATH"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TE_PARALLEL_COMPILER=1 MAX_COMPILE_CORE_NUMBER=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$root"
"$python" scripts/export_f210_lstm_kernel.py --sequence-lengths --batch 32 --steps 384 --output output/f210/lstm_temporal_384.onnx
"$python" scripts/export_f210_lstm_kernel.py --sequence-lengths --batch 384 --steps 32 --output output/f210/lstm_band_384.onnx
for role in temporal band; do
 atc --model="output/f210/lstm_${role}_384.onnx" --framework=5 \
  --output="output/f210/lstm_${role}_384" --soc_version=Ascend310B1 \
  --input_format=ND --precision_mode=allow_fp32_to_fp16 --log=error
done
"$python" - <<'PY'
import json
from pathlib import Path
spec = {'temporal': {'path': 'lstm_temporal_384.om', 'batch': 32, 'steps': 384},
        'band': {'path': 'lstm_band_384.om', 'batch': 384, 'steps': 32}, 'io': 'tensor',
        'note': '384-frame internal buckets; longer sequences carry recurrence states in both directions.'}
for name in ['lstm_manifest.json', 'lstm_manifest_tensor.json']:
    Path('output/f210', name).write_text(json.dumps(spec, indent=2))
PY
