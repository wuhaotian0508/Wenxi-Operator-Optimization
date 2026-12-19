#!/usr/bin/env bash
# Compile serially to preserve RAM for the resident voice assistant.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
export PATH="$root/.venv/bin:$PATH" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-2}" MAX_COMPILE_CORE_NUMBER="${MAX_COMPILE_CORE_NUMBER:-2}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$root"
"${PYTHON:-$root/.venv/bin/python}" scripts/export_f210_redim_onnx.py
"${PYTHON:-$root/.venv/bin/python}" - <<'PY'
from pathlib import Path
import onnx
directory = Path('output/f210/redim')
model = onnx.load(directory / 'command.onnx')
keep = {'Add', 'Sub', 'Mul', 'Div', 'Sqrt', 'Pow', 'ReduceMean', 'ReduceSum', 'ReduceL2', 'Softmax', 'Clip'}
(directory / 'keep_dtype.cfg').write_text('\n'.join(node.name for node in model.graph.node if node.op_type in keep) + '\n')
PY
for kind in enrollment command; do
    output_kind="$kind"
    precision_args=()
    if [[ "$kind" == command ]]; then
        output_kind=command_precise
        precision_args+=(--keep_dtype=output/f210/redim/keep_dtype.cfg)
    fi
    atc --model="output/f210/redim/$kind.onnx" --framework=5 \
        --output="output/f210/redim/$output_kind" --soc_version=Ascend310B1 \
        --input_format=ND --precision_mode=allow_fp32_to_fp16 --log=error \
        --op_compiler_cache_mode=enable --op_compiler_cache_dir="$root/output/f210/atc_cache" "${precision_args[@]}"
done
"${PYTHON:-$root/.venv/bin/python}" scripts/validate_f210_redim_om.py --case enrollment --om output/f210/redim/enrollment.om --output output/f210/redim/validation_enrollment.json
"${PYTHON:-$root/.venv/bin/python}" scripts/validate_f210_redim_om.py --case command --om output/f210/redim/command_precise.om --output output/f210/redim/validation_precise.json
"${PYTHON:-$root/.venv/bin/python}" - <<'PY'
import json
from pathlib import Path
directory = Path('output/f210/redim')
manifest = json.loads((directory / 'candidate_manifest.json').read_text())
cases = []
sources = ['validation_enrollment.json', 'validation_precise.json']
for source in sources:
    report = json.loads((directory / source).read_text())
    assert report['status'] == 'passed'
    cases.extend(report['cases'])
(directory / 'validation_selected.json').write_text(json.dumps(dict(
    status='passed', scope='Original frozen ReDimNet neural graph', cases=cases, source_reports=sources), indent=2))
manifest['validation_status'] = 'passed'
manifest['validation_report'] = 'validation_selected.json'
(directory / 'manifest.json').write_text(json.dumps(manifest, indent=2))
PY
