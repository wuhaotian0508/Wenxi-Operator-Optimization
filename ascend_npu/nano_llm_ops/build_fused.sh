#!/usr/bin/env bash
set -eo pipefail
cd /home/caibinghao/nano-pocketllm
source /usr/local/Ascend/cann/set_env.sh
export PATH=/home/HwHiAiUser/work/htw_hjh/asr/.venv/bin:$PATH
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 MAX_COMPILE_CORE_NUMBER=1 TE_PARALLEL_COMPILER=1
python - <<'PY'
from pathlib import Path
import shutil
for name in ['RmsNormNdCustom_ascend310b','SiluMulCustom_ascend310b']:
    path=Path('/home/caibinghao/nano-pocketllm/fused-build/op_kernel')/name
    if path.exists():shutil.rmtree(path)
PY
cmake -S fused_ops -B fused-build \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann \
  -DASCEND_PYTHON_EXECUTABLE=/home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python \
  -DASCEND_COMPUTE_UNIT=ascend310b -DENABLE_BINARY_PACKAGE=True \
  -DENABLE_SOURCE_PACKAGE=True -DENABLE_TEST=False -Dvendor_name=nano_perf \
  -DCMAKE_INSTALL_PREFIX=/home/caibinghao/nano-pocketllm/fused-build
cmake --build fused-build --target binary -j2
cmake --build fused-build --target package -j2
