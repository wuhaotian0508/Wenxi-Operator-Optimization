#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${F4_PYTHON:-/root/sj-tmp/junhao.he/hjh/DAE-TSE-Workspace/.conda/bin/python}
MODEL=${F4_FUNASR_MODEL:-/root/sj-tmp/junhao.he/hjh/DAE-TSE-ASR-RR/models/Fun-ASR-Nano-2512}

if ! "$PYTHON" -c 'import vllm' >/dev/null 2>&1; then
  echo "F4 requires vLLM; install $ROOT/requirements-vllm.txt first" >&2
  exit 2
fi

exec "$PYTHON" "$ROOT/scripts/funasr_vllm_runner.py" \
  --model "$MODEL" \
  --device "${F4_DEVICE:-cuda:0}" \
  --tensor-parallel-size "${F4_TP_SIZE:-1}"
