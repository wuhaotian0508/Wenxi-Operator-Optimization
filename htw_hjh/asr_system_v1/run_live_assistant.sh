#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec "$root/.venv/bin/python" -u "$root/scripts/run_live_assistant.py" "$@"
