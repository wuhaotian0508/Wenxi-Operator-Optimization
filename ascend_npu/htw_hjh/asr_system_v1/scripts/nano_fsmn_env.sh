#!/usr/bin/env bash
# Source before Python imports torch; private OPP only, no installation.
fsmn_requested="${TSASR_NANO_FSMN_C0:-0}"
for fsmn_arg in "$@"; do
  case "$fsmn_arg" in
    --nano-fsmn-c0) fsmn_requested=1 ;;
    --no-nano-fsmn-c0) fsmn_requested=0 ;;
  esac
done
if [[ "$fsmn_requested" == 1 ]]; then
  fsmn_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
  export TSASR_NANO_FSMN_C0_MANIFEST="${TSASR_NANO_FSMN_C0_MANIFEST:-$fsmn_root/runtime_assets/fast_pipeline/fsmn/manifest.json}"
  fsmn_vendor="$("$fsmn_root/../.venv/bin/python" "$fsmn_root/src/tsasr_f210/nano_fsmn_c0.py")"
  export ASCEND_CUSTOM_OPP_PATH="$fsmn_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
fi
