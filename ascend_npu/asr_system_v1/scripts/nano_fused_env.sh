#!/usr/bin/env bash
# Source before Python imports torch; never installs or builds a runtime.
nano_fused_requested="${TSASR_NANO_FUSED_RMS:-0}"
for nano_fused_arg in "$@"; do
  case "$nano_fused_arg" in
    --nano-fused-rms) nano_fused_requested=1 ;;
    --no-nano-fused-rms) nano_fused_requested=0 ;;
  esac
done
if [[ "$nano_fused_requested" == 1 ]]; then
  nano_fused_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/runtime_assets/nano_fused"
  nano_opp="${TSASR_NANO_FUSED_OPP_DIR:-$nano_fused_root/nano_perf}"
  export TSASR_NANO_FUSED_LIBRARY="${TSASR_NANO_FUSED_LIBRARY:-$nano_fused_root/nano_fused_ops.so}"
  [[ -f "$nano_opp/op_api/lib/libcust_opapi.so" && -f "$TSASR_NANO_FUSED_LIBRARY" ]] || {
    echo "missing local Nano fused RMS assets: $nano_opp" >&2; exit 2;
  }
  export ASCEND_CUSTOM_OPP_PATH="$nano_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
  export LD_LIBRARY_PATH="$nano_opp/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
