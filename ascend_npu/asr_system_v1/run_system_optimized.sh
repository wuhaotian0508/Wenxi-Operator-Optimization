#!/usr/bin/env bash
# Default tail schedule: run Presence first, then Nano only for accepted requests.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS="${TSASR_CPU_THREADS:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export TSASR_PHASE_COMPUTE_BUDGET="${TSASR_PHASE_COMPUTE_BUDGET:-2}"
export TSASR_PHASE_OM_BUDGET="${TSASR_PHASE_OM_BUDGET:-1}"
export TSASR_FIRST_WINDOW_PRESENCE="${TSASR_FIRST_WINDOW_PRESENCE:-0}"
export TSASR_FIRST_WINDOW_PRESENCE_PARALLEL="${TSASR_FIRST_WINDOW_PRESENCE_PARALLEL:-1}"
export TSASR_PRESENCE_PARALLEL="${TSASR_PRESENCE_PARALLEL:-serial}"
export TSASR_SERIAL_PRESENCE_NANO="${TSASR_SERIAL_PRESENCE_NANO:-1}"
# Retain prefix settlement when running the parallel benchmark.
export TSASR_NANO_WAIT_PREFETCH="${TSASR_NANO_WAIT_PREFETCH:-1}"
export TSASR_NANO_FUSED_RMS="${TSASR_NANO_FUSED_RMS:-1}"
export TSASR_NANO_FSMN_C0="${TSASR_NANO_FSMN_C0:-1}"
rms_args=(--no-nano-fused-rms)
if [[ "$TSASR_NANO_FUSED_RMS" == 1 ]]; then rms_args=(--nano-fused-rms); fi
export TSASR_PRESENCE_PREPARE_SPECTRAL="${TSASR_PRESENCE_PREPARE_SPECTRAL:-1}"
export TSASR_LSTM_MANIFEST="${TSASR_LSTM_MANIFEST:-$root/runtime_assets/fast_pipeline/dae/manifest.json}"
# The board driver creates this account's HDC socket here.
if [[ ! -d "$HOME/hdc_ppc" ]]; then mkdir -m 700 -p "$HOME/hdc_ppc"; fi
export TSASR_PRESENCE_FREEZE_AT_ENDPOINT="${TSASR_PRESENCE_FREEZE_AT_ENDPOINT:-0}"
export TSASR_PRESENCE_FREEZE_AT_B_FINAL="${TSASR_PRESENCE_FREEZE_AT_B_FINAL:-1}"
exec "$root/stream_server.sh" \
  --mode streaming --stream-first-chunk-seconds 2.0 \
  --stream-chunk-seconds 3.0 --stream-overlap-seconds 0.15 \
  --beams 1 --nano-prepack --nano-beam-backend shared \
  --nano-encoder-prepack --nano-pack-projections \
  --nano-joint-rope --nano-grouped-attention \
  "${rms_args[@]}" \
  --reuse-dae-cue --speculative-enrollment --presence-precompute --endpoint-dae-prefetch \
  --scheduler-policy "${TSASR_SCHEDULER_POLICY:-serial}" \
  --max-npu-concurrency "${TSASR_MAX_NPU_CONCURRENCY:-1}" "$@"
