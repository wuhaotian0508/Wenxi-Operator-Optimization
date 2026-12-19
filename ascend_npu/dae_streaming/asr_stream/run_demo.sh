#!/usr/bin/env bash
# One-command demo launcher for the Orange Pi.
#
#   ./run_demo.sh                 # live microphone (needs audio access)
#   ./run_demo.sh --self-test     # load + warmup only
#   TSASR_DAE_DOWNSAMPLE=1 ./run_demo.sh      # exact DAE (slower)
#   TSASR_DAE_STREAM=0 ./run_demo.sh          # disable chunked DAE
#
# The account running this needs NPU + audio access.  On this board the
# HwHiAiUser account has both; other accounts need the LD_PRELOAD shim for
# NPU (davinci_redirect.so) and audio-group membership for the mic.
set -euo pipefail

B=/home/HwHiAiUser/work/liuzhengxiang/asr_stream
PY=/home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python
source /usr/local/Ascend/cann/set_env.sh
cd "$B"

export PATH=/home/HwHiAiUser/work/htw_hjh/asr/.venv/bin:$PATH
export PYTHONPATH="$B/src:/home/HwHiAiUser/work/htw_hjh/asr/src:$PYTHONPATH"
export NLTK_DATA="$B/model/nltk_data"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TSASR_OP_CACHE=/dev/shm/tsasr-op-cache
export TSASR_SCRATCH_DIR=/dev/shm/tsasr-f210
export TSASR_PREFETCH_PRESENCE=1
export TSASR_NANO_NUM_BEAMS="${TSASR_NANO_NUM_BEAMS:-1}"
export TSASR_REDIM_MANIFEST=/home/HwHiAiUser/work/htw_hjh/asr/output/f210/redim/manifest.json
export TSASR_LSTM_MANIFEST="${TSASR_LSTM_MANIFEST:-$B/om_small/manifest_mixboth.json}"
export TSASR_DAE_DOWNSAMPLE="${TSASR_DAE_DOWNSAMPLE:-2}"
export TSASR_DAE_STREAM="${TSASR_DAE_STREAM:-1}"
export TSASR_PRESENCE_EARLY="${TSASR_PRESENCE_EARLY:-1}"
export TSASR_PRESENCE_EARLY_THR="${TSASR_PRESENCE_EARLY_THR:-0.90}"
export TSASR_ASR_MODE="${TSASR_ASR_MODE:-cascade}"
export TSASR_CTC_CONF="${TSASR_CTC_CONF:-0.85}"
mkdir -p "$TSASR_OP_CACHE" "$TSASR_SCRATCH_DIR"

if [ ! -f /dev/shm/davinci_redirect.so ]; then
  echo "warning: /dev/shm/davinci_redirect.so missing (needed only if the account lacks HwBaseUser/HwDmUser)" >&2
fi
PRELOAD=""
[ -f /dev/shm/davinci_redirect.so ] && PRELOAD="LD_PRELOAD=/dev/shm/davinci_redirect.so"

echo "demo config: downsample=${TSASR_DAE_DOWNSAMPLE} stream=${TSASR_DAE_STREAM} beams=${TSASR_NANO_NUM_BEAMS} early=${TSASR_PRESENCE_EARLY} asr=${TSASR_ASR_MODE}"
env $PRELOAD "$PY" run_assistant.py \
  --full-f210 --display console \
  --wake-word 你好科慕 --wake-alias 你好科目 --wake-alias "hi colmo" \
  --wake-silence-ms 350 --command-silence-ms 700 \
  --result-seconds 6 "$@"
