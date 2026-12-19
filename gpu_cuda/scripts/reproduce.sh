#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(cd "$root/.." && pwd)
python=${PYTHON:-/root/sj-tmp/junhao.he/hjh/DAE-TSE-Workspace/.conda/bin/python}

"$python" "$root/scripts/validate_four_schemes.py"

"$python" "$workspace/Former-Version-2/rejection/scripts/score_external_end2end_rejector.py" \
  --checkpoint "$workspace/Former-Version-2/rejection/optional_moss_v7/end2end_external_ctc_blend_v7.pkl" \
  --pairs "$workspace/Former-Version-2/rejection/eval_cache/testa_pack.npz" \
  --cbh /root/sj-tmp/binghao.cai/DAE-TSE-main/outputs/rr_eval_mossformer_clap_joint_v2_best/records.jsonl \
  --asr "$workspace/Former-Version-2/rejection/eval_cache/testa_asr_ctc.json" \
  --output "$root/outputs/方案A_new_clap_v2_moss_v7.json" \
  --device cpu

"$python" "$workspace/Former-Version-2/rejection/scripts/evaluate_gate_combinations.py" \
  --output "$root/outputs/gate_combination_ranking.json" --top 100

"$python" "$root/scripts/materialize_best.py"
