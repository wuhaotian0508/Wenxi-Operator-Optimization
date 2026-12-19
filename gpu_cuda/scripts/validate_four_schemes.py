#!/usr/bin/env python3
"""Validate that all F4 candidate configs share the same operator profile."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "config/operator_optimization_profile.json"
CONFIGS = [
    ROOT / "config/方案1_旧CLAP_v7.json",
    ROOT / "config/方案2_新CLAP_v2_v7.json",
    ROOT / "config/方案3_ReDimNet三尺度Persona.json",
    ROOT / "config/方案4_新CLAP与Persona_AND.json",
]


def main() -> None:
    profile = json.loads(PROFILE.read_text())
    common = profile["common_optimizations"]
    required = (
        "shared_kce_cue_for_wake_and_command",
        "dae_grouped_subbands",
        "clap_candidate_source_batching",
        "redimnet_candidate_source_batching",
        "kce_self_attention_qkv_fusion",
        "kce_cross_attention_kv_fusion",
        "kce_cross_attention_kv_cache",
        "sdpa_flash_attention",
    )
    assert all(key in common for key in required)
    assert profile["asr_backend"] == "funasr.AutoModelVLLM"
    assert profile["asr_backend_required"] is True
    assert profile["torch_compile"]["enabled"] is True
    runtime = profile["runtime_kernel_policy"]
    assert runtime["max_speed_safe_mode"] is True
    assert runtime["cudnn_benchmark"] is True
    assert runtime["tf32_matmul"] is True
    assert runtime["sdpa_flash_memory_efficient_math_backends"] is True
    assert profile["additional_operators"]["funasr_ctc_removal"]
    for config_path in CONFIGS:
        data = json.loads(config_path.read_text())
        assert data["operator_profile"] == "config/operator_optimization_profile.json"
        assert set(data["metrics"]) >= {"CER", "RR", "positive_recall", "accuracy_points_out_of_80"}
    print("F4 schemes: 4")
    print("shared operator profile: OK")
    print("required optimization operators: OK")


if __name__ == "__main__":
    main()
