#!/usr/bin/env python3
"""Benchmark the F4 KCE encoder with the shared operator optimizations."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/dae_tse"
sys.path[:0] = [str(SRC / "kce/src"), str(SRC)]


def timed(fn, iters: int) -> dict[str, float]:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    values.sort()
    return {
        "mean_ms": sum(values) / len(values),
        "p50_ms": values[len(values) // 2],
        "p95_ms": values[max(0, int(len(values) * 0.95) - 1)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    from wesep.modules.common.text import TCASREncoder

    device = torch.device("cuda")
    model = TCASREncoder(
        str(args.checkpoint),
        {"input_dim": 256, "num_layer": 3, "output_dim": 128},
        model_config_path=str(args.model_config),
    ).eval().to(device)
    # One 1-second request and one repeated keyword represent the cacheable F4 path.
    wav = torch.randn(1, 16000, device=device)
    # The released bilingual KCE checkpoint has a 74-entry phone vocabulary;
    # keep the smoke keyword inside that range (71=<sos>, 72=<eos>).
    keyword = torch.tensor([[71, 70, 72]], dtype=torch.long, device=device)
    keyword_len = torch.tensor([3], dtype=torch.long, device=device)

    def run() -> None:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            model(wav, [keyword, keyword_len])

    def measure(cache_size: int, fused: bool, sdpa: bool) -> tuple[dict, float]:
        model.keyword_cache_size = cache_size
        model.clear_keyword_cache()
        for module in model.modules():
            if hasattr(module, "_qkv_fused"):
                module._qkv_fused = fused
            if hasattr(module, "_kv_fused"):
                module._kv_fused = fused
            if hasattr(module, "use_sdpa"):
                module.use_sdpa = sdpa
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        stats = timed(run, args.iters)
        torch.cuda.synchronize()
        return stats, torch.cuda.max_memory_allocated(device) / 2**20

    baseline, baseline_mem = measure(0, False, False)
    optimized, optimized_mem = measure(0, True, True)
    # Prime the same keyword, then measure cache hits without clearing it.
    model.keyword_cache_size = 128
    model.clear_keyword_cache()
    for module in model.modules():
        if hasattr(module, "_qkv_fused"):
            module._qkv_fused = True
        if hasattr(module, "_kv_fused"):
            module._kv_fused = True
        if hasattr(module, "use_sdpa"):
            module.use_sdpa = True
    run()
    torch.cuda.reset_peak_memory_stats(device)
    cached = timed(run, args.iters)
    torch.cuda.synchronize()
    cached_mem = torch.cuda.max_memory_allocated(device) / 2**20

    qkv_count = sum(bool(getattr(x, "_qkv_fused", False)) for x in model.modules())
    kv_count = sum(bool(getattr(x, "_kv_shared_norm", False)) for x in model.modules())
    sdpa_count = sum(bool(getattr(x, "use_sdpa", False)) for x in model.modules())
    result = {
        "format": "former_version_4_kce_pipeline_benchmark_v1",
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint),
        "input": {"wav_samples": 16000, "keyword_tokens": 3},
        "operator_counts": {
            "qkv_fused_modules": qkv_count,
            "cross_kv_shared_norm_modules": kv_count,
            "sdpa_enabled_modules": sdpa_count,
            "keyword_cache_size": 128,
        },
        "baseline_eager": {**baseline, "peak_memory_mib": baseline_mem},
        "optimized_no_cache": {
            **optimized,
            "peak_memory_mib": optimized_mem,
            "speedup_p50": baseline["p50_ms"] / optimized["p50_ms"],
        },
        "optimized_cache_hit": {
            **cached,
            "peak_memory_mib": cached_mem,
            "speedup_vs_baseline_p50": baseline["p50_ms"] / cached["p50_ms"],
            "speedup_vs_no_cache_p50": optimized["p50_ms"] / cached["p50_ms"],
        },
        "notes": [
            "K/V fusion is conditional; real checkpoint LayerNorm parameters differ, so it is not active.",
            "SDPA backend selection is recorded by benchmark_attention_optimizations.py.",
            "The baseline toggles are an operator ablation, not a quality checkpoint.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
