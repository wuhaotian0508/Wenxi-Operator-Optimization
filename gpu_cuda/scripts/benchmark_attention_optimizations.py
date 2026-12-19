"""Benchmark KCE cross-attention K/V fusion, cache, and SDPA kernels."""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
MODULES = {
    "Version-0": ROOT / "Former-Version-0/kce/src/kce/model/NetModules.py",
    "Version-1": ROOT / "Former-Version-1/src/dae_tse/kce/src/kce/model/NetModules.py",
    "Version-2": ROOT / "Former-Version-2/src/dae_tse/kce/src/kce/model/NetModules.py",
    "Version-4": ROOT / "Former-Version-4/src/dae_tse/kce/src/kce/model/NetModules.py",
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timed(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    values = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    values.sort()
    return {
        "mean_ms": sum(values) / len(values),
        "p50_ms": values[len(values) // 2],
        "p95_ms": values[int(len(values) * 0.95) - 1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    device = torch.device("cuda")
    torch.manual_seed(20260904)
    result = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device),
        "shape": {"batch": 4, "query": 128, "keyword": 32, "features": 256},
        "versions": {},
    }
    for version, path in MODULES.items():
        nm = load_module(f"nm_{version.replace('-', '_')}", path)
        torch.cuda.empty_cache()
        module = nm.MultiHeadCrossAtt(4, 256, norm="LayerNorm").to(device).eval()
        # Isolate projection fusion/cache cost from the separate SDPA test.
        module.use_sdpa = False
        q = torch.randn(4, 128, 256, device=device)
        x = torch.randn(4, 32, 256, device=device)

        module._kv_fused = False
        torch.cuda.reset_peak_memory_stats(device)
        eager_out, _ = module(q, x, x, softmax=False)
        torch.cuda.synchronize()
        eager_mem = torch.cuda.max_memory_allocated(device) / 2**20
        eager_time = timed(lambda: module(q, x, x, softmax=False), iters=args.iters)

        module.fuse_for_inference()
        torch.cuda.reset_peak_memory_stats(device)
        fused_out, _ = module(q, x, x, softmax=False)
        torch.cuda.synchronize()
        fused_mem = torch.cuda.max_memory_allocated(device) / 2**20
        fused_time = timed(lambda: module(q, x, x, softmax=False), iters=args.iters)

        kv = module.project_kv(x, x)
        cached_out, _ = module(q, x, x, softmax=False, kv_cache=kv)
        torch.cuda.synchronize()
        cached_time = timed(
            lambda: module(q, x, x, softmax=False, kv_cache=kv), iters=args.iters
        )
        result["versions"][version] = {
            "eager": eager_time,
            "fused": fused_time,
            "cached": cached_time,
            "speedup_fused": eager_time["p50_ms"] / fused_time["p50_ms"],
            "speedup_cached": eager_time["p50_ms"] / cached_time["p50_ms"],
            "peak_mib_eager": eager_mem,
            "peak_mib_fused": fused_mem,
            "max_abs_diff_fused": float((eager_out - fused_out).abs().max().item()),
            "max_abs_diff_cached": float((fused_out - cached_out).abs().max().item()),
            "kv_shapes": [list(t.shape) for t in kv],
            "kv_fusion_active": bool(getattr(module, "_kv_shared_norm", False)),
        }

    # Check which SDPA backend is actually selected by PyTorch on this GPU.
    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        q = torch.randn(1, 4, 128, 64, device=device, dtype=torch.float16)
        k = torch.randn(1, 4, 32, 64, device=device, dtype=torch.float16)
        v = torch.randn(1, 4, 32, 64, device=device, dtype=torch.float16)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            torch.nn.functional.scaled_dot_product_attention(q, k, v)
        names = [e.key for e in prof.key_averages()]
        result["sdpa_profiler_keys"] = [
            n for n in names if "scaled_dot_product" in n or "flash" in n.lower() or "cutlass" in n.lower()
        ]

        # KCE's padded-keyword mask takes the memory-efficient SDPA route.
        nm = load_module("nm_sdpa_masked", MODULES["Version-1"])
        cross = nm.MultiHeadCrossAtt(4, 256, norm="LayerNorm").to(device).eval()
        cross.use_sdpa = True
        q = torch.randn(1, 4, 128, 64, device=device, dtype=torch.float16)
        k = torch.randn(1, 4, 32, 64, device=device, dtype=torch.float16)
        v = torch.randn(1, 4, 32, 64, device=device, dtype=torch.float16)
        valid_mask = torch.ones(1, 32, device=device, dtype=torch.bool)
        valid_mask[:, 24:] = False
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=valid_mask[:, None, None, :]
            )
        names = [e.key for e in prof.key_averages()]
        result["sdpa_masked_profiler_keys"] = [
            n for n in names if "scaled_dot_product" in n or "flash" in n.lower() or "cutlass" in n.lower()
        ]

    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
