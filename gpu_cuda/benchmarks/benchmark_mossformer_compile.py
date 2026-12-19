#!/usr/bin/env python3
"""Benchmark eager versus torch.compile for the packaged MossFormer2 model."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import torch

from infra_benchmark.rejection import MossFormerSeparator


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", default="reduce-overhead")
    parser.add_argument("--dynamic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/mossformer-compile.json",
    )
    return parser.parse_args()


def load_audio(path: Path) -> np.ndarray:
    waveform, sample_rate = sf.read(path, dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != 16000:
        raise ValueError(f"expected 16 kHz audio, got {sample_rate}: {path}")
    return np.ascontiguousarray(waveform)


def timed(
    device: torch.device, call: Callable[[], list[torch.Tensor]]
) -> tuple[float, list[torch.Tensor]]:
    torch.cuda.synchronize(device)
    started = time.perf_counter_ns()
    output = call()
    torch.cuda.synchronize(device)
    return (time.perf_counter_ns() - started) / 1_000_000, output


def measure(
    model: Callable[[torch.Tensor], list[torch.Tensor]],
    value: torch.Tensor,
    device: torch.device,
    warmups: int,
    repeats: int,
) -> tuple[list[float], list[torch.Tensor], float]:
    for _ in range(warmups):
        model(value)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated = torch.cuda.memory_allocated(device)
    timings = []
    output = []
    for _ in range(repeats):
        elapsed, output = timed(device, lambda: model(value))
        timings.append(elapsed)
    peak_delta = (torch.cuda.max_memory_allocated(device) - allocated) / 1024**2
    return timings, output, peak_delta


def main() -> None:
    args = parse_args()
    if args.warmups < 0 or args.repeats < 1:
        raise ValueError("warmups must be non-negative and repeats must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires CUDA")
    torch.cuda.set_device(device)
    waveform = load_audio(args.audio)
    value = torch.from_numpy(waveform).unsqueeze(0).to(device)
    separator = MossFormerSeparator(
        ROOT / "src", ROOT / "model/mossformer/last_best_checkpoint.pt", device
    )
    eager = separator.model
    eager_times, eager_output, eager_peak = measure(
        eager, value, device, args.warmups, args.repeats
    )
    eager_p50 = statistics.median(eager_times)
    allocated_before_compile = torch.cuda.memory_allocated(device)
    reserved_before_compile = torch.cuda.memory_reserved(device)

    compiled = torch.compile(eager, mode=args.mode, dynamic=args.dynamic)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    compile_started = time.perf_counter_ns()
    try:
        compile_ms, compiled_output = timed(device, lambda: compiled(value))
    except Exception as error:
        compile_failure_ms = (time.perf_counter_ns() - compile_started) / 1_000_000
        report = {
            "status": "compile_failed",
            "audio": str(args.audio),
            "audio_samples": len(waveform),
            "audio_seconds": len(waveform) / 16000,
            "compile": {"mode": args.mode, "dynamic": args.dynamic},
            "compile_failure_ms": compile_failure_ms,
            "compile_error": f"{type(error).__name__}: {error}",
            "timing_ms": {"eager_p50": eager_p50},
            "activation_peak_increment_mib": {"eager": eager_peak},
            "resident_allocated_mib": torch.cuda.memory_allocated(device) / 1024**2,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    allocated_after_first_compiled = torch.cuda.memory_allocated(device)
    reserved_after_first_compiled = torch.cuda.memory_reserved(device)
    first_compiled_peak_delta = (
        torch.cuda.max_memory_allocated(device) - allocated_before_compile
    ) / 1024**2
    compiled_times, compiled_output, compiled_peak = measure(
        compiled, value, device, args.warmups, args.repeats
    )
    eager_flat = torch.cat([output.flatten() for output in eager_output]).float()
    compiled_flat = torch.cat([output.flatten() for output in compiled_output]).float()
    difference = eager_flat - compiled_flat
    source_max_abs_diff = [
        float((left - right).abs().max())
        for left, right in zip(eager_output, compiled_output)
    ]
    compiled_p50 = statistics.median(compiled_times)
    report = {
        "status": "ok",
        "audio": str(args.audio),
        "audio_samples": len(waveform),
        "audio_seconds": len(waveform) / 16000,
        "compile": {"mode": args.mode, "dynamic": args.dynamic},
        "first_compiled_forward_ms": compile_ms,
        "timing_ms": {
            "eager_p50": eager_p50,
            "compiled_p50": compiled_p50,
            "speedup": eager_p50 / compiled_p50,
            "eager_values": eager_times,
            "compiled_values": compiled_times,
        },
        "activation_peak_increment_mib": {
            "eager": eager_peak,
            "compiled": compiled_peak,
            "first_compiled_forward": first_compiled_peak_delta,
        },
        "compile_memory_mib": {
            "allocated_before": allocated_before_compile / 1024**2,
            "allocated_after_first": allocated_after_first_compiled / 1024**2,
            "reserved_before": reserved_before_compile / 1024**2,
            "reserved_after_first": reserved_after_first_compiled / 1024**2,
        },
        "numerics": {
            "source_max_abs_waveform_diff": source_max_abs_diff,
            "max_abs_waveform_diff": max(source_max_abs_diff),
            "mse": float(difference.square().mean()),
            "cosine_similarity": float(
                torch.nn.functional.cosine_similarity(
                    eager_flat.unsqueeze(0), compiled_flat.unsqueeze(0)
                ).item()
            ),
            "eager_max_abs": float(eager_flat.abs().max()),
        },
        "resident_allocated_mib": torch.cuda.memory_allocated(device) / 1024**2,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
