#!/usr/bin/env python3
"""Measure resident and per-stage inference memory for the full redimnet chain."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from infra_benchmark.audio import load_audio
from infra_benchmark.memory import MemoryMonitor, snapshot
from infra_benchmark.models import DAEModel, FunASRModel
from infra_benchmark.rejection import (
    ClapIPAValidator,
    MossFormerSeparator,
    ReDimNetSpeakerVerifier,
)


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/root/sj-tmp/data/test_sets/datasetA"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--monitor-interval", type=float, default=0.02)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/stage-memory-redimnet.json",
    )
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1 or args.monitor_interval <= 0:
        parser.error("warmups must be >= 0; repeats/monitor-interval must be positive")
    return args


def sync(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def memory_reading(physical_gpu: int, device: torch.device) -> dict[str, float | int]:
    sync(device)
    reading = snapshot(physical_gpu)
    return {
        **reading.as_dict(),
        "torch_allocated_mib": round(torch.cuda.memory_allocated(device) / 2**20, 3),
        "torch_reserved_mib": round(torch.cuda.memory_reserved(device) / 2**20, 3),
    }


def load_component(
    name: str,
    factory: Callable[[], Any],
    physical_gpu: int,
    device: torch.device,
    previous: dict[str, float | int],
) -> tuple[Any, dict[str, Any]]:
    started = time.perf_counter()
    component = factory()
    current = memory_reading(physical_gpu, device)
    report = {
        "component": name,
        "load_seconds": round(time.perf_counter() - started, 3),
        **current,
        "gpu_increment_from_previous_mib": current["gpu_used_mib"]
        - previous["gpu_used_mib"],
        "cpu_rss_increment_from_previous_mib": round(
            current["cpu_rss_mib"] - previous["cpu_rss_mib"], 1
        ),
        "torch_allocated_increment_from_previous_mib": round(
            current["torch_allocated_mib"] - previous["torch_allocated_mib"], 3
        ),
    }
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return component, report


def measure_stage(
    name: str,
    call: Callable[[], Any],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[Any, dict[str, Any]]:
    sync(device)
    before = memory_reading(args.physical_gpu, device)
    torch.cuda.reset_peak_memory_stats(device)
    with MemoryMonitor(args.physical_gpu, interval_s=args.monitor_interval) as monitor:
        output = call()
        sync(device)
    peak_allocated_mib = torch.cuda.max_memory_allocated(device) / 2**20
    peak_reserved_mib = torch.cuda.max_memory_reserved(device) / 2**20
    gpu_peak_mib = max(item.gpu_used_mib for item in monitor.samples)
    cpu_peak_mib = max(item.cpu_rss_mib for item in monitor.samples)
    report = {
        "stage": name,
        "torch_allocated_before_mib": before["torch_allocated_mib"],
        "torch_peak_allocated_mib": round(peak_allocated_mib, 3),
        "torch_activation_peak_increment_mib": round(
            max(0.0, peak_allocated_mib - float(before["torch_allocated_mib"])), 3
        ),
        "torch_peak_reserved_mib": round(peak_reserved_mib, 3),
        "gpu_used_mib_before": before["gpu_used_mib"],
        "gpu_used_mib_peak": gpu_peak_mib,
        "gpu_peak_increment_mib": max(
            0,
            int(gpu_peak_mib) - int(before["gpu_used_mib"]),
        ),
        "cpu_rss_mib_before": before["cpu_rss_mib"],
        "cpu_rss_mib_peak": cpu_peak_mib,
        "monitor_samples": len(monitor.samples),
    }
    return output, report


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    dataset_root = args.dataset_root.resolve()
    wake = load_audio(dataset_root / "pos/kws_0.wav", 12.0, normalize=False)
    mix = load_audio(dataset_root / "pos/cmd_0.wav", 12.0, normalize=False)
    keyword = "你好科慕"
    keyword_ipa = "ni3 hao3 ke1 mu4"

    initial = memory_reading(args.physical_gpu, device)
    loads: list[dict[str, Any]] = []
    previous = initial

    dae, reading = load_component(
        "DAE-TSE",
        lambda: DAEModel(
            ROOT, ROOT / "model/dae", ROOT / "model/dae/dae_step_4000.pt", device
        ),
        args.physical_gpu,
        device,
        previous,
    )
    loads.append(reading)
    previous = reading
    asr, reading = load_component(
        "Fun-ASR-vLLM",
        lambda: FunASRModel(
            ROOT / "model/funasr",
            str(device),
            512,
            backend="vllm",
            compile_audio_encoder=True,
            compile_mode="reduce-overhead",
            gpu_memory_utilization=0.12,
            max_model_len=2048,
            dtype="bf16",
            fallback_to_pytorch=False,
        ),
        args.physical_gpu,
        device,
        previous,
    )
    loads.append(reading)
    previous = reading
    mossformer, reading = load_component(
        "MossFormer2",
        lambda: MossFormerSeparator(
            ROOT / "src", ROOT / "model/mossformer/last_best_checkpoint.pt", device
        ),
        args.physical_gpu,
        device,
        previous,
    )
    loads.append(reading)
    previous = reading
    clap, reading = load_component(
        "CLAP-IPA-base",
        lambda: ClapIPAValidator(
            ROOT / "model/clap_ipa",
            ROOT / "src/clap_ipa",
            device,
            speech_checkpoint=ROOT / "model/clap_ipa/speech_step_003000.pt",
        ),
        args.physical_gpu,
        device,
        previous,
    )
    loads.append(reading)
    previous = reading
    redimnet, reading = load_component(
        "ReDimNet2-B6",
        lambda: ReDimNetSpeakerVerifier(
            ROOT / "src",
            ROOT / "model/redimnet/b6-vb2+vox2+cnc2_v0-lm.pt",
            device,
            0.48,
        ),
        args.physical_gpu,
        device,
        previous,
    )
    loads.append(reading)

    def run_sequence() -> dict[str, Any]:
        wake_sources = mossformer.separate(wake)
        cmd_sources = mossformer.separate(mix)
        clap_scores = clap.score_sources(wake_sources, keyword_ipa, batch_sources=True)
        enroll = wake_sources[int(np.argmax(clap_scores))]
        redimnet.score_sources(enroll, cmd_sources, batch_sources=True)
        dae_output = dae.infer(mix, keyword).squeeze(0).float().cpu().numpy()
        text = asr.infer(dae_output, "中文", False)
        return {
            "wake_sources": wake_sources,
            "cmd_sources": cmd_sources,
            "enroll": enroll,
            "dae_output": dae_output,
            "text": text,
        }

    cached: dict[str, Any] | None = None
    for warmup in range(args.warmups):
        cached = run_sequence()
        print(f"warmup={warmup + 1}/{args.warmups}", flush=True)
    if cached is None:
        cached = run_sequence()
    post_warmup = memory_reading(args.physical_gpu, device)

    rows: dict[str, list[dict[str, Any]]] = {
        name: []
        for name in (
            "wake_mossformer",
            "cmd_mossformer",
            "clap_enroll",
            "redimnet_presence",
            "dae",
            "asr",
        )
    }
    for repeat in range(args.repeats):
        wake_sources, result = measure_stage(
            "wake_mossformer", lambda: mossformer.separate(wake), args, device
        )
        rows["wake_mossformer"].append(result)
        cmd_sources, result = measure_stage(
            "cmd_mossformer", lambda: mossformer.separate(mix), args, device
        )
        rows["cmd_mossformer"].append(result)
        clap_scores, result = measure_stage(
            "clap_enroll",
            lambda: clap.score_sources(wake_sources, keyword_ipa, batch_sources=True),
            args,
            device,
        )
        rows["clap_enroll"].append(result)
        enroll = wake_sources[int(np.argmax(clap_scores))]
        _, result = measure_stage(
            "redimnet_presence",
            lambda: redimnet.score_sources(enroll, cmd_sources, batch_sources=True),
            args,
            device,
        )
        rows["redimnet_presence"].append(result)
        dae_output, result = measure_stage(
            "dae", lambda: dae.infer(mix, keyword), args, device
        )
        rows["dae"].append(result)
        waveform = dae_output.squeeze(0).float().cpu().numpy()
        text, result = measure_stage(
            "asr", lambda: asr.infer(waveform, "中文", False), args, device
        )
        rows["asr"].append(result)
        print(f"repeat={repeat + 1}/{args.repeats} text={text}", flush=True)

    stages = {}
    for name, values in rows.items():
        stages[name] = {
            "torch_allocated_before_mib": round(
                statistics.median(
                    item["torch_allocated_before_mib"] for item in values
                ),
                3,
            ),
            "torch_peak_allocated_mib": max(
                item["torch_peak_allocated_mib"] for item in values
            ),
            "torch_activation_peak_increment_mib": max(
                item["torch_activation_peak_increment_mib"] for item in values
            ),
            "torch_peak_reserved_mib": max(
                item["torch_peak_reserved_mib"] for item in values
            ),
            "gpu_used_mib_before": round(
                statistics.median(item["gpu_used_mib_before"] for item in values)
            ),
            "gpu_used_mib_peak": max(item["gpu_used_mib_peak"] for item in values),
            "gpu_peak_increment_mib": max(
                item["gpu_peak_increment_mib"] for item in values
            ),
            "cpu_rss_mib_peak": max(item["cpu_rss_mib_peak"] for item in values),
        }

    report = {
        "method": {
            "gpu": "NVIDIA GeForce RTX 4090 D",
            "physical_gpu": args.physical_gpu,
            "device": args.device,
            "sample": "DatasetA pos row 0",
            "wake_seconds": round(len(wake) / 16000, 3),
            "cmd_seconds": round(len(mix) / 16000, 3),
            "warmups": args.warmups,
            "repeats": args.repeats,
            "batch_clap_sources": True,
            "batch_redimnet_sources": True,
            "vllm_gpu_memory_utilization": 0.12,
            "compile_audio_encoder": True,
            "resident_note": "cumulative nvidia-smi readings; increments follow load order",
            "activation_note": "max PyTorch allocated minus allocated immediately before each stage",
        },
        "initial": initial,
        "model_loads": loads,
        "post_warmup": post_warmup,
        "post_measurement": memory_reading(args.physical_gpu, device),
        "stages": stages,
        "asr_runtime": asr.runtime_info(),
        "output_text": cached["text"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
