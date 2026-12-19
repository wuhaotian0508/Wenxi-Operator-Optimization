#!/usr/bin/env python3
"""独立性能基准：测量常驻 DAE、Fun-ASR 或两者串联。

``stage_times`` 的结构是 ``阶段 -> 样本 -> 重复耗时(ms)``。最终报告将模型加载
耗时、逐阶段 P50/P95/RTF、CPU RSS、整卡显存和 PyTorch 显存分别保存，避免混淆
模型 allocator 内存与同卡其他进程占用。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from infra_benchmark.data import Sample, load_samples
from infra_benchmark.memory import MemoryMonitor, MemorySnapshot, snapshot
from infra_benchmark.metrics import summarize
from infra_benchmark.models import DAEModel, FunASRModel


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = Path(os.environ.get("DATASET_ROOT", "/data"))
DEFAULT_DAE_RELEASE = ROOT / "model/dae"
DEFAULT_DAE_CHECKPOINT = ROOT / "model/dae/dae_step_4000.pt"
DEFAULT_ASR_MODEL = ROOT / "model/funasr"


def parse_args() -> argparse.Namespace:
    """解析模型路径、样本范围、预热/重复次数和输出位置。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dae", "asr", "pipeline"], default="pipeline")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dae-release", type=Path, default=DEFAULT_DAE_RELEASE)
    parser.add_argument("--dae-checkpoint", type=Path, default=DEFAULT_DAE_CHECKPOINT)
    parser.add_argument("--asr-model", type=Path, default=DEFAULT_ASR_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu", type=int, default=0)
    parser.add_argument("--ranges", nargs="+", default=["0:30", "364:58"])
    parser.add_argument("--exclude-rows", type=int, nargs="*", default=[371, 393])
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-audio-seconds", type=float, default=10.0)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--language", default="\u4e2d\u6587")
    parser.add_argument("--itn", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--asr-backend", choices=["vllm", "pytorch"], default="vllm")
    parser.add_argument(
        "--compile-audio-encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="torch.compile only vLLM's audio encoder",
    )
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.12)
    parser.add_argument("--vllm-max-model-len", type=int, default=2048)
    parser.add_argument("--vllm-dtype", default="bf16")
    parser.add_argument(
        "--fallback-to-pytorch",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports/benchmark.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.max_audio_seconds <= 0 or args.repeats < 1 or args.warmups < 0:
        parser.error("max-audio-seconds/repeats must be positive; warmups must be >= 0")
    if not args.device.startswith("cuda"):
        parser.error("this benchmark requires a CUDA device")
    return args


def sync(device: torch.device) -> None:
    """等待指定 GPU 上的异步工作完成。"""

    torch.cuda.synchronize(device)


def timed(call: Callable[[], Any], device: torch.device) -> tuple[float, Any]:
    """在调用前后同步 CUDA，返回耗时毫秒数和调用结果。"""

    # CUDA kernel 默认异步提交；两端同步才能测到真实执行时间。
    sync(device)
    started = time.perf_counter_ns()
    output = call()
    sync(device)
    return (time.perf_counter_ns() - started) / 1_000_000, output


def hardware(physical_gpu: int) -> dict[str, Any]:
    """读取物理 GPU 名称、驱动版本和总显存。"""

    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(physical_gpu),
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, driver, memory = [value.strip() for value in output.split(",")]
    return {"gpu": name, "driver": driver, "gpu_memory_total_mib": int(memory)}


def memory_stage(
    physical_gpu: int, baseline: MemorySnapshot, label: str
) -> dict[str, Any]:
    """记录当前内存及其相对模型加载前基线的增量。"""

    current = snapshot(physical_gpu)
    return {
        "label": label,
        **current.as_dict(),
        "gpu_increment_mib": max(0, current.gpu_used_mib - baseline.gpu_used_mib),
        "cpu_rss_increment_mib": round(current.cpu_rss_mib - baseline.cpu_rss_mib, 1),
    }


def markdown(report: dict[str, Any]) -> str:
    """将结构化 JSON 报告渲染为便于查看的 Markdown 摘要。"""

    timing_rows = []
    for name, value in report["timing"].items():
        timing_rows.append(
            f"| {name} | {value['mean_per_audio_ms']:.3f} | {value['p50_ms']:.3f} | "
            f"{value['p95_ms']:.3f} | {value['duration_weighted_rtf']:.6f} |"
        )
    memory = report["memory"]
    return "\n".join(
        [
            "# Inference efficiency report",
            "",
            f"- Mode: `{report['config']['mode']}`",
            f"- GPU: {report['hardware']['gpu']}",
            f"- Audio count: {report['dataset']['successful_samples']}",
            f"- Total audio: {report['dataset']['total_audio_seconds']:.3f} s",
            "",
            "## Latency",
            "",
            "| Stage | Mean/audio (ms) | P50 (ms) | P95 (ms) | RTF |",
            "| --- | ---: | ---: | ---: | ---: |",
            *timing_rows,
            "",
            "## Memory",
            "",
            f"- Model GPU memory increment after load: **{memory['model_gpu_increment_mib']} MiB**",
            f"- Peak GPU memory increment: **{memory['gpu_increment_mib_peak']} MiB**",
            f"- Peak PyTorch allocated/reserved: **{memory['torch_peak_allocated_mib']:.1f} / "
            f"{memory['torch_peak_reserved_mib']:.1f} MiB**",
            f"- Peak CPU RSS: **{memory['cpu_rss_mib_peak']:.1f} MiB**",
            "",
            "GPU increments are relative to the device usage immediately before model loading. "
            "Use an otherwise idle GPU for sign-off measurements.",
            "",
        ]
    )


def main() -> None:
    """加载样本和模型，预热后重复计时，并写出 JSON/Markdown。"""

    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    baseline = snapshot(args.physical_gpu)
    samples = load_samples(
        args.dataset_root,
        args.ranges,
        set(args.exclude_rows),
        args.max_samples,
        args.max_audio_seconds,
    )
    if args.validate_only:
        paths = [args.dataset_root]
        if args.mode in {"dae", "pipeline"}:
            paths.extend([args.dae_release, args.dae_checkpoint])
        if args.mode in {"asr", "pipeline"}:
            paths.append(args.asr_model)
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError("missing paths: " + ", ".join(missing))
        print(json.dumps({"status": "ok", "samples": len(samples)}, ensure_ascii=False))
        return

    memory_stages = [memory_stage(args.physical_gpu, baseline, "before_model_load")]
    load_times: dict[str, float] = {}
    dae: DAEModel | None = None
    asr: FunASRModel | None = None
    if args.mode in {"dae", "pipeline"}:
        dae = DAEModel(ROOT, args.dae_release, args.dae_checkpoint, device)
        sync(device)
        load_times["dae_seconds"] = round(dae.load_seconds, 3)
        memory_stages.append(memory_stage(args.physical_gpu, baseline, "dae_loaded"))
    if args.mode in {"asr", "pipeline"}:
        asr = FunASRModel(
            args.asr_model,
            args.device,
            args.max_new_tokens,
            backend=args.asr_backend,
            compile_audio_encoder=args.compile_audio_encoder,
            compile_mode=args.compile_mode,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            max_model_len=args.vllm_max_model_len,
            dtype=args.vllm_dtype,
            fallback_to_pytorch=args.fallback_to_pytorch,
        )
        sync(device)
        load_times["asr_seconds"] = round(asr.load_seconds, 3)
        memory_stages.append(memory_stage(args.physical_gpu, baseline, "asr_loaded"))

    language = None if args.language.lower() in {"auto", "none"} else args.language
    stage_times: dict[str, list[list[float]]] = {}
    if dae is not None:
        stage_times["dae"] = []
    if asr is not None:
        stage_times["asr"] = []
    if args.mode == "pipeline":
        stage_times["pipeline"] = []
    predictions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    def run_once(sample: Sample) -> tuple[dict[str, float], str]:
        """运行一条样本，返回各阶段毫秒耗时和识别文本。"""

        values: dict[str, float] = {}
        separated = sample.mix
        pipeline_started = time.perf_counter_ns()
        if dae is not None:
            elapsed, output = timed(
                lambda: dae.infer(sample.mix, sample.keyword), device
            )
            if not torch.isfinite(output).all():
                raise RuntimeError("DAE produced non-finite samples")
            separated = output.squeeze(0).cpu().float().numpy()
            values["dae"] = elapsed
        text = ""
        if asr is not None:
            elapsed, text = timed(
                lambda: asr.infer(separated, language, args.itn), device
            )
            values["asr"] = elapsed
        if args.mode == "pipeline":
            sync(device)
            values["pipeline"] = (time.perf_counter_ns() - pipeline_started) / 1_000_000
        return values, text

    first_valid: Sample | None = None
    for sample in samples:
        try:
            for _ in range(args.warmups if first_valid is None else 0):
                run_once(sample)
            first_valid = sample
            break
        except ValueError as error:
            skipped.append({"row": sample.row, "reason": str(error)})
    if first_valid is None:
        raise RuntimeError("no valid sample remained after keyword processing")

    torch.cuda.reset_peak_memory_stats(device)
    with MemoryMonitor(args.physical_gpu) as monitor:
        for position, sample in enumerate(samples, start=1):
            if any(item["row"] == sample.row for item in skipped):
                continue
            current = {name: [] for name in stage_times}
            prediction = ""
            try:
                for _ in range(args.repeats):
                    values, prediction = run_once(sample)
                    for name, value in values.items():
                        current[name].append(value)
            except ValueError as error:
                skipped.append({"row": sample.row, "reason": str(error)})
                continue
            for name, values in current.items():
                stage_times[name].append(values)
            predictions.append(
                {
                    "row": sample.row,
                    "audio_seconds": round(sample.duration_s, 3),
                    "prediction": prediction,
                    "reference": sample.reference,
                    "mean_ms": {
                        name: round(statistics.mean(values), 3)
                        for name, values in current.items()
                    },
                }
            )
            print(
                f"progress={position}/{len(samples)} row={sample.row} "
                + " ".join(
                    f"{name}={statistics.mean(values):.1f}ms"
                    for name, values in current.items()
                ),
                flush=True,
            )

    durations = [item["audio_seconds"] for item in predictions]
    timing = {name: summarize(values, durations) for name, values in stage_times.items()}
    monitored = monitor.report(baseline)
    loaded = memory_stages[-1]
    report = {
        "config": {
            "mode": args.mode,
            "device": args.device,
            "physical_gpu": args.physical_gpu,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "max_audio_seconds": args.max_audio_seconds,
            "language": language,
            "itn": args.itn,
            "asr_backend": args.asr_backend,
            "compile_audio_encoder": args.compile_audio_encoder,
            "compile_mode": args.compile_mode,
            "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
            "vllm_max_model_len": args.vllm_max_model_len,
            "vllm_dtype": args.vllm_dtype,
            "fallback_to_pytorch": args.fallback_to_pytorch,
        },
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "hardware": hardware(args.physical_gpu),
        "models": {
            "dae_release": str(args.dae_release) if dae else None,
            "dae_checkpoint": str(args.dae_checkpoint) if dae else None,
            "asr_model": str(args.asr_model) if asr else None,
            "load_time": load_times,
            "dae_load_stats": dae.load_stats if dae else None,
            "asr_runtime": asr.runtime_info() if asr else None,
        },
        "dataset": {
            "root": str(args.dataset_root),
            "requested_samples": len(samples),
            "successful_samples": len(predictions),
            "skipped": skipped,
            "total_audio_seconds": round(sum(durations), 3),
        },
        "timing": timing,
        "memory": {
            "baseline": baseline.as_dict(),
            "stages": memory_stages,
            "model_gpu_increment_mib": loaded["gpu_increment_mib"],
            **monitored,
            "torch_peak_allocated_mib": round(
                torch.cuda.max_memory_allocated(device) / 2**20, 1
            ),
            "torch_peak_reserved_mib": round(
                torch.cuda.max_memory_reserved(device) / 2**20, 1
            ),
        },
        "per_audio": predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_path = args.output.with_suffix(".md")
    summary_path.write_text(markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {"json": str(args.output), "markdown": str(summary_path), "timing": timing},
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
