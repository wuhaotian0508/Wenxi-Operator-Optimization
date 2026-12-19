#!/usr/bin/env python3
"""Resident beam=4/beam=1 A/B benchmark for the complete F210 pipeline."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--test-json", required=True)
    parser.add_argument("--model-path", default="model")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--presence-parallel", choices=("serial", "cpu_npu", "npu_streams", "auto"), default="serial")
    parser.add_argument("--output", default="output/f210/beam_ab.json")
    args = parser.parse_args()

    from run_test import _label_and_cer, load_test_json, resolve_audio_paths
    from tsasr_f210 import F210ModelPaths, F210TSASR
    from tsasr_f210.model import _seed_model_construction

    samples = load_test_json(args.test_json)
    model = F210TSASR(
        F210ModelPaths.from_root(Path(args.model_path)),
        device=args.device,
        nano_num_beams=4,
        presence_parallel=args.presence_parallel,
        lstm_manifest=Path(os.environ["TSASR_LSTM_MANIFEST"]) if os.environ.get("TSASR_LSTM_MANIFEST") else None,
        redim_manifest=Path(os.environ["TSASR_REDIM_MANIFEST"]) if os.environ.get("TSASR_REDIM_MANIFEST") else None,
    )
    report = {
        "status": "running", "device": args.device, "sample_count": len(samples),
        "presence_parallel": args.presence_parallel, "variants": {},
        "gate": {"max_cer_delta": 0.01, "max_false_accept_delta": 0,
                  "requires_latency_reduction": True},
    }

    try:
        for beams in (4, 1):
            rows, durations = [], []
            total_errors = total_reference = 0
            false_accepts = 0
            for sample in samples:
                resolved = resolve_audio_paths(sample, args.data_root)
                _seed_model_construction()
                started = time.perf_counter()
                result = model.infer(
                    Path(resolved.get("唤醒音频", resolved.get("enrollment_audio"))),
                    Path(resolved.get("识别音频", resolved.get("recognition_audio"))),
                    resolved.get("唤醒文本", resolved.get("enrollment_text")),
                    num_beams=beams,
                )
                if args.device.split(":")[0] in {"npu", "cuda"}:
                    getattr(model.accelerator, "synchronize")()
                elapsed = time.perf_counter() - started
                content = str(result["output"])
                label, cer, errors, reference_characters = _label_and_cer(sample, content)
                total_errors += errors
                total_reference += reference_characters
                if label == "NULL" and content != "NULL":
                    false_accepts += 1
                durations.append(elapsed)
                rows.append({"id": sample.get("id"), "content": content,
                             "label": label, "cer": cer, "seconds": elapsed,
                             "accepted": result.get("accepted")})
            report["variants"][str(beams)] = {
                "rows": rows,
                "cer": total_errors / total_reference if total_reference else None,
                "false_accepts": false_accepts,
                "mean_seconds": statistics.mean(durations) if durations else 0.0,
                "cold_seconds": durations[0] if durations else 0.0,
                "hot_count": max(0, len(durations) - 1),
                "hot_mean_seconds": statistics.mean(durations[1:]) if len(durations) > 1 else 0.0,
                "p50_seconds": statistics.median(durations[1:]) if len(durations) > 1 else (durations[0] if durations else 0.0),
                "p95_seconds": sorted(durations[1:])[max(0, int((len(durations) - 1) * .95) - 1)] if len(durations) > 1 else (durations[0] if durations else 0.0),
            }
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

        baseline = report["variants"]["4"]
        candidate = report["variants"]["1"]
        report["comparison"] = {
            "cer_delta": candidate["cer"] - baseline["cer"],
            "false_accept_delta": candidate["false_accepts"] - baseline["false_accepts"],
            "p50_speedup": baseline["p50_seconds"] / candidate["p50_seconds"] if candidate["p50_seconds"] else None,
            "mean_speedup": baseline["mean_seconds"] / candidate["mean_seconds"] if candidate["mean_seconds"] else None,
            "content_equal_rate": sum(
                a["content"] == b["content"]
                for a, b in zip(baseline["rows"], candidate["rows"], strict=True)
            ) / len(samples) if samples else 1.0,
        }
        comparison = report["comparison"]
        report["gate_passed"] = bool(
            comparison["cer_delta"] <= 0.01
            and comparison["false_accept_delta"] <= 0
            and comparison["p50_speedup"] is not None
            and comparison["p50_speedup"] > 1.0
        )
        report["status"] = "passed"
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report["comparison"], ensure_ascii=False))
        return 0
    finally:
        model.close()


if __name__ == "__main__":
    raise SystemExit(main())
