#!/usr/bin/env python3
"""Fair F210 benchmark: cold load, hot recognition, stage timing and rejection metrics.

Each variant loads a fresh model, measures the first request separately, runs
warmups, then evaluates every labeled sample.  Variants are therefore suitable
for comparing beam size and presence scheduling without sharing compilation
state between configurations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    ordered = sorted(values)
    return {
        "count": len(values), "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": ordered[max(0, math.ceil(len(values) * .95) - 1)],
        "min": min(values), "max": max(values),
    }


def summarize_quality(rows: list[dict]) -> dict:
    positives = [r for r in rows if r["label"] != "NULL"]
    negatives = [r for r in rows if r["label"] == "NULL"]
    accepted_positive = [r for r in positives if r["accepted"]]
    rejected_positive = [r for r in positives if not r["accepted"]]
    rejected_negative = [r for r in negatives if not r["accepted"]]
    false_accepts = [r for r in negatives if r["accepted"]]
    errors = sum(r["errors"] for r in positives)
    reference = sum(r["reference_characters"] for r in positives)
    return {
        "sample_count": len(rows),
        "positive_count": len(positives), "negative_count": len(negatives),
        "positive_accept_rate": len(accepted_positive) / len(positives) if positives else None,
        "positive_false_reject_rate": len(rejected_positive) / len(positives) if positives else None,
        "negative_reject_rate": len(rejected_negative) / len(negatives) if negatives else None,
        "false_accept_rate": len(false_accepts) / len(negatives) if negatives else None,
        "rejection_rate_all": sum(not r["accepted"] for r in rows) / len(rows) if rows else None,
        "false_accept_ids": [r["id"] for r in false_accepts],
        "false_reject_ids": [r["id"] for r in rejected_positive],
        "cer_positive": errors / reference if reference else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--test-json", required=True)
    parser.add_argument("--model-path", default="model")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", default="output/f210/benchmark_suite.json")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--hot-repeats", type=int, default=1)
    parser.add_argument("--beams", default="4", help="comma-separated beam variants, e.g. 4,1")
    parser.add_argument("--presence-modes", default="serial,cpu_npu",
                        help="comma-separated presence modes")
    parser.add_argument("--skip-negative", action="store_true")
    args = parser.parse_args()

    import numpy as np
    import torch
    from run_test import _label_and_cer, load_test_json, resolve_audio_paths, _proc_metrics
    from tsasr_f210 import F210ModelPaths, F210TSASR
    from tsasr_f210.model import _seed_model_construction

    samples = load_test_json(args.test_json)
    if args.skip_negative:
        samples = [s for s in samples if str(s.get("识别文本", s.get("label", ""))).upper() != "NULL"]
    variants = [(int(beam), mode) for beam in (x.strip() for x in args.beams.split(","))
                for mode in (x.strip() for x in args.presence_modes.split(","))]
    report = {
        "status": "running", "device": args.device,
        "dataset": str(Path(args.test_json).resolve()), "sample_count": len(samples),
        "warmups": args.warmups, "hot_repeats": args.hot_repeats,
        "variants": {}, "environment": {
            "torch": torch.__version__, "threads": torch.get_num_threads(),
            "npu": args.device.startswith("npu"),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    def seed():
        _seed_model_construction()
        if args.device.startswith("npu"):
            torch.npu.manual_seed_all(torch.initial_seed())

    for beams, mode in variants:
        key = f"beam{beams}_{mode}"
        model = None
        variant = {"beam": beams, "presence_parallel": mode, "status": "running",
                   "load_seconds": None, "cold": None, "warmups": [], "hot": [],
                   "errors": []}
        report["variants"][key] = variant
        save()
        try:
            load_started = time.perf_counter()
            model = F210TSASR(
                F210ModelPaths.from_root(Path(args.model_path)), device=args.device,
                nano_num_beams=beams, presence_parallel=mode,
                lstm_manifest=Path(os.environ["TSASR_LSTM_MANIFEST"]) if os.environ.get("TSASR_LSTM_MANIFEST") else None,
                redim_manifest=Path(os.environ["TSASR_REDIM_MANIFEST"]) if os.environ.get("TSASR_REDIM_MANIFEST") else None,
            )
            variant["load_seconds"] = time.perf_counter() - load_started
            cold_recorded = False
            for repeat in range(args.warmups + args.hot_repeats):
                for sample in samples:
                    resolved = resolve_audio_paths(sample, args.data_root)
                    seed()
                    started = time.perf_counter()
                    try:
                        result = model.infer(
                            Path(resolved.get("唤醒音频", resolved.get("enrollment_audio"))),
                            Path(resolved.get("识别音频", resolved.get("recognition_audio"))),
                            resolved.get("唤醒文本", resolved.get("enrollment_text")),
                        )
                        if args.device.split(":")[0] in {"npu", "cuda"}:
                            model.accelerator.synchronize()
                        elapsed = time.perf_counter() - started
                        label, cer, errors, reference_characters = _label_and_cer(sample, result["output"])
                        row = {
                            "id": sample.get("id"), "label": label,
                            "output": result["output"], "accepted": bool(result["accepted"]),
                            "cer": cer, "errors": errors,
                            "reference_characters": reference_characters,
                            "seconds": elapsed,
                            "stage_timings": result.get("stage_timings", {}),
                            "presence_schedule": result.get("presence_schedule"),
                        }
                        if not cold_recorded:
                            variant["cold"] = row
                            cold_recorded = True
                        if repeat < args.warmups:
                            variant["warmups"].append(row)
                        else:
                            variant["hot"].append(row)
                    except Exception as exc:
                        variant["errors"].append({"id": sample.get("id"), "error": str(exc)})
                        raise
                save()
            hot = variant["hot"]
            variant["hot_summary"] = {
                "total": stats([r["seconds"] for r in hot]),
                "extract": stats([r["stage_timings"].get("extract", {}).get("total_seconds", 0.0) for r in hot]),
                "presence": stats([r["stage_timings"].get("presence_wall_seconds", 0.0) for r in hot]),
                "decode": stats([r["stage_timings"].get("decode_seconds", 0.0) for r in hot]),
                "enrollment_dae": stats([r["stage_timings"].get("extract", {}).get("enrollment_dae_seconds", 0.0) for r in hot]),
                "command_dae": stats([r["stage_timings"].get("extract", {}).get("command_dae_seconds", 0.0) for r in hot]),
                "process": _proc_metrics(),
            }
            variant["quality"] = summarize_quality(hot)
            variant["status"] = "passed"
        except Exception as exc:
            variant["status"] = "failed"
            variant["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if model is not None:
                model.close()
        save()

    report["status"] = "passed" if all(v["status"] == "passed" for v in report["variants"].values()) else "failed"
    save()
    print(json.dumps({k: {"hot": v.get("hot_summary"), "quality": v.get("quality")}
                      for k, v in report["variants"].items()}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
