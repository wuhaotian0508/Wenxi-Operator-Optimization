#!/usr/bin/env python3
"""Measure the official Nano path and label its attention core on Ascend."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import statistics
import sys
import time
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import torch
import torch_npu
from tsasr_f210.device import accelerator
from tsasr_f210.model import F210TSASR, F210ModelPaths, _seed_model_construction
from tsasr_f210.nano_profile import NanoProfile
import tsasr_f210.nano_attention_variants as attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    lock = open("/tmp/f210_npu_benchmark.lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    report = dict(status="loading", cases=[])
    def save():
        temp = out / "results.tmp"
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temp.replace(out / "results.json")

    save()
    _seed_model_construction()
    torch.set_num_threads(2)
    model = F210TSASR.__new__(F210TSASR)
    model.device = torch.device("npu:0")
    model.accelerator = accelerator("npu:0")
    model.paths = F210ModelPaths.from_root(ROOT / "model")
    model.nano_wrapper = model._load_nano()
    suite = json.loads((ROOT / "benchmarks/component_baseline_v1/manifest.json").read_text())
    report.update(status="running", optimizations=model.nano_optimizations)
    save()
    original_attention = attention.grouped_attention_forward
    original_forward = model.nano_wrapper.model.llm.forward

    @contextmanager
    def labels(event_timings):
        def core(module, query, key, value, mask, **kwargs):
            phase = "prefill" if query.shape[-2] > 1 else "decode"
            tag = "nano_" + phase + "_attention_core"
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            with torch.profiler.record_function(tag):
                result = original_attention(module, query, key, value, mask, **kwargs)
            end.record()
            event_timings.append((phase, list(query.shape), list(key.shape), start, end))
            return result

        def forward(*args, **kwargs):
            value = kwargs.get("inputs_embeds")
            if value is None:
                value = kwargs.get("input_ids")
            phase = "prefill" if value is not None and value.shape[1] > 1 else "decode"
            with torch.profiler.record_function("nano_" + phase + "_forward"):
                return original_forward(*args, **kwargs)
        attention.grouped_attention_forward = core
        model.nano_wrapper.model.llm.forward = forward
        try:
            yield
        finally:
            attention.grouped_attention_forward = original_attention
            model.nano_wrapper.model.llm.forward = original_forward

    for fixture in suite["cases"]:
        if fixture["name"] not in ("short", "long"):
            continue
        path = ROOT / fixture["b"]
        row = dict(case=fixture["name"], target_seconds=fixture["source_target_seconds"])
        report["cases"].append(row)
        warm = model._transcribe(path, num_beams=4)
        times = []
        for _ in range(3):
            torch.npu.synchronize()
            started = time.perf_counter()
            text = model._transcribe(path, num_beams=4)
            torch.npu.synchronize()
            times.append(time.perf_counter() - started)
            assert text == warm
        row.update(text=text, baseline_seconds=times, baseline_median=statistics.median(times))
        print("BASELINE", row["case"], times, flush=True)
        save()

        samples = []
        profile = NanoProfile(label=fixture["name"], device_events=True)
        torch.npu.synchronize()
        start = time.perf_counter()
        with labels(samples):
            observed = model._transcribe(path, num_beams=4, profiler=profile)
        torch.npu.synchronize()
        row["observed_seconds"] = time.perf_counter() - start
        assert observed == text
        row["attention_stream_events"] = [
            dict(phase=phase, query=q, key=k, milliseconds=begin.elapsed_time(end))
            for phase, q, k, begin, end in samples]
        row["attention_stream_seconds"] = {
            phase: sum(e["milliseconds"] for e in row["attention_stream_events"] if e["phase"] == phase) / 1000
            for phase in ("prefill", "decode")}
        profile.write(out / ("host_" + fixture["name"]))
        print("ATTENTION EVENTS", row["case"], row["attention_stream_seconds"], flush=True)
        save()

        if fixture["name"] == "long":
            experimental = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
                aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
                data_simplification=True)
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                record_shapes=True, profile_memory=False, with_stack=False,
                experimental_config=experimental,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out / "device"))
            ):
                with labels([]):
                    captured = model._transcribe(path, num_beams=4)
                torch.npu.synchronize()
            assert captured == text
            row["device_capture_text_equal"] = True
            print("DEVICE CAPTURE FINISHED", flush=True)
            save()
    report["status"] = "complete"
    save()


if __name__ == "__main__":
    main()
