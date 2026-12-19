#!/usr/bin/env python3
"""Paired Beam=1/4 timing on identical fixed B waveforms."""
import argparse
import fcntl
import json
from pathlib import Path
import statistics
import time

from probe_nano_attention import (
    ROOT, torch, accelerator, F210TSASR, F210ModelPaths, _seed_model_construction,
)


def edits(reference, actual):
    previous = list(range(len(actual) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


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
    report["optimizations"] = model.nano_optimizations
    report["status"] = "running"
    save()
    suite = json.loads((ROOT / "benchmarks/component_baseline_v1/manifest.json").read_text())

    def run(path, beams):
        torch.npu.synchronize()
        start = time.perf_counter()
        text = model._transcribe(path, num_beams=beams)
        torch.npu.synchronize()
        return dict(beams=beams, seconds=time.perf_counter() - start, text=text)

    try:
        for fixture in suite["cases"]:
            if fixture["name"] == "negative":
                continue
            path = ROOT / fixture["b"]
            row = dict(case=fixture["name"], target_seconds=fixture["source_target_seconds"],
                       reference=fixture["reference"], warmups=[], measurements=[])
            report["cases"].append(row)
            for beams in (4, 1):
                row["warmups"].append(run(path, beams))
                save()
            for pair, order in enumerate(((4, 1), (1, 4), (4, 1)), 1):
                for beams in order:
                    trial = run(path, beams)
                    trial.update(pair=pair, char_errors=edits(fixture["reference"], trial["text"]))
                    trial["cer"] = trial["char_errors"] / max(1, len(fixture["reference"]))
                    row["measurements"].append(trial)
                    save()
                    print(row["case"], pair, beams, round(trial["seconds"], 3),
                          trial["text"], "CER", trial["cer"], flush=True)
            row["summary"] = {}
            for beams in (4, 1):
                trials = [r for r in row["measurements"] if r["beams"] == beams]
                row["summary"][str(beams)] = dict(
                    median_seconds=statistics.median(r["seconds"] for r in trials),
                    min_seconds=min(r["seconds"] for r in trials),
                    max_seconds=max(r["seconds"] for r in trials),
                    texts=sorted({r["text"] for r in trials}),
                    cer_values=[r["cer"] for r in trials],
                )
            row["saved_seconds"] = row["summary"]["4"]["median_seconds"] - row["summary"]["1"]["median_seconds"]
            row["speedup"] = row["summary"]["4"]["median_seconds"] / row["summary"]["1"]["median_seconds"]
            save()
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=repr(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
