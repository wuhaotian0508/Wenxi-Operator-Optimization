#!/usr/bin/env python3
"""Compare original Presence branches with explicit reference propagation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import statistics
from threading import RLock, local
from time import perf_counter
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import torch
import torch_npu
from tsasr_f210.model import F210ModelPaths, F210TSASR, _seed_model_construction
from tsasr_f210.device import accelerator
from persona.campplus import CampPlusEncoder
from persona.redimnet import ReDimNetEncoder
from tsasr_f210.npu_spectral import adapt_presence_models
from tsasr_f210.om_redim import OmRedimEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    report = dict(status="loading", measurements=[], warmups=[], summaries=[])
    def save():
        temp = out / "results.tmp"
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temp.replace(out / "results.json")
    save()
    with open("/tmp/f210_npu_benchmark.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _seed_model_construction()
        torch.set_num_threads(2)
        paths = F210ModelPaths.from_root(ROOT / "model")
        m = F210TSASR.__new__(F210TSASR)
        m.paths, m.device = paths, torch.device("npu:0")
        m.accelerator = accelerator("npu:0")
        m._reference_local = local()
        m.runtime = SimpleNamespace(camp_lock=RLock(), redim_lock=RLock())
        m.persona = m._load_persona()
        m.campplus = CampPlusEncoder(paths.campplus_checkpoint).to(m.device).eval()
        m.redimnet = ReDimNetEncoder(paths.redimnet_checkpoint).to(m.device).eval()
        adapt_presence_models(m.persona, m.campplus, m.redimnet)
        m.redimnet = OmRedimEncoder(m.redimnet, ROOT / "runtime_assets/redim/manifest.json", paths.redimnet_checkpoint)
        cal = json.loads(paths.calibrator.read_text())
        for name in ("mean", "std", "weight"):
            setattr(m, "cal_" + name, torch.tensor(cal[name], dtype=torch.float32))
        m.cal_bias = cal["bias"]
        suite = json.loads((ROOT / "benchmarks/component_baseline_v1/manifest.json").read_text())
        streams = {name: torch.npu.Stream() for name in ("persona", "campplus", "redimnet")}

        with ThreadPoolExecutor(max_workers=3) as executor:
            def run(fixture, refs, mode):
                a, raw, b = (ROOT / fixture[key] for key in ("a", "raw", "b"))
                tasks = {
                    "persona": lambda: m._persona_probability(raw, b, a),
                    "campplus": lambda: m._campplus_scores(a, b),
                    "redimnet": lambda: m._redimnet_2s_score(a, b),
                }
                branch_times = {}
                def invoke(name):
                    torch.npu.set_device(m.device)
                    m._reference_local.references = refs
                    start = perf_counter()
                    try:
                        with torch.inference_mode():
                            if mode == "npu_streams":
                                with torch.npu.stream(streams[name]):
                                    value = tasks[name]()
                                streams[name].synchronize()
                            else:
                                value = tasks[name]()
                        branch_times[name] = perf_counter() - start
                        return value
                    finally:
                        m._reference_local.references = None
                # All reference tensors are complete before any worker reads
                # them. Stream outputs live until the join and are synchronized.
                torch.npu.synchronize()
                start = perf_counter()
                if mode == "serial":
                    values = {name: invoke(name) for name in tasks}
                else:
                    futures = {name: executor.submit(invoke, name) for name in tasks}
                    values = {name: future.result() for name, future in futures.items()}
                torch.npu.synchronize()
                probability, features = m._presence(values["redimnet"], values["campplus"], values["persona"])
                return dict(case=fixture["name"], mode=mode, seconds=perf_counter() - start,
                            probability=probability, features=features, accepted=probability >= .59,
                            branch_seconds=branch_times)

            report["status"] = "running"
            save()
            for fixture in suite["cases"]:
                a = ROOT / fixture["a"]
                with torch.inference_mode():
                    refs = dict(path=a, persona=m._persona_enrollment_features(a),
                                campplus=m._campplus_reference(a), redimnet=m._redimnet_reference(a))
                torch.npu.synchronize()
                reference = None
                for mode in ("serial", "threads", "npu_streams"):
                    row = run(fixture, refs, mode)
                    report["warmups"].append(row)
                    if reference is None:
                        reference = row
                    assert row["accepted"] == fixture["expected_accept"]
                    row["max_feature_delta"] = max(abs(a-b) for a,b in zip(row["features"], reference["features"]))
                    save()
                for repeat, order in enumerate((
                    ("serial", "threads", "npu_streams"),
                    ("npu_streams", "threads", "serial")), 1):
                    for mode in order:
                        row = run(fixture, refs, mode)
                        row.update(repeat=repeat,
                                   max_feature_delta=max(abs(a-b) for a,b in zip(row["features"], reference["features"])))
                        row["same_decision"] = row["accepted"] == reference["accepted"]
                        report["measurements"].append(row)
                        save()
                        print(row["case"], mode, round(row["seconds"], 3), row["probability"],
                              "delta", row["max_feature_delta"], flush=True)
                for mode in ("serial", "threads", "npu_streams"):
                    trials = [r for r in report["measurements"] if r["case"] == fixture["name"] and r["mode"] == mode]
                    report["summaries"].append(dict(case=fixture["name"], mode=mode,
                        median_seconds=statistics.median(t["seconds"] for t in trials)))
                save()
        m.redimnet.close()
    report["status"] = "complete"
    save()


if __name__ == "__main__":
    main()
