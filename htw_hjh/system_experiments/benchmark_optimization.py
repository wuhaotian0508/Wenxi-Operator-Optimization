#!/usr/bin/env python3
"""Resident annotated quality/latency A/B; source snapshot supported."""

from __future__ import annotations
import argparse, io, json, math, os, sys, time, zipfile
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=ROOT)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--ids", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--negative-count", type=int, default=3)
    ap.add_argument("--compare-policies", default="")
    ap.add_argument("--comparison-ids", default="0,2,8")
    ap.add_argument("--policy", default="presence_first")
    ap.add_argument("--npu-concurrency", type=int, default=1)
    ap.add_argument("--reuse-cue", action="store_true")
    ap.add_argument("--fp16", type=Path)
    ap.add_argument("--no-realtime", action="store_true")
    args = ap.parse_args()
    sys.path[:0] = [str(args.source), str(args.source / "src")]
    from pipeline import OnlineF210Pipeline, AudioAnnotation

    os.environ["TSASR_NANO_PREPACK"] = "1"
    os.environ["TSASR_NANO_BEAM_BACKEND"] = "shared"
    os.environ["TSASR_REUSE_DAE_CUE"] = "1" if args.reuse_cue else "0"
    kwargs = dict(
        model_root=WORK / "model",
        device="npu:0",
        mode="full",
        beams=4,
        lstm_manifest=args.fp16 or WORK / "output/f210/lstm_manifest_tensor.json",
        redim_manifest=WORK / "output/f210/redim/manifest.json",
    )
    import inspect

    if "scheduler_policy" in inspect.signature(OnlineF210Pipeline).parameters:
        kwargs.update(
            scheduler_policy=args.policy, max_npu_concurrency=args.npu_concurrency
        )
    p = OnlineF210Pipeline(**kwargs)
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save(**extra):
        data = dict(
            profile=vars(args)
            | {
                "source": str(args.source),
                "output": str(args.output),
                "fp16": str(args.fp16),
            },
            results=rows,
            **extra,
        )
        args.output.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n"
        )

    try:
        start = time.perf_counter()
        p.load_model()
        load = time.perf_counter() - start
        print("LOADED", load, flush=True)
        warm = p.warmup(WORK / "examples/wake.wav", WORK / "examples/command.wav")
        print("WARMED", json.dumps(warm, ensure_ascii=False), flush=True)
        save(load_seconds=load, warmup=warm, status="running")
        with zipfile.ZipFile(ROOT / "datasetA.zip") as z:
            selected = set(map(int, args.ids.split(",")))
            cases = [
                ("pos", r)
                for r in map(
                    json.loads, z.read("datasetA/pos.jsonl").decode().splitlines()
                )
                if int(r["id"]) in selected
            ]
            cases += [
                ("neg", r)
                for r in list(
                    map(json.loads, z.read("datasetA/neg.jsonl").decode().splitlines())
                )[: args.negative_count]
            ]
            for split, row in cases:

                def audio(key):
                    a, sr = sf.read(
                        io.BytesIO(z.read("datasetA/" + row[key])),
                        dtype="float32",
                        always_2d=True,
                    )
                    a = a.mean(axis=1)
                    if sr != 16000:
                        from scipy.signal import resample_poly

                        g = math.gcd(sr, 16000)
                        a = resample_poly(a, 16000 // g, sr // g)
                    return a

                a = audio("唤醒音频")
                b = audio("识别音频")
                pcm = np.concatenate([np.zeros(4000), a, np.zeros(16000), b])
                path = args.output.parent / f'input_{split}_{row["id"]}.wav'
                sf.write(path, pcm, 16000, subtype="PCM_16")
                ws = 0.25
                we = ws + len(a) / 16000
                cs = we + 1
                ce = len(pcm) / 16000
                annotation = AudioAnnotation(
                    path, row["唤醒文本"], ws, we, cs, ce, row.get("识别文本")
                )
                t = time.perf_counter()
                result = p.run(annotation, realtime=not args.no_realtime)
                item = dict(
                    id=row["id"],
                    split=split,
                    reference=row.get("识别文本"),
                    command_seconds=len(b) / 16000,
                    external_wall_seconds=time.perf_counter() - t,
                    result=result,
                )
                rows.append(item)
                save(load_seconds=load, warmup=warm, status="running")
                print("ROW", json.dumps(item, ensure_ascii=False), flush=True)
        save(load_seconds=load, warmup=warm, status="complete")
        if args.compare_policies:
            import importlib.util
            import tsasr_f210

            tsasr_f210.__path__ = [str(ROOT / "src/tsasr_f210")]
            sys.path[:0] = [str(ROOT), str(ROOT / "src")]

            def load_current(name, path):
                spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                return module

            current_model = load_current(
                "tsasr_f210.model", ROOT / "src/tsasr_f210/model.py"
            )
            current_pipeline = load_current("pipeline", ROOT / "pipeline.py")
            model = p.model
            model.__class__ = current_model.F210TSASR
            import threading

            model._reference_local = threading.local()
            from tsasr_f210.runtime import InferenceRuntime

            current_om = load_current(
                "tsasr_f210.om_lstm", ROOT / "src/tsasr_f210/om_lstm.py"
            )
            base_pool = model._om_lstm_pool
            base_pool.__class__ = current_om.LstmKernelPool
            base_pool.buckets = {
                role: [(base_pool.spec[role], base_pool.kernels[role])]
                for role in ["temporal", "band"]
            }
            base_pool.calls = {}
            for module in model.dae.modules():
                if module.__class__.__name__ == "OmLSTM":
                    module.__class__ = current_om.OmLSTM
            selected_compare = set(map(int, args.comparison_ids.split(",")))
            comparison_cases = [
                (split, row)
                for split, row in cases
                if split == "neg" or int(row["id"]) in selected_compare
            ]
            for profile in args.compare_policies.split(","):
                parts = profile.split("+")
                policy = parts[0]
                flags = set(parts[1:])
                model.reuse_dae_cue = "cue" in flags
                selected_pool = (
                    current_om.LstmKernelPool(
                        ROOT / "output/optimization_20261117/buckets/manifest.json"
                    )
                    if "bucket640" in flags
                    else base_pool
                )
                for module in model.dae.modules():
                    if module.__class__.__name__ == "OmLSTM":
                        module.pool = selected_pool
                model.runtime = InferenceRuntime(
                    model, policy, args.npu_concurrency, True
                )
                optimized = current_pipeline.OnlineF210Pipeline(
                    model_root=WORK / "model",
                    device="npu:0",
                    mode="full",
                    model=model,
                    beams=4,
                    scheduler_policy=policy,
                    max_npu_concurrency=args.npu_concurrency,
                    trace_enabled=True,
                )
                profile_rows = []
                profile_path = args.output.with_name(profile + ".json")
                try:
                    with zipfile.ZipFile(ROOT / "datasetA.zip") as z:
                        for split, row in comparison_cases:
                            a = audio("唤醒音频")
                            b = audio("识别音频")
                            pcm = np.concatenate(
                                [np.zeros(4000), a, np.zeros(16000), b]
                            )
                            path = (
                                args.output.parent / f'compare_{split}_{row["id"]}.wav'
                            )
                            sf.write(path, pcm, 16000, subtype="PCM_16")
                            annotation = current_pipeline.AudioAnnotation(
                                path,
                                row["唤醒文本"],
                                0.25,
                                0.25 + len(a) / 16000,
                                2.75,
                                len(pcm) / 16000,
                                row.get("识别文本"),
                            )
                            t = time.perf_counter()
                            result = optimized.run(
                                annotation, realtime=not args.no_realtime
                            )
                            item = dict(
                                id=row["id"],
                                split=split,
                                reference=row.get("识别文本"),
                                command_seconds=len(b) / 16000,
                                external_wall_seconds=time.perf_counter() - t,
                                result=result,
                            )
                            profile_rows.append(item)
                            profile_path.write_text(
                                json.dumps(
                                    dict(
                                        profile=profile,
                                        results=profile_rows,
                                        status="running",
                                    ),
                                    ensure_ascii=False,
                                    indent=2,
                                )
                                + "\n"
                            )
                            model.runtime.trace.write(
                                args.output.with_name(profile + ".trace.json")
                            )
                            print(
                                "COMPARE",
                                profile,
                                json.dumps(item, ensure_ascii=False),
                                flush=True,
                            )
                    profile_path.write_text(
                        json.dumps(
                            dict(
                                profile=profile, results=profile_rows, status="complete"
                            ),
                            ensure_ascii=False,
                            indent=2,
                        )
                        + "\n"
                    )
                finally:
                    model.runtime.close()
                    optimized.model = None
                    optimized.close()
                    if selected_pool is not base_pool:
                        selected_pool.close()
    finally:
        p.close()


if __name__ == "__main__":
    main()
