#!/usr/bin/env python3
"""Focused resident-model Nano ablation on the SAME saved pipeline B.

No new DAE output is substituted, no search/precision/threshold is changed.
All groups run sequentially in one process; only the selected within-case
competitor runs concurrently. Results checkpoint after every measurement.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, Future
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "output/performance_review/nano_profile")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--contention", action="store_true")
    ap.add_argument("--groups", default="standalone_normal,standalone_observed,presence_first,concurrent_default_stream,concurrent_separate_streams")
    ap.add_argument("--packing-ab", action="store_true", help="opt-in candidate; restore original modules afterwards")
    ap.add_argument("--operator-trace", action="store_true", help="one separate torch-npu diagnostic after normal measurements")
    args = ap.parse_args()
    if args.packing_ab and "standalone_normal" in args.groups.split(","):
        ap.error("packing A/B requires observed groups so raw token IDs can be compared")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = output / "fixture"
    b, a, raw = (fixture / n for n in ("command_B.wav", "enroll_A.wav", "target_raw.wav"))
    for path in (b, a, raw):
        if not path.is_file():
            raise FileNotFoundError(path)
    os.environ.update(TSASR_NANO_PREPACK="1", TSASR_NANO_BEAM_BACKEND="shared",
                      TSASR_NANO_NUM_BEAMS="4", TSASR_REUSE_DAE_CUE="1")
    import numpy as np
    import soundfile as sf
    import torch
    from pipeline import OnlineF210Pipeline
    from tsasr_f210.nano_profile import NanoProfile
    from tsasr_f210.presence_cache import PrefixSpeakerCache

    versions = {}
    for package in ("torch", "torch-npu", "transformers", "funasr", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    pipeline = OnlineF210Pipeline(
        model_root=WORK / "model", device="npu:0", mode="streaming", beams=4,
        scheduler_policy="eager_speculative", max_npu_concurrency=2,
        trace_enabled=True, stream_first_chunk_seconds=1.0,
        lstm_manifest=WORK / "output/f210/lstm_manifest_tensor.json",
        redim_manifest=WORK / "output/f210/redim/manifest.json",
    )
    start = time.perf_counter()
    print("Loading the actual F210 models", flush=True)
    model = pipeline.load_model()
    load_seconds = time.perf_counter() - start
    accelerator = torch.npu
    records = []
    profiles = []
    metadata = dict(versions=versions, model_load_seconds=load_seconds,
        fixture_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (a,b,raw)},
        quality=dict(beams=4, threshold=model.threshold, prepack=model.nano_optimizations,
                     beam_backend=model.nano_beam_backend, max_new_tokens=64),
        target_cache="controlled three CAM++ 1s windows, offsets 0/8000/16000, frozen before measurements",
        CPU_environment={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")})
    try:
        print("Preparing frozen enrollment references", flush=True)
        with model.runtime.device_context():
            refs = dict(path=a, campplus=model._campplus_reference(a),
                        redimnet=model._redimnet_reference(a),
                        persona=model._persona_enrollment_features(a))
            cache = PrefixSpeakerCache(model, "fixed_profile_fixture")
            pcm, rate = sf.read(b, dtype="int16")
            assert rate == 16000
            for offset in (0, 8000, 16000):
                chunk = pcm[offset:offset+16000]
                if len(chunk) != 16000:
                    continue
                waveform = torch.from_numpy(chunk.astype(np.float32) / 32768)[None].to(model.device)
                lengths = torch.tensor([16000], device=model.device)
                with torch.autocast(model.device.type, enabled=False):
                    embedding = model._camp_encode(waveform, lengths)[0]
                future = Future()
                future.set_result(embedding)
                cache.entries[("campplus",16000,offset)] = (chunk.astype("<i2").tobytes(),future)
            refs["target_cache"] = cache
            accelerator.synchronize()

        def checkpoint():
            data = dict(metadata=metadata, measurements=records, profiles=profiles)
            (output / "nano_profile_summary.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
            (output / "nano_stage_timings.json").write_text(json.dumps(
                [dict(profile_id=p["profile_id"],label=p["label"],stages=p["stages"],metadata=p["metadata"]) for p in profiles],ensure_ascii=False,indent=2)+"\n")
            (output / "nano_token_timings.json").write_text(json.dumps(
                [dict(profile_id=p["profile_id"],label=p["label"],metrics=p["token_metrics"],steps=p["token_steps"]) for p in profiles],ensure_ascii=False,indent=2)+"\n")
            (output / "nano_resource_usage.json").write_text(json.dumps(
                [dict(group=r["group"],repeat=r["repeat"],resources=r["resources"]) for r in records],ensure_ascii=False,indent=2)+"\n")
            trace=[]
            for p in profiles:
                for span in p["spans"]:
                    trace.append(dict(name=span["name"],ph="X",pid=p["profile_id"],tid=span["thread"],
                        ts=span["start_seconds"]*1e6,dur=span["wall_seconds"]*1e6,
                        args={k:v for k,v in span.items() if k not in ("name","thread","start_seconds","wall_seconds")}))
            (output / "nano_trace.json").write_text(json.dumps(dict(traceEvents=trace,displayTimeUnit="ms"),ensure_ascii=False)+"\n")

        def invoke_nano(profile, stream=None):
            with model.runtime.device_context():
                context = accelerator.stream(stream) if stream is not None else nullcontext()
                with context, model.runtime.nano_lock:
                    stream_id = str(accelerator.current_stream())
                    started=time.perf_counter()
                    text=model._transcribe(b,num_beams=4,profiler=profile)
                    elapsed=time.perf_counter()-started
                    if stream is not None:
                        stream.synchronize()
                    return dict(text=text,wall_seconds=elapsed,stream=stream_id)

        def invoke_presence(stream=None):
            with model.runtime.device_context():
                context = accelerator.stream(stream) if stream is not None else nullcontext()
                with context, model.runtime.presence_lock:
                    model._reference_local.references=refs
                    try:
                        started=time.perf_counter()
                        scores=model._presence_scores(a,raw,b)
                        probability,features=model._presence(*scores)
                        elapsed=time.perf_counter()-started
                        if stream is not None:
                            stream.synchronize()
                        return dict(wall_seconds=elapsed,probability=probability,features=features,
                                    stream=str(accelerator.current_stream()))
                    finally:
                        model._reference_local.references=None

        # Warm the SAME B and frozen Presence path before retaining hot runs.
        warm_start=time.perf_counter()
        warm_text=invoke_nano(None)["text"]
        warm_presence=invoke_presence()
        accelerator.synchronize()
        metadata.update(warmup_seconds=time.perf_counter()-warm_start,
                        warmup_text=warm_text,warmup_presence=warm_presence)
        expected="打开客厅的空调打开客厅的空调"
        if warm_text!=expected:
            raise RuntimeError(f"fixture output changed before measurements: {warm_text!r}")
        checkpoint()

        def measure(group,index):
            dispatch_group=group.removeprefix("packed__")
            observed=dispatch_group!="standalone_normal"
            profile=NanoProfile(f"{group}_{index}",device_events=dispatch_group=="standalone_device_events") if observed else None
            accelerator.synchronize()
            accelerator.reset_peak_memory_stats()
            cache.hits=cache.misses=0
            nano_stream=presence_stream=None
            if dispatch_group=="concurrent_separate_streams":
                nano_stream,presence_stream=accelerator.Stream(),accelerator.Stream()
                source=accelerator.current_stream()
                nano_stream.wait_stream(source)
                presence_stream.wait_stream(source)
            start=time.perf_counter()
            cpu=time.process_time()
            presence=None
            if dispatch_group=="presence_first":
                presence=invoke_presence()
                nano=invoke_nano(profile)
            elif dispatch_group in ("concurrent_default_stream","concurrent_separate_streams"):
                barrier=threading.Barrier(2)
                with ThreadPoolExecutor(max_workers=2,thread_name_prefix="profile_pair") as pool:
                    def n():
                        barrier.wait()
                        return invoke_nano(profile,nano_stream)
                    def p():
                        barrier.wait()
                        return invoke_presence(presence_stream)
                    nf,pf=pool.submit(n),pool.submit(p)
                    nano,presence=nf.result(),pf.result()
            elif dispatch_group.startswith("contention_"):
                stop=threading.Event()
                started=threading.Event()
                competitor_count=[0]
                def compete():
                    with model.runtime.device_context():
                        started.set()
                        while not stop.is_set():
                            if dispatch_group=="contention_cpu":
                                data=np.ones((256,512),dtype=np.float32)
                                np.fft.rfft(data,axis=1)
                            elif dispatch_group=="contention_redim":
                                model._redimnet_2s_score(a,b)
                            elif dispatch_group=="contention_dae":
                                model._separate_enrollment(fixture/"wake_mix.wav","你好科慕")
                            competitor_count[0]+=1
                with ThreadPoolExecutor(max_workers=1,thread_name_prefix="profile_competitor") as pool:
                    future=pool.submit(compete)
                    started.wait(10)
                    try:
                        nano=invoke_nano(profile)
                    finally:
                        stop.set()
                        future.result()
                metadata.setdefault("competitor_iterations",{})[group]=competitor_count[0]
            else:
                nano=invoke_nano(profile)
            accelerator.synchronize()
            row=dict(group=group,repeat=index,nano=nano,presence=presence,
                     group_wall_seconds=time.perf_counter()-start,
                     process_cpu_seconds=time.process_time()-cpu,
                     cache=dict(hits=cache.hits,misses=cache.misses),
                     resources=dict(allocated_mib=accelerator.memory_allocated()/2**20,
                                    reserved_mib=accelerator.memory_reserved()/2**20,
                                    peak_allocated_mib=accelerator.max_memory_allocated()/2**20,
                                    thread_count=len(os.listdir('/proc/self/task'))))
            if profile is not None:
                profiles.append(profile.export())
                row["profile_id"]=profile.profile_id
                row["token_ids"]=profile.metadata.get("raw_token_ids")
            records.append(row)
            checkpoint()
            print("MEASUREMENT",json.dumps(row,ensure_ascii=False),flush=True)
            if nano["text"]!=expected:
                raise RuntimeError("profile changed text; stop before additional measurements")

        groups=[group for group in args.groups.split(",") if group]
        for group in groups:
            for i in range(args.repeats):
                measure(group,i)
        if args.packing_ab:
            from tsasr_f210.npu_ops import fuse_qwen
            from tsasr_f210.nano_optim import prepack_qwen_weights
            nano=model.nano_wrapper.model
            originals=[(layer,layer.self_attn,layer.mlp) for layer in nano.llm.model.layers]
            original_ids=next(p["metadata"]["raw_token_ids"] for p in profiles)
            try:
                fuse_qwen(nano)
                newly_prepacked=prepack_qwen_weights(nano.llm)
                metadata["packing_candidate"]=dict(default_enabled=False,new_prepacked_weights=newly_prepacked)
                warm_candidate=invoke_nano(None)
                if warm_candidate["text"]!=expected:
                    raise RuntimeError("packing changed warmup output")
                for group in groups:
                    for i in range(args.repeats):
                        measure("packed__"+group,i)
                        if profiles[-1]["metadata"]["raw_token_ids"]!=original_ids:
                            raise RuntimeError("packing changed raw token IDs; keep default disabled")
            finally:
                accelerator.synchronize()
                for layer,attention,mlp in originals:
                    layer.self_attn,layer.mlp=attention,mlp
        if not args.packing_ab:
            measure("standalone_device_events",0)
        if args.contention:
            for group in ("contention_cpu","contention_redim","contention_dae"):
                measure(group,0)
        if args.operator_trace:
            try:
                import torch_npu
                from torch_npu.profiler import ProfilerActivity
                from torch_npu.profiler.experimental_config import _ExperimentalConfig, ProfilerLevel, AiCMetrics
                kwargs=dict(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU],record_shapes=False,
                            profile_memory=False,with_stack=False,
                            experimental_config=_ExperimentalConfig(profiler_level=ProfilerLevel.Level0,
                                                                     aic_metrics=AiCMetrics.AiCoreNone))
                with torch_npu.profiler.profile(**kwargs) as diagnostic:
                    measure("standalone_operator_trace",0)
                trace_path=output/"nano_operator_trace.json"
                diagnostic.export_chrome_trace(str(trace_path))
                metadata["operator_trace"]=dict(path=str(trace_path),exists=trace_path.exists(),
                    bytes=trace_path.stat().st_size if trace_path.exists() else 0)
            except Exception as error:
                metadata["operator_trace"]=dict(error=repr(error))
            checkpoint()
        print("DONE",str(output),flush=True)
    finally:
        pipeline.close()


if __name__=="__main__":
    main()
