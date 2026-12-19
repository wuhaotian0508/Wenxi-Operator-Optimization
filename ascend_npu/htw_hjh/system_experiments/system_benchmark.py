"""Root-only diagnostics on the resident model; never starts another NPU process."""
from __future__ import annotations
from concurrent.futures import Future
from pathlib import Path
from contextlib import nullcontext, contextmanager, ExitStack
import hashlib, json, time, uuid

ROOT = Path(__file__).resolve().parent

def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def run_diagnostic(pipeline, request):
    if request.get("kind") == "parallel_v2":
        import importlib
        import parallel_v2_benchmark
        return importlib.reload(parallel_v2_benchmark).run(pipeline,request)
    if request.get("reload_module"):
        import importlib, sys
        module = importlib.reload(sys.modules[__name__])
        return module.run_diagnostic(pipeline, dict(request, reload_module=False))
    if request.get("kind") == "settings":
        import os
        os.environ["TSASR_PRESENCE_FREEZE_AT_B_FINAL"] = "1" if request.get("freeze_prefix_at_b_final") else "0"
        return dict(freeze_prefix_at_b_final=os.environ["TSASR_PRESENCE_FREEZE_AT_B_FINAL"]=="1")
    if request.get("kind") == "short_buckets":
        from tsasr_f210.short_bucket_validation import validate_short_buckets
        from benchmark_caibinghao_nano import exclusive_npu_lock
        with exclusive_npu_lock(Path("/tmp/f210_npu_benchmark.lock")), pipeline.model.runtime.device_context():
            return validate_short_buckets(pipeline.model, request["output_directory"])
    import numpy as np
    import soundfile as sf
    import torch
    from benchmark_caibinghao_nano import fixture_cases, exclusive_npu_lock
    from runtime_study.benchmark.cpu_rng import fixed_cpu_rng, fixture_seed
    from tsasr_f210.presence_cache import PrefixSpeakerCache
    from tsasr_f210.nano_profile import NanoProfile
    from tsasr_f210.stage_aware import prepare_nano_cpu
    import importlib
    from tsasr_f210 import device_profile
    DeviceProfile = importlib.reload(device_profile).DeviceProfile

    out = Path(request.get('output_directory', ROOT / 'output/system_upgrade_20261117/strategies')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = pipeline.model
    model.runtime.drain()
    case = next(c for c in fixture_cases(ROOT/'output/performance_review/nano_profile') if c['name']=='middle')
    a, raw, b = (Path(case[k]) for k in ('a','raw','b'))
    if request.get('fixture'):
        fixture = request['fixture']
        a, raw, b = (Path(fixture[k]).resolve() for k in ('a','raw','b'))
        case = dict(case, **fixture, b_sha256=hashlib.sha256(b.read_bytes()).hexdigest())
    seed = fixture_seed(case['b_sha256'])
    results = dict(case=case, model_optimizations=model.nano_optimizations,
                   beams=model.nano_num_beams, threshold=model.threshold,
                   methodology='same B, same references and 3 completed CAM 1s windows; CPU RNG fixed around whole pair only; rotated conditions',
                   warmup=[], rows=[], quality={}, errors=[])
    def checkpoint(): save(out/'results.json', results)
    with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')):
        with model.runtime.device_context():
            refs = dict(path=a, campplus=model._campplus_reference(a),
                        redimnet=model._redimnet_reference(a), persona=model._persona_enrollment_features(a))
            pcm, _ = sf.read(b, dtype='int16')
            frozen = {}
            for offset in (0,8000,16000):
                chunk=pcm[offset:offset+16000]
                if len(chunk)!=16000: continue
                value=torch.from_numpy(chunk.astype(np.float32)/32768)[None].to(model.device)
                with torch.autocast(model.device.type,enabled=False):
                    emb=model._camp_encode(value,torch.tensor([16000],device=model.device))[0]
                future=Future(); future.set_result(emb)
                frozen[('campplus',16000,offset)]=(chunk.astype('<i2').tobytes(),future)
            torch.npu.synchronize()
        def cache(sid):
            c=PrefixSpeakerCache(model,sid,observe=True,freeze_on_final=False)
            c.entries.update(frozen);c.covered=len(pcm)
            return c
        # Compare the actual prepared input, logits and raw beam IDs once, off the timing path.
        if request.get('quality',True):
            packets=[]
            for prepared_mode in (False,True):
                sid=uuid.uuid4().hex
                with fixed_cpu_rng(torch,seed,purpose='stage_adapter_quality'):
                    profile=NanoProfile(label='prepared' if prepared_mode else 'original',capture_tensors=True)
                    with model.runtime.device_context(),model.runtime.nano_lock:
                        packet=prepare_nano_cpu(model,b,sid) if prepared_mode else None
                        text=model._transcribe(b,num_beams=4,profiler=profile,
                                              **(dict(prepared_cpu=packet,session_id=sid) if packet else {}))
                    profile.export_fixture(out/('prepared.pt' if prepared_mode else 'original.pt'))
                    fixture=torch.load(out/('prepared.pt' if prepared_mode else 'original.pt'),map_location='cpu',weights_only=False)
                    packets.append(fixture)
                    results['quality']['prepared_text' if prepared_mode else 'original_text']=text
            checks={}
            for key in ('prompt_embeds','attention_mask','source_ids','prefill_last_logits'):
                left,right=(p.get(key) for p in packets)
                checks[key]=bool(torch.equal(left,right)) if isinstance(left,torch.Tensor) and isinstance(right,torch.Tensor) else left==right
            checks['raw_token_ids']=packets[0]['raw_token_ids']==packets[1]['raw_token_ids']
            checks['text']=results['quality']['original_text']==results['quality']['prepared_text']
            results['quality'].update(checks=checks,passed=all(checks.values()))
            checkpoint()
            if not results['quality']['passed']: raise RuntimeError('prepared CPU input quality mismatch')
        policies=request.get('policies',['nano_solo','presence_solo','presence_first','nano_first','eager_speculative','stage_aware'])
        repeats=int(request.get('repeats',3))
        def invoke(policy,repeat,warm=False,profile_device=False):
            model.configure_runtime(policy=policy if policy not in {'nano_solo','presence_solo'} else 'presence_first',
                                    max_npu_concurrency=2,trace_enabled=True)
            sid=uuid.uuid4().hex
            c=cache(sid)
            torch.npu.synchronize();torch.npu.reset_peak_memory_stats()
            with fixed_cpu_rng(torch,seed,purpose='whole_pair_main_thread') as rng:
                profiler=DeviceProfile(out/'device',enabled=profile_device,label=policy)
                with profiler, ExitStack() as observations:
                    if profile_device:
                        import acl
                        observations.enter_context(profiler.observe_call(torch.npu, 'synchronize', label='torch_device_sync'))
                        observations.enter_context(profiler.observe_call(acl.rt, 'synchronize_stream', label='raw_acl_stream_sync'))
                        @contextmanager
                        def marked_method(name,label):
                            existed=name in model.__dict__
                            old_instance=model.__dict__.get(name)
                            original=getattr(model,name)
                            def marked(*args,**kwargs):
                                with profiler.mark(label,session_id=sid):
                                    return original(*args,**kwargs)
                            setattr(model,name,marked)
                            try: yield
                            finally:
                                if existed: setattr(model,name,old_instance)
                                else: delattr(model,name)
                        observations.enter_context(marked_method('_presence_scores','presence'))
                        observations.enter_context(marked_method('_transcribe','nano'))
                    cpu=time.process_time();start=time.perf_counter()
                    if policy=='nano_solo':
                        with model.runtime.device_context(),model.runtime.nano_lock,profiler.mark('nano',session_id=sid):
                            text=model._transcribe(b,num_beams=4)
                        result=dict(output=text,accepted=None,stage_timings={})
                    elif policy=='presence_solo':
                        with model.runtime.device_context(),model.runtime.presence_lock,profiler.mark('presence',session_id=sid):
                            model._reference_local.references=dict(refs,target_cache=c)
                            try:
                                scores=model._presence_scores(a,raw,b);p,features=model._presence(*scores)
                            finally: model._reference_local.references=None
                        result=dict(presence_probability=p,presence_features=features,accepted=p>=model.threshold,stage_timings={})
                    else:
                        with profiler.mark('pair',session_id=sid):
                            result=model.runtime.finish(a,raw,b,[],[],refs,4,{},start,sid,target_cache=c)
                    # Materialize all device work once at the pair boundary; no per-token profiling sync.
                    gate_wall=time.perf_counter()-start
                    gate_cpu=time.process_time()-cpu
                    torch.npu.synchronize()
                    model.runtime.drain()
                    drained_wall=time.perf_counter()-start
                    wall=gate_wall;process_cpu=gate_cpu
            row=dict(policy=policy,repeat=repeat,wall_seconds=wall,process_cpu_seconds=process_cpu,
                     result=result,cache=c.snapshot(),rng=rng,
                     drained_wall_seconds=drained_wall,drain_after_result_seconds=drained_wall-gate_wall,
                     peak_allocated_mib=torch.npu.max_memory_allocated()/2**20,
                     effective_npu_workers=model.runtime.max_npu_concurrency)
            if profile_device:
                row['device_profile']=profiler.summary
                from tsasr_f210.device_profile import analyze_device_trace
                row['device_analysis']=analyze_device_trace(profiler.session_dir) if profiler.session_dir else {}
                save(out/'device_profile_result.json',row)
            else:
                results['warmup' if warm else 'rows'].append(row);checkpoint()
            model.runtime.trace.write(out/f'{policy}_{"warm" if warm else repeat}.trace.json')
            model.runtime.drain()
            expected=results['quality'].get('original_text',case.get('reference'))
            if result.get('accepted') and "output" in result and expected and result.get('output')!=expected:
                raise RuntimeError('accepted transcript differs from quality baseline')
            return row
        try:
            if request.get("warmup",True):
                for policy in policies: invoke(policy,-1,warm=True)
            for repeat in range(repeats):
                ordered=policies[repeat%len(policies):]+policies[:repeat%len(policies)]
                for policy in ordered: invoke(policy,repeat)
            if request.get('device_profile'):
                invoke('eager_speculative',-2,profile_device=True)
        except Exception as error:
            results['errors'].append(repr(error));checkpoint();raise
        summary={}
        for policy in policies:
            rows=[r for r in results['rows'] if r['policy']==policy]
            values=[r['wall_seconds'] for r in rows]
            summary[policy]=dict(n=len(rows),mean=float(np.mean(values)),p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95))) if values else dict(n=0)
        results['summary']=summary;checkpoint();save(out/'summary.json',summary)
    return dict(output_directory=str(out),summary=summary,quality=results['quality'])
