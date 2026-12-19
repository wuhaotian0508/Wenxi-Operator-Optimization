"""Small resident-only v2 experiments; the root owns the NPU queue."""
from pathlib import Path
from concurrent.futures import Future
from contextlib import contextmanager
import importlib,json,os,time,uuid
ROOT=Path(__file__).resolve().parent

def write(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def run(pipeline,request):
    from benchmark_caibinghao_nano import exclusive_npu_lock
    model=pipeline.model
    model.runtime.drain()
    if request.get('experiment') == 'controls':
        import torch
        fused_rms_count = None
        if 'fused_rms_enabled' in request:
            from tsasr_f210.nano_optim import set_fused_rms_enabled
            enabled=bool(request['fused_rms_enabled'])
            fused_rms_count=set_fused_rms_enabled(model.nano_wrapper.model.llm,enabled)
            if not fused_rms_count:raise ValueError('no installed fused RMS modules')
            model.nano_optimizations['fused_rms_count']=fused_rms_count if enabled else 0
        if request.get('reload_presence_candidates'):
            from tsasr_f210 import presence_prepare, presence_cache
            importlib.reload(presence_prepare)
            importlib.reload(presence_cache)
        band_policy = None
        if request.get('band_policy'):
            from benchmark_band_policy import select_band_policy
            band_policy = select_band_policy(model._om_lstm_pool, request['band_policy'])
        fast_pipeline = None
        if 'fast_pipeline_arm' in request:
            arm = request['fast_pipeline_arm']
            if arm not in ('baseline', 'fine'):
                raise ValueError('Unknown fast Pipeline benchmark arm')
            pool = model._om_lstm_pool
            if not hasattr(model, '_benchmark_fast_pipeline'):
                model._benchmark_fast_pipeline = (
                    model._nano_fsmn_c0, tuple(pool.buckets['band'])
                )
            encoder, bands = model._benchmark_fast_pipeline
            if arm == 'baseline':
                pool.buckets['band'] = [entry for entry in bands if int(entry[0]['batch']) in (256, 384)]
                if {int(item['batch']) for item, _ in pool.buckets['band']} != {256, 384}:
                    raise ValueError('Validated 256/384 Band pair is required')
                if hasattr(model, '_nano_fsmn_c0'):
                    del model._nano_fsmn_c0
            else:
                pool.buckets['band'] = list(bands)
                model._nano_fsmn_c0 = encoder
            fast_pipeline = dict(arm=arm, band_batches=[int(item['batch']) for item, _ in pool.buckets['band']],
                                 calls_total=encoder.statistics['calls_total'],
                                 fallback_calls_total=encoder.statistics['fallback_calls_total'])
        if request.get('capture_raw_tokens'):
            from tsasr_f210.benchmark_capture import install
            install(model)
        if request.get('begin_cpu_rng') and not hasattr(model, '_benchmark_saved_cpu_rng'):
            model._benchmark_saved_cpu_rng = torch.random.default_generator.get_state().clone()
        if request.get('restore_cpu_rng') and hasattr(model, '_benchmark_saved_cpu_rng'):
            torch.random.default_generator.set_state(model._benchmark_saved_cpu_rng)
            del model._benchmark_saved_cpu_rng
        for key,value in request.get('environment',{}).items():
            if not key.startswith('TSASR_'):raise ValueError('only task environment keys')
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=str(value)
        if request.get('cpu_rng_seed') is not None:
            torch.random.default_generator.manual_seed(int(request['cpu_rng_seed']))
        if request.get('reset_peak_memory'):torch.npu.reset_peak_memory_stats()
        if request.get('export_trace'):model.runtime.trace.write(request['export_trace'])
        return dict(controlled=True, fused_rms_count=fused_rms_count, band_policy=band_policy, fast_pipeline=fast_pipeline, phase_resources=model.runtime.phase_budget.snapshot() if model.runtime.phase_budget else None)
    with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')),model.runtime.device_context():
        kind=request.get('experiment')
        if kind=='reload':
            from tsasr_f210 import runtime
            importlib.reload(runtime)
            from tsasr_f210 import presence_cache
            importlib.reload(presence_cache)
            for key,value in request.get('environment',{}).items():
                if not key.startswith('TSASR_'):raise ValueError('only task environment keys')
                os.environ[key]=str(value)
            model.configure_runtime(policy=request.get('policy','eager_speculative'),max_npu_concurrency=2,trace_enabled=True, lstm_manifest=request.get("lstm_manifest"))
            if request.get("lstm_manifest"):
                parent=Path(request["lstm_manifest"]).resolve().parent
                for entries in model._om_lstm_pool.buckets.values():
                    for item,kernel in entries:
                        path=Path(item["path"])
                        item["path"]=str((parent/path).resolve()) if not path.is_absolute() else str(path)
            return dict(reloaded=True,policy=model.runtime.policy,npu_workers=model.runtime.max_npu_concurrency)
        if kind=='band256':
            from tsasr_f210.band_bucket_validation import validate_band_bucket
            return validate_band_bucket(model,request['output_directory'])
        if kind=='dae_ab':
            from parallel_v2_dae import run_dae_ab
            return run_dae_ab(model,request)
        if kind=='cam_ab':return cam_ab(model,request)
        if kind=='pair_ab':return pair_ab(model,request)
        if kind=='redim_batch':
            from tsasr_f210.redim_batch_candidate import validate_redim_batch
            return validate_redim_batch(model,request['output_directory'],request.get('manifest'))
        if kind=='fused_rms':
            import fused_rms_benchmark
            return importlib.reload(fused_rms_benchmark).run_fused_rms(model, request)
        if kind=='critical_path':
            import critical_path_benchmark
            return importlib.reload(critical_path_benchmark).run_screen(model,request)
        raise ValueError('unknown v2 experiment '+str(kind))

def fixtures(model,request):
    import numpy as np,soundfile as sf,torch
    from benchmark_caibinghao_nano import fixture_cases
    case=next(x for x in fixture_cases(ROOT/'output/performance_review/nano_profile') if x['name']=='middle')
    if request.get('fixture'):case.update(request['fixture'])
    a,raw,b=(Path(case[k]) for k in ('a','raw','b'))
    refs=dict(path=a,campplus=model._campplus_reference(a),redimnet=model._redimnet_reference(a),persona=model._persona_enrollment_features(a))
    pcm,_=sf.read(b,dtype='int16');frozen={}
    for start in (0,8000,16000):
        chunk=pcm[start:start+16000]
        if len(chunk)!=16000:continue
        embedding=model._camp_encode(torch.from_numpy(chunk.astype(np.float32)/32768)[None].to(model.device),torch.tensor([16000],device=model.device))[0]
        f=Future();f.set_result(embedding);frozen[('campplus',16000,start)]=(chunk.astype('<i2').tobytes(),f)
    torch.npu.synchronize()
    return case,a,raw,b,refs,pcm,frozen

def fresh_cache(model,pcm,frozen,sid):
    from tsasr_f210.presence_cache import PrefixSpeakerCache
    c=PrefixSpeakerCache(model,sid,observe=True,freeze_on_final=False);c.entries.update(frozen);c.covered=len(pcm)
    return c

@contextmanager
def references(model,refs,cache):
    old=getattr(model._reference_local,'references',None)
    model._reference_local.references=dict(refs,target_cache=cache)
    try:yield
    finally:model._reference_local.references=old

def cam_ab(model,request):
    import numpy as np,torch
    out=Path(request['output_directory']);out.mkdir(parents=True,exist_ok=True)
    case,a,raw,b,refs,pcm,frozen=fixtures(model,request)
    results=dict(case=case,quality=[],warmup=[],rows=[],old_switch='TSASR_CAM_CACHE_PREP_LEGACY',methodology='same B/reference and same 3 completed CAM cache windows; normal wall, no profiler')
    original=os.environ.get('TSASR_CAM_CACHE_PREP_LEGACY')
    from runtime_study.benchmark.cpu_rng import fixed_cpu_rng
    try:
        def invoke(legacy,repeat,warm=False,quality=False):
            os.environ['TSASR_CAM_CACHE_PREP_LEGACY']='1' if legacy else '0'
            cache=fresh_cache(model,pcm,frozen,uuid.uuid4().hex)
            torch.npu.synchronize();start=time.perf_counter()
            with fixed_cpu_rng(torch,20261117,purpose="cam_ab_quality_control"), references(model,refs,cache):
                if quality:
                    scores=model._presence_scores(a,raw,b);p,features=model._presence(*scores);value=dict(probability=p,features=features)
                else:value=model._campplus_scores(a,b)
            torch.npu.synchronize();row=dict(legacy=legacy,repeat=repeat,wall_seconds=time.perf_counter()-start,value=value,cache=dict(hits=cache.hits,misses=cache.misses))
            results['quality' if quality else 'warmup' if warm else 'rows'].append(row);write(out/'results.json',results)
        for legacy in (True,False):invoke(legacy,-1,warm=True);invoke(legacy,-1,quality=True)
        left,right=(x['value'] for x in results['quality'])
        results['quality_comparison']=dict(cam_exact=left['features'][1:4]==right['features'][1:4],
            max_feature_abs_error=max(abs(x-y) for x,y in zip(left['features'],right['features'])),
            accepted_equal=(left['probability']>=model.threshold)==(right['probability']>=model.threshold))
        if not results['quality_comparison']['cam_exact'] or results['quality_comparison']['max_feature_abs_error']>.003 or not results['quality_comparison']['accepted_equal']:
            raise RuntimeError('CAM optimization changed scores beyond original OM tolerance')
        for repeat in range(int(request.get('repeats',3))):
            for legacy in ((True,False) if repeat%2==0 else (False,True)):invoke(legacy,repeat)
        results['quality_passed']=True
        results['summary']={str(legacy):dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v))) for legacy in (True,False) for v in [[x['wall_seconds'] for x in results['rows'] if x['legacy']==legacy]]}
        write(out/'results.json',results)
        return dict(output_directory=str(out),summary=results['summary'],quality_passed=True)
    finally:
        if original is None:os.environ.pop('TSASR_CAM_CACHE_PREP_LEGACY',None)
        else:os.environ['TSASR_CAM_CACHE_PREP_LEGACY']=original

def pair_ab(model,request):
    # This implementation is intentionally imported at request time, after all agents' CPU gates.
    from parallel_v2_pairs import run_pairs
    return run_pairs(model,request)
