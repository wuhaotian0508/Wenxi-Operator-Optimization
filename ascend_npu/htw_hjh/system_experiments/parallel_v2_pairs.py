"""Paired same-B resource-policy screen, normal clocks separated from quality capture."""
from pathlib import Path
import hashlib,json,os,time,uuid
from contextlib import contextmanager

@contextmanager
def nano_capture(model,profile):
    existed='_transcribe' in model.__dict__;old=model.__dict__.get('_transcribe');original=model._transcribe
    def call(*a,**kw):return original(*a,**dict(kw,profiler=profile))
    model._transcribe=call
    try:yield
    finally:
        if existed:model._transcribe=old
        else:del model.__dict__['_transcribe']

def run_pairs(model,request):
    import numpy as np,torch
    from parallel_v2_benchmark import fixtures,fresh_cache,write
    from runtime_study.benchmark.cpu_rng import fixed_cpu_rng,fixture_seed
    from tsasr_f210.nano_profile import NanoProfile
    out=Path(request['output_directory']);out.mkdir(parents=True,exist_ok=True)
    case,a,raw,b,refs,pcm,frozen=fixtures(model,request);seed=fixture_seed(hashlib.sha256(b.read_bytes()).hexdigest())
    conditions=request.get('conditions',[dict(name='eager',policy='eager_speculative',compute=2),dict(name='serial',policy='stage_aware',compute=1),dict(name='v2_c1',policy='stage_v2',compute=1),dict(name='v2_c2',policy='stage_v2',compute=2)])
    data=dict(case=case,conditions=conditions,quality=[],warmup=[],rows=[],errors=[],methodology='same B, refs and frozen 3 CAM windows; rotated normal hot runs; gate and drain separate; no device profiler')
    def checkpoint():write(out/'results.json',data)
    baseline=None
    def configure(condition):
        os.environ['TSASR_PHASE_COMPUTE_BUDGET']=str(condition['compute'])
        model.configure_runtime(policy=condition['policy'],max_npu_concurrency=2,trace_enabled=True)
    def invoke(condition,repeat,quality=False,warm=False):
        nonlocal baseline
        configure(condition);sid=uuid.uuid4().hex;cache=fresh_cache(model,pcm,frozen,sid)
        torch.npu.synchronize();torch.npu.reset_peak_memory_stats()
        profile=NanoProfile(label=condition['name'],capture_tensors=True) if quality else None
        with fixed_cpu_rng(torch,seed,purpose='paired_whole_request_before_timing') as rng:
            with nano_capture(model,profile) if quality else __import__('contextlib').nullcontext():
                start=time.perf_counter();cpu=time.process_time()
                result=model.runtime.finish(a,raw,b,[],[],refs,4,{},start,sid,target_cache=cache)
                gate=time.perf_counter()-start;cpu_gate=time.process_time()-cpu
                model.runtime.drain();torch.npu.synchronize();drained=time.perf_counter()-start
        row=dict(condition=condition['name'],repeat=repeat,gate_seconds=gate,drained_seconds=drained,
                 process_cpu_seconds=cpu_gate,result=result,cache=cache.snapshot(),rng=rng,
                 peak_allocated_mib=torch.npu.max_memory_allocated()/2**20)
        if quality:
            packet=profile.export_fixture(out/(condition['name']+'.pt'))
            if baseline is None:baseline=(packet,result)
            reference,reference_result=baseline
            checks={}
            for key in ('prompt_embeds','attention_mask','source_ids','prefill_last_logits'):
                left,right=packet.get(key),reference.get(key)
                checks[key]=torch.equal(left,right) if isinstance(left,torch.Tensor) and isinstance(right,torch.Tensor) else left==right
            checks['raw_token_ids']=packet.get('raw_token_ids')==reference.get('raw_token_ids')
            checks['text']=result['output']==reference_result['output']
            checks['decision']=result['accepted']==reference_result['accepted']
            l,r=result['presence_features'],reference_result['presence_features']
            differences={key:abs(float(l[key])-float(r[key])) for key in r}
            checks['presence_within_original_om_tolerance']=max(differences.values())<.003
            row.update(checks=checks,presence_feature_deltas=differences,passed=all(checks.values()))
            data['quality'].append(row)
            if not row['passed']:checkpoint();raise RuntimeError('v2 quality gate failed '+condition['name'])
        else:
            data['warmup' if warm else 'rows'].append(row)
            if result['output']!=baseline[1]['output']:checkpoint();raise RuntimeError('normal text changed '+condition['name'])
        model.runtime.trace.write(out/f'{condition["name"]}_{"quality" if quality else "warm" if warm else repeat}.trace.json')
        checkpoint();return row
    try:
        if request.get("quality_reference_directory"):
            source=Path(request["quality_reference_directory"])
            previous=json.loads((source/'results.json').read_text())
            if previous.get('case',{}).get('b')!=case.get('b') or previous.get('errors') or not all(q['passed'] for q in previous['quality']):
                raise RuntimeError('cannot reuse unmatched quality screen')
            baseline=(torch.load(source/'eager.pt',map_location='cpu',weights_only=False),previous['quality'][0]['result'])
            data['quality_reference_directory']=str(source)
        else:
            for condition in conditions:invoke(condition,-1,quality=True)
        if request.get("warmup",True):
            for condition in conditions:invoke(condition,-1,warm=True)
        for repeat in range(int(request.get('repeats',3))):
            rotation=repeat%len(conditions)
            for condition in conditions[rotation:]+conditions[:rotation]:invoke(condition,repeat)
        data['summary']={c['name']:(dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95))) if v else dict(n=0)) for c in conditions for v in [[row['gate_seconds'] for row in data['rows'] if row['condition']==c['name']]]}
        checkpoint();write(out/'summary.json',data['summary'])
        return dict(output_directory=str(out),summary=data['summary'],quality_passed=bool(data.get('quality_reference_directory')) or all(x['passed'] for x in data['quality']))
    except BaseException as error:
        data['errors'].append(repr(error));checkpoint();raise
