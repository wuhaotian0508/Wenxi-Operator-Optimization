"""Isolated exact 2s DAE window comparison, not a truncated end-to-end command."""
from pathlib import Path
import json,time,hashlib,wave

def run_dae_ab(model,request):
    import numpy as np,soundfile as sf,torch
    from parallel_v2_benchmark import write
    from tsasr_f210.nano_profile import NanoProfile
    from runtime_study.benchmark.cpu_rng import fixed_cpu_rng
    root=Path(__file__).resolve().parent;out=Path(request['output_directory']);out.mkdir(parents=True,exist_ok=True)
    base=root/'runtime_study/dae_tail/validated_assets/manifest.json'
    candidate=Path(request['manifest'])
    fixture=root/'output/performance_review/nano_profile/fixture'
    raw,sr=sf.read(fixture/'target_raw.wav',dtype='int16')
    raw=raw[:32000]
    if sr!=16000 or len(raw)!=32000:raise ValueError('needs fixed intact 2-second processing window')
    sf.write(out/'raw_2s.wav',raw,16000,subtype='PCM_16')
    old_artifact=getattr(model,'_artifact_root',None);model._artifact_root=out
    result=dict(input_samples=32000,methodology='same 2s DAE processing window, original E_norm+cue; not an endpoint latency benchmark',warmup=[],rows=[],quality={})
    try:
        model.configure_runtime(policy='eager_speculative',max_npu_concurrency=2,lstm_manifest=str(base),reuse_dae_cue=True)
        with model.runtime.device_context():prepared=model._separate_enrollment(fixture/'wake_mix.wav','你好科慕')
        captures={}
        def invoke(name,repeat,warm=False):
            torch.npu.synchronize();start=time.perf_counter()
            with model.runtime.device_context():path=model.separate_command(prepared,out/'raw_2s.wav','你好科慕',output_name=f'{name}_{repeat}_B.wav')
            torch.npu.synchronize();elapsed=time.perf_counter()-start
            pcm,_=sf.read(path,dtype='int16');row=dict(mode=name,repeat=repeat,wall_seconds=elapsed,samples=len(pcm),pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
            result['warmup' if warm else 'rows'].append(row);write(out/'results.json',result)
            return path,pcm
        for name,manifest in [('band384',base),('band256',candidate)]:
            model.configure_runtime(policy='eager_speculative',max_npu_concurrency=2,lstm_manifest=str(manifest),reuse_dae_cue=True)
            invoke(name,-1,warm=True)
            for repeat in range(int(request.get('repeats',3))):captures[name]=invoke(name,repeat)
        first,second=captures['band384'][1],captures['band256'][1]
        result['quality'].update(pcm_identical=bool(np.array_equal(first,second)),sample_count_equal=len(first)==len(second),max_pcm_abs_error=int(np.max(np.abs(first.astype(np.int32)-second.astype(np.int32)))))
        tokens=[]
        for name in ('band384','band256'):
            with fixed_cpu_rng(torch,20261117,purpose='band_window_raw_token_equivalence'),model.runtime.device_context():
                profile=NanoProfile(label=name,capture_tensors=True);text=model._transcribe(captures[name][0],num_beams=4,profiler=profile);packet=profile.export_fixture(out/(name+'.pt'))
                tokens.append(dict(text=text,raw_token_ids=packet['raw_token_ids']))
        result['quality'].update(raw_tokens_equal=tokens[0]==tokens[1],transcripts=tokens,passed=bool(np.array_equal(first,second)) and tokens[0]==tokens[1])
        result['summary']={name:dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v))) for name in captures for v in [[r['wall_seconds'] for r in result['rows'] if r['mode']==name]]}
        write(out/'results.json',result)
        if not result['quality']['passed']:raise RuntimeError('Band256 full-window quality gate failed')
        return dict(output_directory=str(out),quality=result['quality'],summary=result['summary'])
    finally:
        if old_artifact is None:model.__dict__.pop('_artifact_root',None)
        else:model._artifact_root=old_artifact
