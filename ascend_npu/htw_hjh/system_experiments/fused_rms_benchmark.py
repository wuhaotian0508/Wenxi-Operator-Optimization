"""Root-only same-model fused RMS screen, independent from timed quality capture."""
from pathlib import Path
import json,time,uuid
ROOT=Path(__file__).resolve().parent

def run_fused_rms(model, request):
    import torch,numpy as np,torch_npu
    from benchmark_caibinghao_nano import fixture_cases
    from runtime_study.benchmark.cpu_rng import fixed_cpu_rng
    from tsasr_f210.nano_optim import apply_fused_rms,set_fused_rms_enabled
    from tsasr_f210.nano_profile import NanoProfile
    from parallel_v2_benchmark import fixtures,fresh_cache
    out=Path(request['output_directory']);out.mkdir(parents=True,exist_ok=True)
    llm=model.nano_wrapper.model.llm
    d=dict(quality=[],probe=[],warmup=[],rows=[],errors=[],method='same F210 merged LoRA, Beam4/shared, all four existing optimizations; rotated same-B normal wall, profile only in separate quality pass',nano_optimizations=model.nano_optimizations,lora=model.nano_lora_merge_info)
    def save():(out/'results.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    count=apply_fused_rms(llm)
    if not count:count=sum(bool(getattr(m,'_nano_fused',False)) for m in llm.modules())
    assert count>0
    d['installed_rms_count']=count;d['input_layouts']=[];d['quality_fused_calls']=0;save()
    seen_layouts=set()
    def observe(module, inputs):
        x=inputs[0];key=(tuple(x.shape),x.is_contiguous(),torch_npu.get_npu_format(x))
        if key not in seen_layouts:
            seen_layouts.add(key);d['input_layouts'].append(dict(shape=list(x.shape),contiguous=key[1],format=key[2],weight_format=torch_npu.get_npu_format(module.weight)))
        if module.enabled:d['quality_fused_calls']+=1
    hooks=[m.register_forward_pre_hook(observe) for m in llm.modules() if getattr(m,'_nano_fused',False)]
    def enable(on):
        torch.npu.synchronize();assert set_fused_rms_enabled(llm,on)==count
    def transcribe(case,profile=None):
        with model.runtime.device_context(),model.runtime.nano_lock:
            return model._transcribe(Path(case['b']),num_beams=4,profiler=profile)
    try:
        # Synthetic diagnostics include gapped PackedQKV-like rows, head and hidden widths.
        for width in (128,1024):
            for batch,steps,strided in ((1,31,False),(4,1,False),(4,1,True)):
                x=torch.randn(batch,steps,width*(3 if strided else 1),device='cpu',dtype=torch.float16).to(model.device)[...,:width]
                w=torch.ones(width,device=model.device,dtype=torch.float16)
                expected=(x.float()*torch.rsqrt(x.float().pow(2).mean(-1,keepdim=True)+1e-6)).half()*w
                actual=torch.ops.nano_perf.rms(x.contiguous(),w,1e-6)
                actual_cpu,expected_cpu=actual.cpu(),expected.cpu()
                diff=float((actual_cpu.float()-expected_cpu.float()).abs().max().item())
                good=bool(torch.isfinite(actual_cpu).all()) and torch.allclose(actual_cpu,expected_cpu,rtol=.002,atol=.002)
                d['probe'].append(dict(shape=list(x.shape),original_contiguous=x.is_contiguous(),input_format=torch_npu.get_npu_format(x),weight_format=torch_npu.get_npu_format(w),max_abs_diff=diff,passed=good));save()
                assert good,'RMS numerical probe failed'
        for eps in (1e-6,1e-5):
            x=(torch.randn(4,1,128)*1e-4).half().to(model.device)
            w=torch.linspace(.5,1.5,128).half().to(model.device)
            expected=(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+eps)).half()*w
            actual=torch.ops.nano_perf.rms(x,w,eps)
            actual_cpu,expected_cpu=actual.cpu(),expected.cpu()
            good=bool(torch.isfinite(actual_cpu).all()) and torch.allclose(actual_cpu,expected_cpu,rtol=.002,atol=.002)
            d['probe'].append(dict(shape=list(x.shape),eps=eps,scale=1e-4,max_abs_diff=float((actual_cpu.float()-expected_cpu.float()).abs().max().item()),passed=good));save()
            assert good,'RMS epsilon probe failed'
        cases=fixture_cases(ROOT/'output/performance_review/nano_profile');baseline={}
        for case in cases:
            for on in (False,True):
                enable(on);profile=NanoProfile(label=case['name']+str(on),capture_tensors=True)
                with fixed_cpu_rng(torch,20261117):text=transcribe(case,profile)
                packet=profile.export_fixture(out/f"{case['name']}_{int(on)}.pt")
                if not isinstance(packet,dict):packet=torch.load(out/f"{case['name']}_{int(on)}.pt",map_location='cpu',weights_only=False)
                row=dict(case=case['name'],fused=on,text=text,raw_token_ids=packet['raw_token_ids'])
                if not on:baseline[case['name']]=(packet,text)
                else:
                    ref,reftext=baseline[case['name']]
                    row['checks']={k:torch.equal(packet[k],ref[k]) for k in ('prompt_embeds','attention_mask','source_ids')}
                    row['checks'].update(tokens=packet['raw_token_ids']==ref['raw_token_ids'],text=text==reftext)
                    l,r=packet['prefill_last_logits'],ref['prefill_last_logits']
                    row['prefill_logits_max_abs_diff']=float((l.float()-r.float()).abs().max().item())
                    row['checks']['finite_logits']=bool(torch.isfinite(l).all())
                    row['passed']=all(row['checks'].values())
                d['quality'].append(row);save()
                if on:assert row['passed'],'Fused RMS full-model quality failed'
        for hook in hooks:hook.remove()
        hooks=[]
        # Same references, B and frozen completed speaker windows in both modes.
        middle,a,raw,b,refs,pcm,frozen=fixtures(model,{})
        def invoke(on,context,repeat,warm=False):
            enable(on);sid=uuid.uuid4().hex
            model.configure_runtime(policy='stage_v2',max_npu_concurrency=2,trace_enabled=True)
            cache=fresh_cache(model,pcm,frozen,sid)
            torch.npu.synchronize();torch.npu.reset_peak_memory_stats()
            with fixed_cpu_rng(torch,20261117):
                started=time.perf_counter()
                if context=='solo':
                    text=transcribe(middle);result=dict(output=text)
                else:
                    result=model.runtime.finish(a,raw,b,[],[],refs,4,{},started,sid,target_cache=cache)
                wall=time.perf_counter()-started
                model.runtime.drain();torch.npu.synchronize()
            assert result['output']==baseline['middle'][1],'Timed output changed'
            row=dict(fused=on,context=context,repeat=repeat,wall_seconds=wall,result=result)
            d['warmup' if warm else 'rows'].append(row);save()
            print('FUSED_RMS',json.dumps({k:v for k,v in row.items() if k!='result'}),flush=True)
        for context in ('solo','stage_v2'):
            for on in (False,True):invoke(on,context,-1,warm=True)
            for repeat in range(int(request.get('repeats',3))):
                for on in ((False,True) if repeat%2==0 else (True,False)):invoke(on,context,repeat)
        d['summary']={context:{str(on):dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v))) for on in (False,True) for v in [[r['wall_seconds'] for r in d['rows'] if r['context']==context and r['fused']==on]]} for context in ('solo','stage_v2')}
        d['status']='passed';save()
        return dict(status='passed',count=count,summary=d['summary'],output_directory=str(out))
    except BaseException as e:
        d['errors'].append(repr(e));d['status']='failed';save();raise
    finally:
        for hook in hooks:hook.remove()
        enable(False)
