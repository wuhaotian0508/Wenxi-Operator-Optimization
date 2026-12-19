"""Small root-controlled screens: fixed inputs, one resident model, no config mixing."""
from contextlib import contextmanager, nullcontext, ExitStack
from pathlib import Path
import json,os,threading,time,uuid
ROOT=Path(__file__).resolve().parent

def run_screen(model,request):
    import torch,numpy as np,soundfile as sf
    from concurrent.futures import Future
    from parallel_v2_benchmark import fixtures,fresh_cache
    from tsasr_f210.nano_profile import NanoProfile
    from tsasr_f210.nano_beam_candidate import bind_nano_beam_candidate
    from tsasr_f210.presence_prepare import prepare_presence_cpu,resume_presence_scores
    from runtime_study.benchmark.cpu_rng import fixed_cpu_rng
    out=Path(request['output_directory']);out.mkdir(parents=True,exist_ok=True)
    assert not (out/'results.json').exists(),'do not overwrite a screen'
    case,a,raw,b,refs,pcm,_=fixtures(model,{})
    frozen={}
    # Reproduce the observed 8 completed windows in the real medium case.
    plan=[('campplus',16000,[0,8000,16000,24000,32000]),
          ('campplus',24000,[0]),('campplus',32000,[0]),('redimnet',32000,[0])]
    for branch,samples,starts in plan:
        pieces=[pcm[s:s+samples].astype(np.float32)/32768 for s in starts]
        wave=torch.from_numpy(np.stack(pieces)).to(model.device)
        with torch.autocast('npu',dtype=torch.float16,enabled=branch=='redimnet'):
            values=(model._camp_encode(wave,torch.full((len(pieces),),samples,device=model.device,dtype=torch.long))
                    if branch=='campplus' else model._redim_encode(wave))
        for start,value in zip(starts,values):
            f=Future();f.set_result(value)
            frozen[(branch,samples,start)]=(pcm[start:start+samples].astype('<i2').tobytes(),f)
    torch.npu.synchronize()
    data=dict(case=case,rms=model.nano_optimizations,lora=model.nano_lora_merge_info,
        scope='same saved B/A/T, references and 8 completed window cache; normal wall separate from quality; no pure kernel claims',
        quality=[],warmup=[],rows=[],errors=[])
    def save():(out/'results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    def metric(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)))
    @contextmanager
    def transcription(beam,profile,states):
        original=model._transcribe
        def call(*args,**kw):
            with bind_nano_beam_candidate(model.nano_wrapper.model.llm) if beam else nullcontext() as state:
                result=original(*args,**dict(kw,**({'profiler':profile} if profile else {})))
                if state:states.append(dict(topk=state.optimized_topk_calls,packed_transfers=state.packed_integer_transfers,
                                            zero_offset_gathers=state.zero_offset_gathers,fallbacks=state.fallbacks))
                return result
        model._transcribe=call
        try:yield
        finally:model._transcribe=original
    original_env={k:os.environ.get(k) for k in ('TSASR_NANO_WAIT_PREFETCH','TSASR_PRESENCE_DIRECT_SPECTRAL','TSASR_PRESENCE_PACKET_AUDIT')}
    baseline_packet=None;baseline_result=None
    def invoke(name,repeat,*,context='joint',wait_prefetch=False,pending=False,beam=False,direct=False,quality=False,warm=False,diagnostic=False):
        nonlocal baseline_packet,baseline_result
        model.runtime.drain()
        os.environ.update(TSASR_NANO_WAIT_PREFETCH='1' if wait_prefetch else '0',
            TSASR_PRESENCE_DIRECT_SPECTRAL='1' if direct else '0',TSASR_PRESENCE_PACKET_AUDIT='1')
        model.configure_runtime(policy='stage_v2',max_npu_concurrency=2,trace_enabled=True)
        sid=uuid.uuid4().hex;cache=fresh_cache(model,pcm,frozen,sid);states=[];packet=None
        device_profile=None
        if diagnostic:
            from tsasr_f210.device_profile import DeviceProfile
            device_profile=DeviceProfile(out/'device',enabled=True,label=name)
            class MarkedNanoProfile(NanoProfile):
                @contextmanager
                def span(self, stage, **kwargs):
                    with device_profile.mark('nano.'+stage),super().span(stage,**kwargs) as record:
                        yield record
            profile=MarkedNanoProfile(label=name)
        else:
            profile=NanoProfile(label=name,capture_tensors=True) if quality else None
        release=None;timer=None
        if pending:
            entered,release=threading.Event(),threading.Event()
            def prefetch():
                entered.set()
                if not release.wait(10):raise TimeoutError('benchmark admission release')
                wave=torch.from_numpy(pcm[:32000].astype(np.float32)/32768)[None].to(model.device)
                with torch.autocast('npu',dtype=torch.float16):value=model._redim_encode(wave)[0]
                torch.npu.current_stream(model.device).synchronize()
                return value
            f=model.runtime.submit(sid,'redimnet_target_prefix',prefetch,priority=30)
            assert entered.wait(10)
            cache.entries[('redimnet',32000,0)]=(pcm[:32000].astype('<i2').tobytes(),f)
        torch.npu.synchronize();torch.npu.reset_peak_memory_stats()
        try:
            with ExitStack() as stack:
                stack.enter_context(fixed_cpu_rng(torch,20261117))
                stack.enter_context(device_profile if diagnostic else nullcontext())
                if diagnostic:
                    stack.enter_context(device_profile.observe_call(torch.npu,'synchronize',label='torch_device_sync'))
                    import acl
                    stack.enter_context(device_profile.observe_call(acl.rt,'synchronize_stream',label='acl_stream_sync'))
                    from tsasr_f210.presence_operator_ranges import presence_forward_ranges
                    presence_ranges=stack.enter_context(presence_forward_ranges(model,enabled=True,include_workers=True,
                        detail=True,marker_factory=device_profile.mark))
                    from tsasr_f210.nano_operator_ranges import nano_operator_ranges
                    nano_ranges=stack.enter_context(nano_operator_ranges(model.nano_wrapper.model.llm,
                        device_profile.mark,enabled=context!='presence_solo'))
                stack.enter_context(transcription(beam,profile,states))
                if pending:
                    # Identical 20ms CPU admission hold, then a REAL ReDim forward.
                    timer=threading.Timer(.02,release.set);timer.start()
                started=time.perf_counter()
                if context=='nano_solo':
                    with model.runtime.device_context(),model.runtime.nano_lock:
                        text=model._transcribe(b,num_beams=4)
                    result=dict(output=text)
                elif context=='presence_solo':
                    with model.runtime.device_context(),model.runtime.presence_lock:
                        model._reference_local.references=dict(refs,target_cache=cache)
                        try:
                            packet=prepare_presence_cpu(model,a,raw,b,sid,target_cache=cache,prepare_spectral=True)
                            probability,features=model._presence(*resume_presence_scores(model,packet,sid))
                            result=dict(accepted=probability>=model.threshold,presence_probability=probability,presence_features=features)
                        finally:model._reference_local.references=None
                else:result=model.runtime.finish(a,raw,b,[],[],refs,4,{},started,sid,target_cache=cache)
                gate=time.perf_counter()-started
                model.runtime.drain();torch.npu.synchronize();drained=time.perf_counter()-started
        finally:
            if release:release.set()
            if timer:timer.join()
        row=dict(name=name,repeat=repeat,context=context,gate_seconds=gate,drained_seconds=drained,
            result=result,cache=cache.snapshot(),beam_candidate=states,
            controlled_pending_admission_hold_seconds=.02 if pending else 0,
            torch_peak_mib=torch.npu.max_memory_allocated()/2**20)
        if packet:row['presence_packet']=packet.summary()
        if diagnostic:
            row['diagnostic_profile']=device_profile.summary
            row['presence_ranges']=presence_ranges.summary()
            row['nano_ranges']=nano_ranges
            if context!='presence_solo':
                profile.write(out/'nano_host')
        events=model.runtime.trace.snapshot()
        def at(key):return next((e['ts']/1e6 for e in events if e['name']==key and e['args'].get('session_id')==sid),None)
        base=at('command_B_final_ready')
        row['B_offsets']={key:(at(key)-base if at(key) is not None and base is not None else None)
                         for key in ('nano_cpu_ready','nano_asr_task_ready','nano_encoder_start','nano_decode_start','presence_decision_ready','nano_result_ready','final_result_ready')}
        model.runtime.trace.write(out/f'{name}_{"quality" if quality else "warm" if warm else repeat}.trace.json')
        if quality:
            p=profile.export_fixture(out/(name+'.pt'))
            if not isinstance(p,dict):p=torch.load(out/(name+'.pt'),map_location='cpu',weights_only=False)
            if baseline_packet is None:baseline_packet,baseline_result=p,result
            row['checks']={k:torch.equal(p[k],baseline_packet[k]) for k in ('prompt_embeds','attention_mask','source_ids','prefill_last_logits')}
            row['checks'].update(tokens=p['raw_token_ids']==baseline_packet['raw_token_ids'],text=result['output']==baseline_result['output'],accepted=result['accepted']==baseline_result['accepted'])
            delta=max(abs(result['presence_features'][k]-baseline_result['presence_features'][k]) for k in result['presence_features'])
            row['feature_max_delta']=delta;row['checks']['presence']=delta<.003
            row['passed']=all(row['checks'].values());data['quality'].append(row)
        else:data['diagnostics' if diagnostic else 'warmup' if warm else 'rows'].append(row)
        save()
        if beam:assert states and all(s['topk']>0 for s in states),'beam switch inert'
        if direct:
            md=result['preparation_profiles']['presence']['metadata']
            assert md['direct_spectral_batches']>0,'direct switch inert'
        if quality:assert row['passed'],'quality gate failed'
        if context!='presence_solo':assert result['output']==case['reference'],'text changed'
        print('CRITICAL',json.dumps(dict(name=name,repeat=repeat,quality=quality,warm=warm,gate=gate,offsets=row['B_offsets'])),flush=True)
        return row
    try:
        if request.get('operator_profile'):
            data['diagnostics']=[]
            for context in ('nano_solo','presence_solo','joint'):
                invoke(context,-1,context=context,wait_prefetch=True,warm=True)
                for repeat in range(2):
                    invoke(context,repeat,context=context,wait_prefetch=True)
            for context in ('nano_solo','presence_solo'):
                invoke(context+'_device',0,context=context,wait_prefetch=True,diagnostic=True)
            data['summary']={name:metric([r['gate_seconds'] for r in data['rows'] if r['name']==name])
                             for name in dict.fromkeys(r['name'] for r in data['rows'])}
            data['status']='collected';save()
            return dict(status='collected',summary=data['summary'],output_directory=str(out))
        with bind_nano_beam_candidate(model.nano_wrapper.model.llm):pass
        for name,kwargs in [('baseline',{}),('beam',{'beam':True}),('direct',{'direct':True})]:
            invoke(name,-1,quality=True,**kwargs)
        for context in ('nano_solo','presence_solo','joint'):
            invoke(context,-1,context=context,warm=True)
            for repeat in range(2):invoke(context,repeat,context=context)
        for repeat in range(2):
            for legacy in ((True,False) if repeat==0 else (False,True)):
                invoke('pending_legacy' if legacy else 'pending_independent',repeat,pending=True,wait_prefetch=legacy)
        # Quality runs already warmed these exact paths. Compare against the
        # same-context baseline again, interleaved to expose drift.
        for name,kwargs,context in [('beam',{'beam':True},'nano_solo'),('direct',{'direct':True},'joint')]:
            for repeat in range(2):
                for on in ((False,True) if repeat==0 else (True,False)):
                    invoke(name if on else name+'_baseline',repeat,context=context,**(kwargs if on else {}))
        data['summary']={name:metric([r['gate_seconds'] for r in data['rows'] if r['name']==name]) for name in dict.fromkeys(r['name'] for r in data['rows'])}
        data['status']='passed';save()
        return dict(status='passed',summary=data['summary'],output_directory=str(out))
    except BaseException as e:
        data['status']='failed';data['errors'].append(repr(e));save();raise
    finally:
        for key,value in original_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
