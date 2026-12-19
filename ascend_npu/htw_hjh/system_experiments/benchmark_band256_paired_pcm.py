#!/usr/bin/env python3
"""Band384/Band256 matched stage_v2 real PCM: same settings, alternate AB/BA."""
import argparse,hashlib,io,json,os,shutil,uuid,zipfile
from pathlib import Path
import numpy as np
from benchmark_pcm_service import ROOT,Events,load_audio,run_case
from benchmark_length_sweep import build_cases
from benchmark_caibinghao_nano import exclusive_npu_lock
from band_pcm_tools import dump,wave_info,trace_info,summarize

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=['warmup','measure'],default='measure')
    ap.add_argument('--repeats',type=int,default=5)
    ap.add_argument('--output',type=Path,default=ROOT/'output/band256_full_validation/paired_pcm')
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    results_file=out/(args.phase+'_results.json')
    if results_file.exists():raise RuntimeError('Refusing to overwrite experiment')
    state=json.loads((ROOT/'output/band256_full_validation/service/service.json').read_text())
    command=Path('/proc')/str(state['pid'])/'cmdline'
    if not command.exists() or b'stream_server.py' not in command.read_bytes():raise RuntimeError('Recorded service is not alive')
    events=Events(state['events'],state['pid']);events.wait('READY',900)
    band=json.loads((ROOT/'output/parallel_v2/band256_result.json').read_text());assert band['status']=='passed'
    manifests=dict(band384=str(ROOT/'runtime_study/dae_tail/validated_assets/manifest.json'),band256=band['validated_manifest'])
    cases=list(build_cases([1,2,4],'energy'))
    with zipfile.ZipFile(ROOT/'datasetA.zip') as z:
        row=next(json.loads(x) for x in z.read('datasetA/neg.jsonl').decode().splitlines() if json.loads(x)['唤醒音频']=='neg/kws_1054.wav')
        a,b=(load_audio(io.BytesIO(z.read('datasetA/'+row[k]))) for k in ('唤醒音频','识别音频'))
        cases.append(dict(name='negative_1054',reference=None,wake_word=row['唤醒文本'],vad='energy',target_source_seconds=len(b)/16000,
            command_end=.25+len(a)/16000+1+len(b)/16000,audio=np.concatenate([np.zeros(4000),a,np.zeros(16000),b,np.zeros(24000)])))
    for case in cases:case['input_pcm_sha256']=hashlib.sha256((np.clip(case['audio'],-1,1)*32767).astype('<i2').tobytes()).hexdigest()
    rows=[];metadata=dict(phase=args.phase,repeats=args.repeats,manifests=manifests,policy='stage_v2',compute=2,om=1,npu_workers=2,first_window=2.,window=3.,overlap=.15,
        observers='same lightweight host DAE/ACL/spectral audit and once-per-utterance token capture, no per-token profiler or added sync',memory='Torch allocator peak excludes some ACL allocations',pool='same resident validated union pool, idle Band selection switch; no per-case OM reload')
    fd=os.open(state['fifo'],os.O_WRONLY|os.O_NONBLOCK)
    os.set_blocking(fd,True)
    with os.fdopen(fd,'w',buffering=1) as sink:
        def request(value,event='diagnostic_result',timeout=600):
            value=dict(value,request_id=uuid.uuid4().hex);sink.write(json.dumps(value)+'\n');sink.flush();return events.wait(event,timeout,request_id=value['request_id'])[0]
        if args.phase=='warmup':
            request(dict(event='diagnostic',kind='parallel_v2',experiment='reload',policy='stage_v2',lstm_manifest=manifests['band256']))
        else:
            warm=json.loads((out/'warmup_results.json').read_text())
            assert len(warm['results'])==8 and all(r['matched'] for r in warm['results'])
            current=request(dict(event='diagnostic',kind='parallel_v2',experiment='controls',band_policy='band256'))
            assert current['band_policy']['pool_identity']==warm['results'][-1]['band_selection']['pool_identity'], 'Warm pool was replaced'
        def controls(**kwargs):return request(dict(event='diagnostic',kind='parallel_v2',experiment='controls',**kwargs))
        with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')):
            controls(capture_raw_tokens=True,begin_cpu_rng=True,environment=dict(TSASR_PHASE_COMPUTE_BUDGET='2',TSASR_PHASE_OM_BUDGET='1',TSASR_PRESENCE_PACKET_AUDIT='1',TSASR_PRESENCE_PREPARE_SPECTRAL='1',TSASR_PRESENCE_FREEZE_AT_B_FINAL='1',TSASR_PRESENCE_FREEZE_AT_ENDPOINT='0',TSASR_CAM_CACHE_PREP_LEGACY='0',TSASR_TRACE_ACL='1'))
            try:
                for repeat in range(args.repeats):
                    rotation=repeat%len(cases)
                    for index,case in enumerate(cases[rotation:]+cases[:rotation]):
                        for arm in (('band384','band256') if (repeat+index)%2==0 else ('band256','band384')):
                            directory=out/args.phase/f'r{repeat}'/case['name']/arm;directory.mkdir(parents=True,exist_ok=True)
                            request(dict(event='configure',mode='streaming',scheduler_policy='stage_v2',max_npu_concurrency=2,reuse_dae_cue=True,presence_precompute=True,speculative_enrollment=True,endpoint_dae_prefetch=False,stream_first_chunk_seconds=2.,freeze_prefix_at_endpoint=False),event='configured',timeout=180)
                            selected=controls(band_policy=arm,cpu_rng_seed=20261117,reset_peak_memory=True,environment=dict(TSASR_DAE_PROFILE_DIR=str(directory/'dae_profiles')))
                            result=run_case(events,sink,dict(case,repeat=repeat,arm=arm,phase=args.phase))
                            value=result.get('result');result['matched']=bool(value) and value['output']==(case['reference'] if case['reference'] is not None else 'NULL')
                            result['premature_endpoint']=bool(value) and value['endpoint_detection']['command_endpoint']<case['command_end']-.1
                            result['pcm']={}
                            if value:
                                session=next(Path('/tmp').glob('asr_online_*/'+result['session_id']))
                                for key,file in [('A','enroll_A_listen.wav'),('T','command.wav')]:result['pcm'][key]=wave_info(session/file)
                                b=session/'stream/stream_command_B.wav'
                                if not b.exists():b=session/'command_B_listen.wav'
                                result['pcm']['B']=wave_info(b);shutil.copytree(session,directory/'audio',dirs_exist_ok=True)
                            trace=directory/'trace.json';complete=controls(export_trace=str(trace))
                            result['trace']=trace_info(trace,result['session_id']) if value else {}
                            result['complete_phase_resources']=complete.get('phase_resources');result['band_selection']=selected['band_policy']
                            result['dae_profile_paths']=[str(x) for x in (directory/'dae_profiles').glob('*.json')]
                            rows.append(result);dump(results_file,dict(metadata=metadata,results=rows))
                            if args.phase=='measure':dump(out/'summary.json',summarize(rows))
                            print(json.dumps(dict(phase=args.phase,repeat=repeat,case=case['name'],arm=arm,endpoint=result.get('detected_endpoint_to_result_seconds'),B_ready=result['trace'].get('endpoint_to_B'),matched=result['matched'],errors=result['errors']),ensure_ascii=False),flush=True)
                            if not value or result['errors'] or result['premature_endpoint'] or not result['matched']:raise RuntimeError('Invalid case, inspect saved artifacts')
            finally:controls(restore_cpu_rng=True,environment=dict(TSASR_DAE_PROFILE_DIR=None,TSASR_TRACE_ACL=None))
    print('DONE',str(results_file),flush=True)
if __name__=='__main__':main()
