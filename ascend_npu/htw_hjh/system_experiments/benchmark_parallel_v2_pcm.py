#!/usr/bin/env python3
"""Small paired real PCM comparison: same audio, matched resident model, automatic endpoint."""
import io,json,shutil,uuid,zipfile
from pathlib import Path
import numpy as np
from benchmark_pcm_service import Events,ROOT,load_audio,run_case
from benchmark_length_sweep import build_cases

def main():
    out=ROOT/'output/parallel_v2/pcm';out.mkdir(parents=True,exist_ok=True)
    state=json.loads((out.parent/'service/service.json').read_text());events=Events(state['events'],state['pid'])
    band=json.loads((out.parent/'band256_result.json').read_text())
    if band['status']!='passed':raise RuntimeError('Band256 layer gate failed')
    all_results=[]
    with zipfile.ZipFile(ROOT/'datasetA.zip') as z:
        row=next(json.loads(x) for x in z.read('datasetA/neg.jsonl').decode().splitlines() if json.loads(x)['唤醒音频']=='neg/kws_1054.wav')
        wake,target=(load_audio(io.BytesIO(z.read('datasetA/'+row[k]))) for k in ('唤醒音频','识别音频'))
        negative=dict(name='negative_1054',reference=None,wake_word=row['唤醒文本'],vad='energy',command_end=.25+len(wake)/16000+1+len(target)/16000,
                      target_source_seconds=len(target)/16000,audio=np.concatenate([np.zeros(4000),wake,np.zeros(16000),target,np.zeros(24000)]))
    with open(state['fifo'],'w',buffering=1) as sink:
        def request(value,event='diagnostic_result',timeout=600):
            value=dict(value,request_id=uuid.uuid4().hex);sink.write(json.dumps(value)+'\n');sink.flush()
            return events.wait(event,timeout,request_id=value['request_id'])[0]
        request(dict(event='diagnostic',kind='parallel_v2',experiment='reload',environment=dict(TSASR_PHASE_COMPUTE_BUDGET='2',TSASR_PRESENCE_FREEZE_AT_B_FINAL='1',TSASR_PRESENCE_FREEZE_AT_ENDPOINT='0')))
        for condition,policy,slots,manifest in [('baseline','stage_aware',1,str(ROOT/'runtime_study/dae_tail/validated_assets/manifest.json')),('v2_band256','stage_v2',2,band['validated_manifest'])]:
            configured=request(dict(event='configure',mode='streaming',scheduler_policy=policy,max_npu_concurrency=slots,lstm_manifest=manifest,
                         reuse_dae_cue=True,presence_precompute=True,speculative_enrollment=True,endpoint_dae_prefetch=False,
                         stream_first_chunk_seconds=2.,freeze_prefix_at_endpoint=False),event='configured',timeout=180)
            rows=[]
            for case in [*build_cases([1,2,4],'energy'),negative]:
                result=run_case(events,sink,dict(case,condition=condition))
                value=result.get('result')
                if value:
                    result['text_matches_reference']=(value['output']==case['reference']) if case['reference'] is not None else value['output']=='NULL'
                    result['premature_endpoint']=value['endpoint_detection']['command_endpoint']<case['command_end']-.1
                    for path in Path('/tmp').glob('asr_online_*/'+result['session_id']):shutil.copytree(path,out/condition/'audio'/case['name'],dirs_exist_ok=True)
                rows.append(result);all_results.append(result)
                (out/condition).mkdir(exist_ok=True)
                (out/condition/'results.json').write_text(json.dumps(dict(configuration=configured,lstm_manifest=manifest,results=rows,methodology='one run per controlled source; no stop/flush; quality screen, not production percentiles'),ensure_ascii=False,indent=2)+'\n')
                (out/'results.json').write_text(json.dumps(dict(results=all_results),ensure_ascii=False,indent=2)+'\n')
                print(json.dumps(dict(condition=condition,name=case['name'],endpoint_seconds=result.get('detected_endpoint_to_result_seconds'),output=value.get('output') if value else None,matched=result.get('text_matches_reference'),errors=result['errors']),ensure_ascii=False),flush=True)
                trace=Path(state['events']).parent/'service.trace.json'
                if trace.exists():(out/condition/(case['name']+'.trace.json')).write_text(trace.read_text())
                if not value or result['errors'] or result.get('premature_endpoint') or not result['text_matches_reference']:
                    raise RuntimeError('invalid PCM comparison; inspect saved case')
if __name__=='__main__':main()
