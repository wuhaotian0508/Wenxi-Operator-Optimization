#!/usr/bin/env python3
"""Two controlled real PCM negative checks against the current resident service."""
import io,json,shutil,uuid,zipfile,argparse
from pathlib import Path
import numpy as np
from benchmark_pcm_service import Events,load_audio,run_case,ROOT

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--policies",default="eager_speculative,stage_aware")
    parser.add_argument("--output-name",default="negative_pcm")
    parser.add_argument("--freeze-prefix-at-endpoint",action="store_true")
    args=parser.parse_args()
    root=ROOT/'output/system_upgrade_20261117'
    state=json.loads((root/'service_v3/service.json').read_text())
    out=root/args.output_name;out.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/'datasetA.zip') as z:
        rows=[json.loads(x) for x in z.read('datasetA/neg.jsonl').decode().splitlines()]
        row=next(x for x in rows if x['唤醒音频']=='neg/kws_1054.wav')
        a,b=(load_audio(io.BytesIO(z.read('datasetA/'+row[k]))) for k in ('唤醒音频','识别音频'))
    case=dict(name='negative_kws_1054',audio=np.concatenate([np.zeros(4000),a,np.zeros(16000),b,np.zeros(24000)]),
              wake_word=row['唤醒文本'],reference=None,vad='energy',command_end=.25+len(a)/16000+1+len(b)/16000,
              dataset_row=row)
    events=Events(state['events'],state['pid']);results=[]
    with open(state['fifo'],'w',buffering=1) as sink:
        for policy in args.policies.split(','):
            request=dict(event='configure',request_id=uuid.uuid4().hex,mode='streaming',scheduler_policy=policy,
                         max_npu_concurrency=2,reuse_dae_cue=True,presence_precompute=True,speculative_enrollment=True,
                         endpoint_dae_prefetch=False,stream_first_chunk_seconds=2.0,freeze_prefix_at_endpoint=args.freeze_prefix_at_endpoint)
            sink.write(json.dumps(request)+'\n');sink.flush();events.wait('configured',180,request_id=request['request_id'])
            result=run_case(events,sink,dict(case,policy=policy))
            for path in Path('/tmp').glob('asr_online_*/'+result['session_id']):
                shutil.copytree(path,out/'audio'/policy,dirs_exist_ok=True)
            results.append(result)
            (out/'results.json').write_text(json.dumps(dict(results=results,methodology='one negative source, two real PCM+CTC+VAD automatic-endpoint policies, screening only'),ensure_ascii=False,indent=2)+'\n')
            value=result.get('result') or {}
            print(json.dumps(dict(policy=policy,wake_verified=result['wake_verified'],endpoint_seconds=result.get('detected_endpoint_to_result_seconds'),
                                  accepted=value.get('accepted'),output=value.get('output'),probability=value.get('presence_probability'),errors=result['errors']),ensure_ascii=False),flush=True)
            if not value or result['errors']:break
if __name__=='__main__':main()
