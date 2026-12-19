import json
import statistics
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED

def main():
    import torch
    from fused_runtime import load_fused_library,fusion_candidates,apply_fusion
    load_fused_library()
    rec=NanoNpuRecognizer(prepack_encoder=True)
    replacements=fusion_candidates(rec.nano.llm)
    print('Fusion modules',len(replacements),flush=True)
    audios=[SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav']
    modes=['encoder_layout','rms','rms_silu']
    records=[];refs={}
    for audio in audios:
        for iteration in range(4):
            for mode in modes[iteration%3:]+modes[:iteration%3]:
                apply_fusion(replacements,rms=mode!='encoder_layout',silu=mode=='rms_silu')
                torch.manual_seed(20260904)
                try:
                    row=rec.transcribe(audio)
                    if str(audio) not in refs:refs[str(audio)]=row['ids']
                    row.update(audio=str(audio),iteration=iteration,warmup=iteration==0,mode=mode,
                        matches_reference=row['ids']==refs[str(audio)])
                except Exception as e:
                    row=dict(audio=str(audio),iteration=iteration,warmup=iteration==0,mode=mode,error=str(e),matches_reference=False)
                print(json.dumps(row,ensure_ascii=False),flush=True);records.append(row)
                (ROOT/'stage3_fused_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    summary={}
    for audio in audios:
        summary[str(audio)]={}
        for mode in modes:
            rows=[x for x in records if x['audio']==str(audio) and x['mode']==mode and not x['warmup']]
            summary[str(audio)][mode]=dict(correct=all(x['matches_reference'] for x in rows),
                seconds=statistics.median(x['seconds'] for x in rows if 'seconds' in x) if any('seconds' in x for x in rows) else None)
    (ROOT/'stage3_fused_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
