import json
import statistics
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED

def main():
    import torch
    rec=NanoNpuRecognizer(prepack_encoder=True,fused_rms=True,encoder_backend='auto',num_beams=4)
    records=[];refs={}
    try:
        for audio in [SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav']:
            for iteration in range(5):
                for mode in (['hf','shared'] if iteration%2==0 else ['shared','hf']):
                    rec.beam_backend=mode
                    torch.manual_seed(20260904)
                    row=rec.transcribe(audio)
                    if mode=='hf' and iteration==1:refs[str(audio)]=row['ids']
                    row.update(audio=str(audio),iteration=iteration,warmup=iteration<2)
                    records.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
                    (ROOT/'beam_shared_end_to_end.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    finally:rec.close()
    summary={}
    for audio in dict.fromkeys(x['audio'] for x in records):
        summary[audio]={}
        for mode in ['hf','shared']:
            rows=[x for x in records if x['audio']==audio and x['beam_backend']==mode and not x['warmup']]
            summary[audio][mode]=dict(median_seconds=statistics.median(x['seconds'] for x in rows),
                median_decode_seconds=statistics.median(x['decode_seconds'] for x in rows),
                all_ids_match=all(x['ids']==refs[audio] for x in rows))
    (ROOT/'beam_shared_end_to_end_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
