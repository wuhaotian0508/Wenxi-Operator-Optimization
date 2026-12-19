import json
import statistics
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED

def main():
    import torch
    rec=NanoNpuRecognizer(prepack_encoder=True,fused_rms=True,encoder_backend='auto',num_beams=4)
    records=[]
    try:
        for audio in [SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav']:
            for iteration in range(4):
                for beams in ([1,4] if iteration%2==0 else [4,1]):
                    torch.manual_seed(20260904)
                    try:
                        row=rec.transcribe(audio,num_beams=beams)
                        row.update(audio=str(audio),iteration=iteration,warmup=iteration==0)
                    except Exception as e:
                        row=dict(audio=str(audio),num_beams=beams,iteration=iteration,warmup=iteration==0,error=str(e))
                    records.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
                    (ROOT/'optimized_beam_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
        summary={}
        for audio in dict.fromkeys(x['audio'] for x in records):
            summary[audio]={}
            for beams in [1,4]:
                rows=[x for x in records if x['audio']==audio and x['num_beams']==beams and not x['warmup']]
                valid=[x for x in rows if 'seconds' in x]
                summary[audio][str(beams)]=dict(successful_runs=len(valid),
                    median_seconds=statistics.median(x['seconds'] for x in valid) if valid else None,
                    median_decode_seconds=statistics.median(x['decode_seconds'] for x in valid) if valid else None,
                    texts=list(dict.fromkeys(x['text'] for x in valid)))
        (ROOT/'optimized_beam_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    finally:rec.close()

if __name__=='__main__':main()
