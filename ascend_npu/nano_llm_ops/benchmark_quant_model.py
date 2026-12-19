import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED

def main():
    import torch
    from quant_runtime import load_quant_library,quant_candidates,apply_quant
    rec=NanoNpuRecognizer(prepack_encoder=True,fused_rms=True)
    load_quant_library()
    print('Preparing experimental INT8 weights',flush=True)
    candidates=quant_candidates(rec.nano.llm)
    print('Quant candidates',len(candidates),flush=True)
    # Do not mix CPU-heavy compilation with end-to-end latency measurements.
    while subprocess.run(['pgrep','-u',str(os.getuid()),'-x','atc.bin'],capture_output=True).returncode==0:
        print('Waiting for ATC before timing',flush=True)
        time.sleep(10)
    records=[];refs={}
    modes=['fp16','int8_body','int8_all']
    for audio in [SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav']:
        for iteration in range(4):
            for mode in modes[iteration%3:]+modes[:iteration%3]:
                apply_quant(candidates,mode)
                torch.manual_seed(20260904)
                try:
                    row=rec.transcribe(audio)
                    if str(audio) not in refs:refs[str(audio)]=row['ids']
                    row.update(audio=str(audio),mode=mode,iteration=iteration,warmup=iteration==0,matches_reference=row['ids']==refs[str(audio)])
                except Exception as e:
                    row=dict(audio=str(audio),mode=mode,iteration=iteration,warmup=iteration==0,error=str(e),matches_reference=False)
                records.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
                (ROOT/'stage5_quant_model_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    summary={}
    for audio in refs:
        summary[audio]={}
        for mode in modes:
            rows=[x for x in records if x['audio']==audio and x['mode']==mode and not x['warmup']]
            values=[x['seconds'] for x in rows if 'seconds' in x]
            summary[audio][mode]=dict(seconds=statistics.median(values) if values else None,all_ids_match=all(x['matches_reference'] for x in rows))
    (ROOT/'stage5_quant_model_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    apply_quant(candidates,'fp16')

if __name__=='__main__':main()
