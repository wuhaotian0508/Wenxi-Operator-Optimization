import json
import statistics
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED

def main():
    import torch
    from beam_npu_engine import NanoBeamEngine
    rec=NanoNpuRecognizer(prepack_encoder=True,fused_rms=True,encoder_backend='auto',num_beams=4)
    beam=NanoBeamEngine(rec.nano.llm,max_tokens=64,reuse_kv=False)
    records=[];refs={}
    modes=['hf_beam4','cpu_state','shared_prefix']
    def custom_generate(embeds,eos):
        beam.prepare(embeds)
        return beam.generate_beam(embeds,eos,shared_prefix=active_mode=='shared_prefix')
    old_generate=rec.engine.generate
    try:
        for audio in [SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav']:
            for iteration in range(4):
                for active_mode in modes[iteration%3:]+modes[:iteration%3]:
                    torch.manual_seed(20260904)
                    if active_mode=='hf_beam4':
                        rec.engine.generate=old_generate
                        num_beams=4
                    else:
                        rec.engine.generate=custom_generate
                        num_beams=1  # Reuse the acoustic wrapper; replacement executes beam-4.
                    try:
                        row=rec.transcribe(audio,num_beams=num_beams)
                        if active_mode=='hf_beam4' and str(audio) not in refs:refs[str(audio)]=row['ids']
                        row.update(audio=str(audio),mode=active_mode,iteration=iteration,warmup=iteration==0,num_beams=4,
                            actual_beams=4,matches_reference=row['ids']==refs[str(audio)])
                    except Exception as e:
                        row=dict(audio=str(audio),mode=active_mode,iteration=iteration,warmup=iteration==0,error=str(e),matches_reference=False)
                    records.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
                    (ROOT/'beam_optimization_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
        # Cold output is retained, but correctness is checked against warmed HF.
        for audio in dict.fromkeys(x['audio'] for x in records):
            reference=next((x['ids'] for x in records if x['audio']==audio and x['mode']=='hf_beam4' and not x['warmup'] and 'ids' in x),None)
            for row in records:
                if row['audio']==audio:
                    row['matches_reference']=row.get('ids')==reference
                    row['num_beams']=4
        (ROOT/'beam_optimization_results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
        summary={}
        for audio in dict.fromkeys(x['audio'] for x in records):
            summary[audio]={}
            for mode in modes:
                rows=[x for x in records if x['audio']==audio and x['mode']==mode and not x['warmup']]
                good=[x for x in rows if 'seconds' in x]
                summary[audio][mode]=dict(successful_runs=len(good),all_ids_match=all(x['matches_reference'] for x in rows),
                    median_seconds=statistics.median(x['seconds'] for x in good) if good else None,
                    median_decode_seconds=statistics.median(x['decode_seconds'] for x in good) if good else None)
        (ROOT/'beam_optimization_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    finally:
        rec.engine.generate=old_generate
        rec.close()

if __name__=='__main__':main()
