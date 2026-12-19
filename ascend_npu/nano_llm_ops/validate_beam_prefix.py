"""Fixed-embedding beam comparison, including max-token and longer-prefix cases."""
import json
from pathlib import Path
import statistics
import time
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED

def main():
    import torch
    import soundfile as sf
    import numpy as np
    from beam_npu_engine import NanoBeamEngine
    from beam_prefix import shared_beam_prefill
    rec=NanoNpuRecognizer(prepack_encoder=True,fused_rms=True,encoder_backend='auto',num_beams=4)
    engine=NanoBeamEngine(rec.nano.llm,max_tokens=64,reuse_kv=False)
    wave,rate=sf.read(SHARED/'output/assistant/validation_zh_6s.wav',dtype='float32')
    # Explicitly synthetic stress inputs, not accuracy evaluation data.
    for count in [2,3]:
        sf.write(ROOT/f'beam_stress_{count}.wav',np.concatenate([wave,np.zeros(int(.2*rate),dtype=np.float32)]*count),rate)
    audios=[SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav',ROOT/'beam_stress_2.wav',ROOT/'beam_stress_3.wav']
    records=[]
    try:
        with torch.inference_mode(),torch.autocast('npu',dtype=torch.float16):
            for audio in audios:
                runtime=dict(rec.wrapper.kwargs)
                runtime.pop('frontend',None);runtime.pop('tokenizer',None)
                runtime.update(device='npu:0',language=None,use_itn=False)
                torch.manual_seed(20260904)
                embeds,_,batch,_,_=rec.nano.inference_prepare(
                    [rec.nano.generate_chatml(rec.nano.get_prompt([],None,True),str(audio))],
                    key=['fixed'],tokenizer=rec.tokenizer,frontend=rec.wrapper.kwargs['frontend'],**runtime)
                embeds=embeds.to(next(rec.nano.llm.parameters()).dtype)
                mask=batch.get('attention_mask')
                if mask is not None and not bool(mask.all()):raise ValueError('Only unpadded input supported')
                def hf(limit,share=False):
                    kwargs=dict(inputs_embeds=embeds,attention_mask=mask,max_new_tokens=limit,
                        do_sample=False,num_beams=4,num_return_sequences=1,use_cache=True,
                        early_stopping=True,length_penalty=1.,pad_token_id=rec.nano.llm.config.pad_token_id or rec.eos[0])
                    if share:
                        with shared_beam_prefill(rec.nano.llm) as state:
                            out=rec.nano.llm.generate(**kwargs)[0].cpu().tolist()
                        if not state['used']:raise RuntimeError('Shared prefill was not used')
                        return out
                    return rec.nano.llm.generate(**kwargs)[0].cpu().tolist()
                # Independent warmed HF reference on exactly the same embeddings.
                hf(64); reference=hf(64)
                for iteration in range(4):
                    modes=['hf','shared_hf','shared_manual']
                    for mode in modes[iteration%3:]+modes[:iteration%3]:
                        torch.npu.synchronize();start=time.perf_counter()
                        if mode=='hf':ids=hf(64)
                        elif mode=='shared_hf':ids=hf(64,True)
                        else:
                            engine.prepare(embeds)
                            ids=engine.generate_beam(embeds,rec.eos,shared_prefix=True)
                        torch.npu.synchronize()
                        row=dict(audio=str(audio),mode=mode,iteration=iteration,warmup=iteration==0,
                            seconds=time.perf_counter()-start,ids=ids,matches_reference=ids==reference,
                            text=rec.tokenizer.decode(ids,skip_special_tokens=True),prefix_tokens=embeds.shape[1])
                        records.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
                        (ROOT/'beam_prefix_validation.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
                for limit in [1,2,4,8]:
                    expected=hf(limit)
                    for mode in ['shared_hf','shared_manual']:
                        if mode=='shared_hf':ids=hf(limit,True)
                        else:
                            engine.max_tokens=limit;engine.prepare(embeds)
                            ids=engine.generate_beam(embeds,rec.eos,shared_prefix=True)
                        row=dict(audio=str(audio),mode=mode,max_new_tokens=limit,ids=ids,expected_ids=expected,matches_reference=ids==expected)
                        records.append(row);print(json.dumps(row),flush=True)
                engine.max_tokens=64
                (ROOT/'beam_prefix_validation.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    finally:rec.close()
    summary={}
    for audio in dict.fromkeys(x['audio'] for x in records):
        summary[audio]={}
        for mode in ['hf','shared_hf','shared_manual']:
            rows=[x for x in records if x['audio']==audio and x['mode']==mode and 'seconds' in x and not x['warmup']]
            if rows:summary[audio][mode]=dict(median_decode_seconds=statistics.median(x['seconds'] for x in rows),
                all_ids_match=all(x['matches_reference'] for x in rows))
    (ROOT/'beam_prefix_summary.json').write_text(json.dumps(dict(summary=summary,all_ids_match=all(x['matches_reference'] for x in records)),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
