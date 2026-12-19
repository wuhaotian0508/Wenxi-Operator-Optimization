"""Same-process comparison against original Nano inference paths, with 310B compatibility retained."""
import json
import statistics
from infer_torch_npu import NanoNpuRecognizer,ROOT,SHARED

def main():
    import torch
    import torch_npu
    from tsasr_f210.npu_ops import NpuLinear
    from fused_runtime import load_fused_library,fusion_candidates,apply_fusion
    from om_encoder import HybridOmEncoder
    rec=NanoNpuRecognizer(prepack_encoder=False,fused_rms=False)
    load_fused_library()
    fusion=fusion_candidates(rec.nano.llm)
    native_encoder=rec.nano.audio_encoder
    om_encoder=HybridOmEncoder(native_encoder,ROOT/'encoder_64.om')
    ctc=rec.nano.ctc_decoder
    weights=[]
    for name,module in rec.nano.named_modules():
        if isinstance(module,NpuLinear) and (name.startswith('llm.') or name.startswith('audio_encoder.')):
            raw=torch.nn.Parameter(torch_npu.npu_format_cast(module.weight.detach(),2),requires_grad=False)
            nz=torch.nn.Parameter(torch_npu.npu_format_cast(raw.detach(),29),requires_grad=False)
            weights.append((name,module,raw,nz))
    modes=['nano_with_timestamps','nano_qwen','nano_nz_layout','optimized']
    records=[];refs={}
    try:
        with torch.inference_mode(),torch.autocast('npu',dtype=torch.float16):
            for audio in [SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav']:
                for iteration in range(4):
                    for mode in modes[iteration%4:]+modes[:iteration%4]:
                        for name,module,raw,nz in weights:
                            use=mode=='optimized' or (mode=='nano_nz_layout' and name.startswith('llm.'))
                            module.weight=nz if use else raw
                        apply_fusion(fusion,rms=mode=='optimized',silu=False)
                        rec.nano.audio_encoder=om_encoder if mode=='optimized' else native_encoder
                        rec.nano.ctc_decoder=ctc if mode=='nano_with_timestamps' else None
                        torch.manual_seed(20260904)
                        try:
                            if mode=='optimized':
                                row=rec.transcribe(audio)
                            else:
                                import time
                                torch.npu.synchronize();start=time.perf_counter()
                                result=rec.wrapper.generate(input=str(audio),device='npu:0',llm_dtype='fp16',
                                    max_length=64,llm_kwargs={'do_sample':False,'num_beams':1,'use_cache':True})
                                torch.npu.synchronize()
                                row=dict(seconds=time.perf_counter()-start,text=str(result[0]['text']),
                                    timestamps='timestamps' in result[0])
                            if mode=='nano_qwen' and str(audio) not in refs:refs[str(audio)]=row['text']
                            row.update(audio=str(audio),mode=mode,iteration=iteration,warmup=iteration==0)
                            row['matches_reference']=row['text']==refs.get(str(audio),row['text'])
                        except Exception as e:
                            row=dict(audio=str(audio),mode=mode,iteration=iteration,warmup=iteration==0,error=str(e))
                        print(json.dumps(row,ensure_ascii=False),flush=True);records.append(row)
                        (ROOT/'original_nano_comparison.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
        summary={}
        for audio in dict.fromkeys(r['audio'] for r in records):
            summary[audio]={}
            for mode in modes:
                rows=[r for r in records if r['audio']==audio and r['mode']==mode and not r['warmup']]
                values=[r['seconds'] for r in rows if 'seconds' in r]
                summary[audio][mode]=dict(seconds=statistics.median(values) if values else None,
                    successful_runs=len(values),text_matches=all(r.get('matches_reference',False) for r in rows))
        (ROOT/'original_nano_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    finally:
        rec.nano.audio_encoder=native_encoder
        rec.nano.ctc_decoder=ctc
        om_encoder.close()

if __name__=='__main__':main()
