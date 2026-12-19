"""Stage 1 layout sweep and stage 2 profiling on the existing NPU recognizer."""
import argparse
import json
from pathlib import Path
import statistics
import time

from infer_torch_npu import NanoNpuRecognizer, ROOT, SHARED


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--runs', type=int, default=3)
    a = p.parse_args()
    import torch
    import torch_npu
    from tsasr_f210.npu_ops import NpuLinear
    recognizer = NanoNpuRecognizer(prepack_encoder=False,fused_rms=False)
    layouts = []
    for name, module in recognizer.nano.named_modules():
        if isinstance(module, NpuLinear) and not name.startswith('llm.') and not name.startswith('ctc'):
            original = module.weight
            packed = torch.nn.Parameter(torch_npu.npu_format_cast(original.detach(),29),requires_grad=False)
            layouts.append((name,module,original,packed))
    print('Layout candidates:', [name for name, *_ in layouts], flush=True)
    records = []
    refs = {}
    audios = [SHARED/'examples/command.wav',SHARED/'examples/wake.wav',SHARED/'output/assistant/validation_zh_6s.wav']
    modes = ['qwen_only','encoder','adaptor','encoder_adaptor']
    with torch.inference_mode():
        for audio in audios:
            for iteration in range(a.runs+1):
                order = modes[iteration%4:]+modes[:iteration%4]
                for mode in order:
                    for name,module,original,packed in layouts:
                        use = ('encoder' in mode and name.startswith('audio_encoder.')) or ('adaptor' in mode and name.startswith('audio_adaptor.'))
                        module.weight = packed if use else original
                    torch.manual_seed(20260904)
                    row = recognizer.transcribe(audio)
                    if str(audio) not in refs:
                        refs[str(audio)] = row['ids']
                    row.update(mode=mode, audio=str(audio), iteration=iteration, warmup=iteration==0,
                               matches_reference=row['ids']==refs[str(audio)])
                    records.append(row)
                    (ROOT/'stage1_layout.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
                    print(json.dumps(row,ensure_ascii=False),flush=True)
    # Compare the affected preparation stage; reject end-to-end regressions.
    summary = {}
    for mode in modes:
        summary[mode] = {}
        for audio in audios:
            rows=[x for x in records if x['mode']==mode and x['audio']==str(audio) and not x['warmup']]
            summary[mode][str(audio)] = dict(seconds=statistics.median(x['seconds'] for x in rows),
                prepare_seconds=statistics.median(x['prepare_seconds'] for x in rows),
                correct=all(x['matches_reference'] for x in rows))
    selected='qwen_only'
    for mode in modes[1:]:
        if all(summary[mode][str(audio)]['correct'] and
               summary[mode][str(audio)]['prepare_seconds'] < summary[selected][str(audio)]['prepare_seconds']*0.97 and
               summary[mode][str(audio)]['seconds'] <= summary['qwen_only'][str(audio)]['seconds']*1.03 for audio in audios):
            selected=mode
    (ROOT/'stage1_summary.json').write_text(json.dumps(dict(selected=selected,summary=summary),ensure_ascii=False,indent=2))
    print('Selected',selected,flush=True)
    for name,module,original,packed in layouts:
        use=('encoder' in selected and name.startswith('audio_encoder.')) or ('adaptor' in selected and name.startswith('audio_adaptor.'))
        module.weight=packed if use else original
    # Intrusive stage measurement: explicitly reported separately from latency sweep.
    stages=[]
    handles=[]
    starts={}
    for name,module in [('encoder',recognizer.nano.audio_encoder),('adaptor',recognizer.nano.audio_adaptor)]:
        def pre(m,args,label=name):
            torch.npu.synchronize(); starts[label]=time.perf_counter()
        def post(m,args,result,label=name):
            torch.npu.synchronize(); stages.append(dict(stage=label,seconds=time.perf_counter()-starts[label]))
        handles.extend([module.register_forward_pre_hook(pre),module.register_forward_hook(post)])
    recognizer.engine.profile_steps=[]
    for audio in audios:
        stages.append(dict(audio=str(audio)))
        recognizer.transcribe(audio)
    for h in handles: h.remove()
    (ROOT/'stage2_modules.json').write_text(json.dumps(dict(modules=stages,decoder_steps=recognizer.engine.profile_steps),indent=2))
    recognizer.engine.profile_steps=None
    try:
        from torch_npu.profiler import profile,ProfilerActivity,tensorboard_trace_handler
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.NPU],record_shapes=True,
                     on_trace_ready=tensorboard_trace_handler(str(ROOT/'npu_profile'))) as prof:
            recognizer.transcribe(audios[0])
        (ROOT/'stage2_profiler.txt').write_text('NPU kernel timeline and operator details exported under npu_profile/.\n')
    except Exception as e:
        (ROOT/'stage2_profiler_error.txt').write_text(repr(e))

if __name__=='__main__': main()
