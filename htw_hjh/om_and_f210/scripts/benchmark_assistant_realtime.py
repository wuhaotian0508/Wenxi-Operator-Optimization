#!/usr/bin/env python3
"""Validate CTC realtime command mode and hand the resident model to the assistant."""
import json
from pathlib import Path
import sys
import time
import unicodedata
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKC',text).casefold() if c.isalnum())


def main():
    import numpy as np
    import soundfile as sf
    import soxr
    from voice_assistant.backend import ResidentBackend
    cases=[]
    for path in ['examples/command.wav','examples/wake.wav','output/assistant/validation_zh_6s.wav']:
        audio, rate=sf.read(path,dtype='float32',always_2d=True)
        audio=audio.mean(1)
        duration=len(audio)/rate
        if rate!=16000: audio=soxr.resample(audio,rate,16000)
        cases.append((path,(np.clip(audio,-1,1)*32767).astype('<i2').tobytes(),duration))
    backend=ResidentBackend('model')
    backend.warmup('examples/command.wav')
    routes={}
    for decoder in ['llm','ctc']:
        backend.command_decoder=decoder
        backend.transcribe(cases[0][1])  # exclude mode-specific warmup
        results=[]
        for path, pcm, duration in cases:
            times, texts=[],[]
            for _ in range(5 if decoder=='ctc' else (3 if path == cases[0][0] else 1)):
                backend.accelerator.synchronize()
                start=time.perf_counter()
                text=backend.transcribe(pcm)
                backend.accelerator.synchronize()
                elapsed=time.perf_counter()-start
                times.append(elapsed);texts.append(text)
                print(json.dumps(dict(decoder=decoder,audio=path,seconds=elapsed,text=text),ensure_ascii=False),flush=True)
            results.append(dict(audio=path,audio_seconds=duration,seconds=times,mean_seconds=float(np.mean(times)),
                                rtf=float(np.mean(times))/duration,texts=texts))
        routes[decoder]=results
    command=routes['ctc'][0]
    passed=all(normalized(t)=='打开客厅的空调' for t in command['texts']) and command['rtf']<1
    selected='ctc' if passed else 'llm'
    backend.command_decoder=selected
    report=dict(routes=routes,selected=selected,short_command_passed=passed,
                inference_speedup=routes['llm'][0]['mean_seconds']/command['mean_seconds'],
                note='CTC is a different decoding branch of the same checkpoint; not a guarantee of Qwen-equivalent accuracy or punctuation')
    Path('output/assistant/realtime_benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    config_path=Path('output/assistant/runtime.json')
    config=json.loads(config_path.read_text())
    config['command_decoder']=selected
    config_path.write_text(json.dumps(config,ensure_ascii=False))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    import run_assistant
    sys.argv=['run_assistant.py','--audio-device','usb','--wake-word','你好科慕',
              '--threshold','0.003','--command-timeout','0','--command-silence-ms','700',
              '--command-decoder',selected]
    run_assistant.main(backend_instance=backend,skip_warmup=True)


if __name__=='__main__': main()
