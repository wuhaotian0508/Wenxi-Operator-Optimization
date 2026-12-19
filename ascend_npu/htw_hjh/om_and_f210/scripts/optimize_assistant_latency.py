#!/usr/bin/env python3
"""Benchmark equivalent Qwen projection packing, then reuse the winner as service."""
import gc
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from voice_assistant.backend import ResidentBackend


def main():
    import numpy as np
    import soundfile as sf
    import soxr
    paths = ['examples/command.wav', 'examples/wake.wav', 'output/assistant/validation_zh_6s.wav']
    cases = []
    for path in paths:
        audio, rate = sf.read(path, dtype='float32', always_2d=True)
        audio = audio.mean(1)[:int(rate*6)]
        if rate != 16000: audio = soxr.resample(audio, rate, 16000)
        cases.append((path, (np.clip(audio,-1,1)*32767).astype('<i2').tobytes()))
    backend = ResidentBackend('model')
    backend.warmup('examples/command.wav')
    reports = {}

    def measure(name):
        rows = []
        for index, (path, pcm) in enumerate(cases):
            seconds, texts = [], []
            for _ in range(3 if index == 0 else 1):
                backend.accelerator.synchronize()
                started = time.perf_counter()
                text = backend.transcribe(pcm)
                backend.accelerator.synchronize()
                seconds.append(time.perf_counter()-started)
                texts.append(text)
                print(json.dumps(dict(variant=name, audio=path, seconds=seconds[-1], text=text), ensure_ascii=False), flush=True)
            rows.append(dict(audio=path, seconds=seconds, mean_seconds=float(np.mean(seconds)), texts=texts))
        reports[name] = rows

    measure('original')
    from tsasr_f210.npu_ops import fuse_qwen
    layers = backend.model.llm.model.layers
    originals = [(layer.self_attn, layer.mlp) for layer in layers]
    fuse_qwen(backend.model)
    backend.transcribe(cases[0][1])  # excluded packing warmup
    measure('packed')
    equivalent = all(set(before['texts']) == set(after['texts'])
                     for before, after in zip(reports['original'], reports['packed']))
    original = reports['original'][0]['mean_seconds']
    packed = reports['packed'][0]['mean_seconds']
    use_packed = equivalent and packed < original*.97
    if not use_packed:
        for layer, (attention, mlp) in zip(layers, originals):
            layer.self_attn, layer.mlp = attention, mlp
    del originals
    gc.collect()
    backend.accelerator.empty_cache()
    report = dict(routes=reports, identical_texts=equivalent, selected='packed' if use_packed else 'original',
                  command_speedup=original/packed, neural_backend='Ascend NPU FP16',
                  validation='Same greedy decoder and checkpoint; exact text comparison on three local clips, not an accuracy evaluation')
    Path('output/assistant/latency_optimization.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    # Reuse the loaded/warmed model; do not pay startup cost a second time.
    import run_assistant
    sys.argv = ['run_assistant.py', '--audio-device', 'usb', '--wake-word', '你好科慕',
                '--threshold', '0.003', '--command-timeout', '0', '--command-silence-ms', '700']
    run_assistant.main(backend_instance=backend, skip_warmup=True)


if __name__ == '__main__': main()
