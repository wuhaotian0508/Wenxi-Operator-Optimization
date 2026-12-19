#!/usr/bin/env python3
import sys, json
from pathlib import Path
import numpy as np, soundfile as sf
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src'))
from voice_assistant.backend import ResidentBackend
def pcm16(p):
    a, sr = sf.read(str(p), dtype='float32', always_2d=True); a = a.mean(axis=1)
    return (np.clip(a, -1, 1)*32767).astype('<i2').tobytes()
b = ResidentBackend(ROOT/'model', 'npu:0', 'llm', full_f210=True)
root = Path('/dev/shm/dsA_liu/datasetA')
rows = {int(json.loads(l)['id']): json.loads(l) for l in open(root/'pos.jsonl')}
for sid in (0, 5):
    r = rows[sid]
    print(sid, 'wake_text=', repr(b.transcribe(pcm16(root/r['唤醒音频']), wake=True)), 'expected=', r['唤醒文本'], flush=True)
