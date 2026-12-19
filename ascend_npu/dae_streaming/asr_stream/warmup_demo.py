#!/usr/bin/env python3
"""Warm the demo paths so the first real utterance does not trigger GE compile.

Runs the full F210 chain (prefetch -> DAE -> presence -> ASR) on a handful of
DatasetA phrases with the current TSASR_DAE_DOWNSAMPLE / streaming settings.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def pcm16(path: Path) -> bytes:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != 16000:
        import math
        from scipy.signal import resample_poly
        g = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // g, rate // g)
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="0,2,5,270,180,2131")
    args = ap.parse_args()

    from voice_assistant.backend import ResidentBackend

    t0 = time.perf_counter()
    backend = ResidentBackend(ROOT / "model", "npu:0", "llm", full_f210=True)
    backend.warmup(str(ROOT / "examples/command.wav"))
    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = rows[sid]
        wake, cmd = pcm16(root / row["唤醒音频"]), pcm16(root / row["识别音频"])
        backend.prepare_enrollment(wake, "".join(row["唤醒文本"].split()))
        # streaming path (if enabled) first, then the exact path
        for offset in range(0, len(cmd), 640):
            backend.push_stream(cmd[offset:offset + 640])
        b = backend.take_streamed_b()
        backend.transcribe(cmd, wake=False, enrollment=wake,
                           wake_word="".join(row["唤醒文本"].split()), b_path=b)
        backend.transcribe(cmd, wake=False, enrollment=wake,
                           wake_word="".join(row["唤醒文本"].split()), b_path=None)
        print("warmed", sid, flush=True)
    print(f"warmup done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
