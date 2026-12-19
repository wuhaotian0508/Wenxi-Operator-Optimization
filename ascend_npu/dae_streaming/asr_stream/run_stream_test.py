#!/usr/bin/env python3
"""End-to-end check of the streamed-DAE assistant path with a simulated mic.

Feeds the command WAV in 20 ms frames (optionally at real-time pace) through the
same backend methods the assistant loop calls, then measures the post-utterance
latency and compares the transcript with the DatasetA reference.
"""
from __future__ import annotations

import argparse
import json
import re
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
        raise SystemExit(f"expected 16 kHz, got {rate}: {path}")
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def norm(t):
    return re.sub(r"[^0-9a-zA-Z一-鿿]", "", str(t)).lower()


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="0,2,5")
    ap.add_argument("--model-root", default="model")
    ap.add_argument("--realtime", action="store_true", default=True)
    ap.add_argument("--no-realtime", dest="realtime", action="store_false")
    ap.add_argument("--gap", type=float, default=0.0, help="silence after wake before the command")
    ap.add_argument("--out", default=str(ROOT / "stream_test.json"))
    args = ap.parse_args()

    from voice_assistant.backend import ResidentBackend

    backend = ResidentBackend(ROOT / args.model_root, "npu:0", "llm", full_f210=True)
    backend.warmup(str(ROOT / "examples/command.wav"))

    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    items = []
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = rows[sid]
        wake_pcm = pcm16(root / row["唤醒音频"])
        cmd_pcm = pcm16(root / row["识别音频"])
        text = "".join(row["唤醒文本"].split())

        backend.prepare_enrollment(wake_pcm, text)
        if args.gap > 0:
            time.sleep(args.gap)
        frame = 640  # 20 ms s16
        t_feed_start = time.perf_counter()
        for offset in range(0, len(cmd_pcm), frame):
            backend.push_stream(cmd_pcm[offset:offset + frame])
            if args.realtime:
                time.sleep(0.02)
        t_last = time.perf_counter()

        finish_start = time.perf_counter()
        b_path = backend.take_streamed_b()
        finish_ms = (time.perf_counter() - finish_start) * 1000

        transcribe_start = time.perf_counter()
        result = backend.transcribe(cmd_pcm, wake=False, enrollment=wake_pcm,
                                    wake_word=text, b_path=b_path)
        transcribe_ms = (time.perf_counter() - transcribe_start) * 1000
        post_ms = (time.perf_counter() - t_last) * 1000

        ref = norm(row["识别文本"])
        item = dict(id=sid, dur=round(len(cmd_pcm) / 2 / 16000, 2),
                    streamed_b=str(b_path) if b_path else None,
                    finish_ms=round(finish_ms, 1), transcribe_ms=round(transcribe_ms, 1),
                    post_ms=round(post_ms, 1), text=result, ref=row["识别文本"],
                    cer=round(edit(ref, norm(result)) / max(1, len(ref)), 4) if ref else None)
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    out = dict(device="npu:0", scope="streamed DAE assistant path", realtime=args.realtime, items=items)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
