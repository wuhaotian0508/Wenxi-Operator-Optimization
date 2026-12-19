#!/usr/bin/env python3
"""Drive the real Assistant state machine with a simulated microphone.

Feeds wake + pause + command + trailing silence as 20 ms frames through the same
Segmenter/Assistant loop used by run_assistant.py, so the core.py and
run_assistant.py hooks are exercised end to end (not just the backend methods).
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


def silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(seconds * 16000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="0,5")
    ap.add_argument("--gap", type=float, default=0.8)
    ap.add_argument("--tail", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.002)
    ap.add_argument("--wake-file", default=None, help="override the wake audio (e.g. examples/wake.wav)")
    ap.add_argument("--out", default=str(ROOT / "assistant_sim.json"))
    args = ap.parse_args()

    from voice_assistant.backend import ResidentBackend
    from voice_assistant.core import Assistant, Segmenter
    from voice_assistant.display import ConsoleDisplay

    backend = ResidentBackend(ROOT / "model", "npu:0", "llm", full_f210=True)
    backend.warmup(str(ROOT / "examples/command.wav"))

    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    items = []
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = rows[sid]
        wake_src = Path(args.wake_file) if args.wake_file else root / row["唤醒音频"]
        wake_pcm, cmd_pcm = pcm16(wake_src), pcm16(root / row["识别音频"])
        stream = wake_pcm + silence(args.gap) + cmd_pcm + silence(args.tail)

        events = []

        def event(name, **fields):
            fields.pop("pcm", None)
            events.append(dict(event=name, t=time.perf_counter(), **fields))
            if name in {"wake", "result"}:
                print(name, json.dumps({k: v for k, v in fields.items() if k in ("text", "display_text")},
                                       ensure_ascii=False), flush=True)

        assistant = Assistant(backend, ConsoleDisplay(), "你好科慕",
                              ["你好科慕", "你好科目", "hi colmo", "hey come on", "空调开的"], 0, 8, event)
        segmenter = Segmenter(args.threshold, 350, speech_detector=None)
        assistant.ready()
        last_state = assistant.state
        frame = 640
        t_voice_end = None
        for offset in range(0, len(stream), frame):
            chunk = stream[offset:offset + frame]
            now = time.monotonic()
            assistant.tick(now)
            if assistant.state != last_state:
                segmenter.reset()
                last_state = assistant.state
            segmenter.silence_ms = 700 if assistant.state == "command" else 350
            utterance = segmenter.feed(chunk, now)
            if assistant.state == "command" and utterance is None:
                backend.push_stream(chunk)
                if not any(e["event"] == "recording_started" for e in events[-3:]):
                    pass
            if utterance is not None:
                print("UTT", assistant.state, round(len(utterance.pcm)/32000, 2), flush=True)
                if assistant.state == "command":
                    t_voice_end = now
                assistant.accept(utterance)
            time.sleep(0.02)
            if any(e["event"] == "result" for e in events):
                break

        result = next((e for e in events if e["event"] == "result"), None)
        item = dict(id=sid, dur=round(len(cmd_pcm) / 2 / 16000, 2),
                    text=result.get("text") if result else None,
                    ref=row["识别文本"],
                    result_ms=round((result["t"] - t_voice_end) * 1000, 1) if result and t_voice_end else None,
                    events=[{k: v for k, v in e.items() if k != "t"} for e in events])
        items.append(item)
        print(json.dumps({k: item[k] for k in ("id", "dur", "text", "result_ms")}, ensure_ascii=False), flush=True)

    Path(args.out).write_text(json.dumps(dict(scope="assistant state machine + streamed DAE", items=items),
                                         ensure_ascii=False, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
