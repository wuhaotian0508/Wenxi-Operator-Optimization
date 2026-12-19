#!/usr/bin/env python3
"""Chunk-wise DAE (streaming approximation) vs full-utterance DAE.

Splits the command into 384-frame (3.072 s) pieces, runs the command DAE on each
piece independently, stitches the separated audio and decodes it.  Reports the
text/CER difference and the latency that could be hidden while the user speaks.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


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
    ap.add_argument("--ids", default="0,225,20")
    ap.add_argument("--chunk", type=float, default=3.072)
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--beams", type=int, default=1, choices=(1, 4))
    ap.add_argument("--scratch", default="/dev/shm/stream_chunk")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/stream_chunk.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize
    root = Path(args.data_root)
    scratch = Path(args.scratch); scratch.mkdir(parents=True, exist_ok=True)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}

    def b_of(wake, recog, text):
        model._prepared_enrollment = None
        _, b, _, _ = model._extract(wake, recog, text)
        return b, model._last_extract_schedule["command_dae_seconds"] * 1000

    items = []
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = pos[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        audio, sr = sf.read(str(recog), dtype="float32")
        full_b, full_ms = b_of(wake, recog, text)
        t_full = model._transcribe(full_b, num_beams=args.beams)

        step = int((args.chunk - args.overlap) * sr)
        seg_len = int(args.chunk * sr)
        pieces, bt = [], []
        start = 0
        while start < len(audio):
            end = min(len(audio), start + seg_len)
            seg = audio[start:end]
            sp = scratch / f"pos{sid}_{start}.wav"
            sf.write(str(sp), seg, sr, subtype="PCM_16")
            b, ms = b_of(wake, sp, text)
            wav, _ = sf.read(str(b), dtype="float32")
            if start > 0:
                wav = wav[int(args.overlap * sr):]  # drop the overlapped lead
            pieces.append(wav)
            bt.append(round(ms, 1))
            if end >= len(audio):
                break
            start += step
        stitched = np.concatenate(pieces)
        spath = scratch / f"pos{sid}_stitched.wav"
        sf.write(str(spath), stitched, sr, subtype="PCM_16")
        t_chunk = model._transcribe(spath, num_beams=args.beams)
        item = dict(id=sid, dur=round(len(audio) / sr, 2), chunks=len(pieces),
                    chunk_b_ms=bt, full_b_ms=round(full_ms, 1),
                    full_text=t_full, chunk_text=t_chunk, same=t_full == t_chunk,
                    ref=row["识别文本"])
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    lens = err_full = err_chunk = 0
    for i in items:
        r = norm(i["ref"])
        lens += len(r); err_full += edit(r, norm(i["full_text"])); err_chunk += edit(r, norm(i["chunk_text"]))
    summary = dict(n=len(items), same=sum(i["same"] for i in items),
                   cer_full=round(err_full / lens, 4) if lens else None,
                   cer_chunk=round(err_chunk / lens, 4) if lens else None,
                   mean_hidden_ms=round(float(np.mean([sum(i["chunk_b_ms"][:-1]) for i in items])), 1),
                   mean_last_chunk_ms=round(float(np.mean([i["chunk_b_ms"][-1] for i in items])), 1))
    out = dict(device="npu:0", scope="chunked DAE streaming approximation",
               chunk=args.chunk, overlap=args.overlap, beams=args.beams,
               lstm_manifest=args.lstm_manifest, summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
