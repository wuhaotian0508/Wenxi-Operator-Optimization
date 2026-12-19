#!/usr/bin/env python3
"""Silence-trim validation: full command vs VAD-trimmed command (same pipeline).

Selects DatasetA positives whose trimmed duration drops below 3.072 s (one LSTM
bucket), then runs the full F210 chain on both versions and compares transcript,
presence probability and latency.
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


def norm(t: str) -> str:
    return re.sub(r"[^0-9a-zA-Z一-鿿]", "", str(t)).lower()


def edit(a: str, b: str) -> int:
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
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ids", default="")
    ap.add_argument("--beams", type=int, default=4, choices=(1, 4))
    ap.add_argument("--scratch", default="/dev/shm/trim_check")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/trim_check.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize

    def timed(fn):
        sync(); t0 = time.perf_counter(); out = fn(); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    scratch = Path(args.scratch); scratch.mkdir(parents=True, exist_ok=True)

    def trim(audio, sr, thr=0.01, pad=0.05):
        env = np.convolve(np.abs(audio), np.ones(160) / 160, mode="same")
        idx = np.where(env > thr)[0]
        if not len(idx):
            return audio
        a = max(0, idx[0] - int(pad * sr)); b = min(len(audio), idx[-1] + int(pad * sr))
        return audio[a:b]

    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        picked = []
        for sid in sorted(pos):
            row = pos[sid]
            audio, sr = sf.read(str(root / row["识别音频"]), dtype="float32")
            raw = len(audio) / sr
            if 3.072 <= raw <= 4.4:
                t = len(trim(audio, sr)) / sr
                if t < 3.072:
                    picked.append(sid)
            if len(picked) >= args.n:
                break
        ids = picked
    print("ids", ids, flush=True)

    w = pos[ids[0]]
    model._prepared_enrollment = None
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model.prepare_enrollment(root / w["唤醒音频"], "".join(w["唤醒文本"].split()))
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))

    items = []
    for sid in ids:
        row = pos[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        audio, sr = sf.read(str(recog), dtype="float32")
        trimmed = trim(audio, sr)
        tpath = scratch / f"pos{sid}_trim.wav"
        sf.write(str(tpath), trimmed, sr, subtype="PCM_16")

        model._prepared_enrollment = None
        ms_full, res_full = timed(lambda: model.infer(wake, recog, text, num_beams=args.beams))
        model._prepared_enrollment = None
        ms_trim, res_trim = timed(lambda: model.infer(wake, tpath, text, num_beams=args.beams))
        item = dict(id=sid, ref=row["识别文本"],
                    raw_s=round(len(audio) / sr, 3), trim_s=round(len(trimmed) / sr, 3),
                    full_ms=round(ms_full, 1), trim_ms=round(ms_trim, 1),
                    full_text=res_full["output"], trim_text=res_trim["output"],
                    full_p=round(float(res_full["presence_probability"]), 4),
                    trim_p=round(float(res_trim["presence_probability"]), 4),
                    full_accept=res_full["accepted"], trim_accept=res_trim["accepted"])
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    err_full = err_trim = lens = 0
    same = 0
    for i in items:
        if i["ref"] is None:
            continue
        r = norm(i["ref"])
        err_full += edit(r, norm(i["full_text"])); err_trim += edit(r, norm(i["trim_text"]))
        lens += len(r); same += int(i["full_text"] == i["trim_text"])
    summary = dict(n=len(items), same_text=same,
                   cer_full=round(err_full / lens, 4) if lens else None,
                   cer_trim=round(err_trim / lens, 4) if lens else None,
                   mean_full_ms=round(float(np.mean([i["full_ms"] for i in items])), 1),
                   mean_trim_ms=round(float(np.mean([i["trim_ms"] for i in items])), 1),
                   accept_flips=sum(1 for i in items if i["full_accept"] != i["trim_accept"]))
    out = dict(device="npu:0", scope="silence trim validation", beams=args.beams,
               lstm_manifest=args.lstm_manifest, summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
