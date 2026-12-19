#!/usr/bin/env python3
"""Where does the command DAE double? Sweep command length around the 384-step OM bucket.

DAE `_extract` cost is quantized by the temporal LSTM OM (batch 32, steps 384,
STFT hop 128 @16 kHz -> 3.072 s per bucket).  This script times the command pass
(B) for prefixes of a few real DatasetA commands around that boundary, and checks
whether silence trimming can pull a sample into the cheaper bucket without
changing the recognized text.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="0,1,3")
    ap.add_argument("--cuts", type=float, nargs="+", default=[3.0, 3.07, 3.2, 3.6])
    ap.add_argument("--scratch", default="/dev/shm/dae_boundary")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/dae_boundary.json")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest))
    sync = model.accelerator.synchronize

    def timed(fn, *a, **kw):
        sync(); t0 = time.perf_counter(); out = fn(*a, **kw); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    items = []
    for sid in [int(x) for x in args.ids.split(",")]:
        row = rows[sid]
        wake = root / row["唤醒音频"]
        command = root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        audio, sr = sf.read(str(command), dtype="float32")
        full_s = len(audio) / sr
        entry = dict(id=sid, full_seconds=round(full_s, 3), cuts=[])
        for cut in args.cuts:
            n = int(cut * sr)
            piece = audio[:n] if n < len(audio) else audio
            path = scratch / f"pos{sid}_{cut:.2f}.wav"
            sf.write(str(path), piece, sr, subtype="PCM_16")
            model._prepared_enrollment = None
            ms, _ = timed(model._extract, wake, path, text)
            entry["cuts"].append(dict(cut=round(len(piece) / sr, 3),
                                      b_ms=round(model._last_extract_schedule["command_dae_seconds"] * 1000, 1),
                                      extract_ms=round(ms, 1)))
        # silence trim (10 ms RMS gate, 50 ms pad) -> does it drop below 3.072 s?
        env = np.convolve(np.abs(audio), np.ones(160) / 160, mode="same")
        idx = np.where(env > 0.01)[0]
        if len(idx):
            a = max(0, idx[0] - int(0.05 * sr)); b = min(len(audio), idx[-1] + int(0.05 * sr))
            trimmed = audio[a:b]
            tpath = scratch / f"pos{sid}_trim.wav"
            sf.write(str(tpath), trimmed, sr, subtype="PCM_16")
            entry["trim_seconds"] = round(len(trimmed) / sr, 3)
            ms0, res0 = timed(model.infer, wake, command, text)
            ms1, res1 = timed(model.infer, wake, tpath, text)
            entry["trim_check"] = dict(
                full_infer_ms=round(ms0, 1), trim_infer_ms=round(ms1, 1),
                full_text=res0["output"], trim_text=res1["output"],
                same_text=res0["output"] == res1["output"],
                full_p=round(float(res0["presence_probability"]), 4),
                trim_p=round(float(res1["presence_probability"]), 4))
        items.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(items=items), ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
