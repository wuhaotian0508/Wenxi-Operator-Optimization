#!/usr/bin/env python3
"""Temporal downsampling of the separator (x2/x3) as a DAE speed knob.

The 6 BSNet blocks dominate the command DAE and their LSTMs run along time, so
pooling the time axis before the separator and interpolating its output back
halves/thirds the LSTM cost.  This measures the speed/accuracy trade-off on real
samples (transcript + presence), for demo-level decisions.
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
    ap.add_argument("--ids", default="0,2,5,270")
    ap.add_argument("--factors", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/dae_downsample.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    import torch.nn.functional as F
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize
    sep = model.dae.separator
    original = sep.forward
    state = {"factor": 1}

    def patched(x, spk_embedding, nch=torch.tensor(1)):
        factor = state["factor"]
        if factor <= 1 or x.shape[-1] < 2 * factor:
            return original(x, spk_embedding, nch)
        steps = x.shape[-1]
        pooled = steps - steps % factor
        x2 = F.avg_pool2d(x[..., :pooled], (1, factor))
        s2 = F.avg_pool2d(spk_embedding[..., :pooled], (1, factor))
        y2 = original(x2, s2, nch)
        y = F.interpolate(y2, size=(y2.shape[-2], steps), mode="nearest")
        return y

    sep.forward = patched

    def timed(fn):
        sync(); t0 = time.perf_counter(); out = fn(); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    ids = [int(x) for x in args.ids.split(",") if x.strip()]

    # warm (one full pass per factor)
    w = rows[ids[0]]
    for f in args.factors:
        state["factor"] = f
        model._prepared_enrollment = None
        model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))

    items = []
    for sid in ids:
        row = rows[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        entry = dict(id=sid, dur=round(sf.info(str(recog)).duration, 2), variants={})
        for f in args.factors:
            state["factor"] = f
            model._prepared_enrollment = None
            ms_prep, _ = timed(lambda: model.prepare_enrollment(wake, text))
            ms_ext, (a, b, _, _) = timed(lambda: model._extract(wake, recog, text))
            b_ms = model._last_extract_schedule["command_dae_seconds"] * 1000
            ms_pres, (red, cam, per) = timed(lambda: model._presence_scores(a, recog, b))
            prob, _ = model._presence(red, cam, per)
            ms_asr, out = timed(lambda: model._transcribe(b, num_beams=args.beams))
            entry["variants"][str(f)] = dict(
                b_ms=round(b_ms, 1), presence_ms=round(ms_pres, 1), asr_ms=round(ms_asr, 1),
                p=round(float(prob), 4), accepted=bool(prob >= model.threshold),
                text=out, ref=row["识别文本"],
                cer=round(edit(norm(row["识别文本"]), norm(out)) / max(1, len(norm(row["识别文本"]))), 4))
        items.append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "variants"}, ensure_ascii=False), flush=True)
        for f, v in entry["variants"].items():
            print("  factor", f, v["b_ms"], v["p"], v["text"], flush=True)

    out = dict(device="npu:0", scope="separator temporal downsampling", items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
