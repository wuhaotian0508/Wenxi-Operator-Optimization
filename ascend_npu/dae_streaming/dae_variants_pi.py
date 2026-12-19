#!/usr/bin/env python3
"""One-process sweep of aggressive DAE variants.

  base      factor 1 (reference)
  f2n       separator time avg-pool x2, nearest upsample
  f2l       x2 pooling, linear upsample
  f3n       x3 pooling, nearest
  band0     bypass the band-comm LSTM (zero output)

Reports B time, presence probability and transcript for each sample/variant.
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
    ap.add_argument("--variants", nargs="+", default=["base", "f2n", "f2l", "f3n", "band0", "bandpool2"])
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/dae_variants.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    import torch.nn.functional as F
    from tsasr_f210 import F210ModelPaths, F210TSASR
    import tsasr_f210.om_lstm as om

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize
    sep = model.dae.separator
    original_sep = sep.forward
    state = {"factor": 1, "mode": "nearest", "band0": False, "bandpool": False}

    def patched_sep(x, spk_embedding, nch=torch.tensor(1)):
        factor, mode = state["factor"], state["mode"]
        if factor <= 1 or x.shape[-1] < 2 * factor:
            return original_sep(x, spk_embedding, nch)
        steps = x.shape[-1]
        pooled = steps - steps % factor
        x2 = F.avg_pool2d(x[..., :pooled], (1, factor))
        s2 = F.avg_pool2d(spk_embedding[..., :pooled], (1, factor))
        y2 = original_sep(x2, s2, nch)
        mode = "bilinear" if mode == "linear" else mode
        return F.interpolate(y2, size=(y2.shape[-2], steps), mode=mode)

    sep.forward = patched_sep

    original_lstm = om.OmLSTM.forward

    def patched_lstm(self, value, hx=None):
        if state["bandpool"] and self.role == "band" and value.shape[0] >= 8:
            total = value.shape[0]
            padded = torch.cat([value, value[-1:]], 0) if total % 2 else value
            x2 = padded.reshape(padded.shape[0] // 2, 2, *value.shape[1:]).mean(1)
            out, st = original_lstm(self, x2, hx)
            out = out.repeat_interleave(2, dim=0)[:total]
            return out, st
        if state["band0"] and self.role == "band":
            out = torch.zeros(value.shape[0], value.shape[1], 512,
                              device=value.device, dtype=value.dtype)
            hidden = torch.zeros(2, value.shape[0], 256, device=value.device, dtype=value.dtype)
            cell = torch.zeros_like(hidden)
            return out, (hidden, cell)
        return original_lstm(self, value, hx)

    om.OmLSTM.forward = patched_lstm

    def apply(variant):
        state.update(factor=1, mode="nearest", band0=False, bandpool=False)
        if variant == "f2n":
            state.update(factor=2, mode="nearest")
        elif variant == "f2l":
            state.update(factor=2, mode="linear")
        elif variant == "f3n":
            state.update(factor=3, mode="nearest")
        elif variant == "band0":
            state.update(band0=True)
        elif variant == "bandpool2":
            state.update(bandpool=True)
        elif variant != "base":
            raise SystemExit(f"unknown variant {variant}")

    def timed(fn):
        sync(); t0 = time.perf_counter(); out = fn(); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    ids = [int(x) for x in args.ids.split(",") if x.strip()]

    w = rows[ids[0]]
    for v in args.variants:
        apply(v)
        model._prepared_enrollment = None
        model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))

    items = []
    for sid in ids:
        row = rows[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        entry = dict(id=sid, dur=round(sf.info(str(recog)).duration, 2), variants={})
        for v in args.variants:
            apply(v)
            model._prepared_enrollment = None
            _, _ = timed(lambda: model.prepare_enrollment(wake, text))
            _, (a, b, _, _) = timed(lambda: model._extract(wake, recog, text))
            b_ms = model._last_extract_schedule["command_dae_seconds"] * 1000
            _, (red, cam, per) = timed(lambda: model._presence_scores(a, recog, b))
            prob, _ = model._presence(red, cam, per)
            _, out = timed(lambda: model._transcribe(b, num_beams=args.beams))
            entry["variants"][v] = dict(
                b_ms=round(b_ms, 1), p=round(float(prob), 4),
                accepted=bool(prob >= model.threshold), text=out,
                cer=round(edit(norm(row["识别文本"]), norm(out)) / max(1, len(norm(row["识别文本"]))), 4))
        items.append(entry)
        summary = " ".join(f"{v}:{x['b_ms']:.0f}ms/p{x['p']:.3f}/cer{x['cer']}" for v, x in entry["variants"].items())
        print(f"id {sid} dur {entry['dur']} | {summary}", flush=True)

    out = dict(device="npu:0", scope="aggressive DAE variants", items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
