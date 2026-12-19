#!/usr/bin/env python3
"""Can the command DAE be processed while audio is still arriving?

Compares the separated command B computed from a prefix (as if streamed) with
the first seconds of the full-utterance B.  High correlation would mean the
full-sequence backward pass only has a local effect, i.e. chunk-wise streaming
is viable; low correlation means the bidirectional context really matters.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="0,20")
    ap.add_argument("--prefixes", type=float, nargs="+", default=[2.0, 3.0])
    ap.add_argument("--scratch", default="/dev/shm/stream_check")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/stream_prefix.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest))
    root = Path(args.data_root)
    scratch = Path(args.scratch); scratch.mkdir(parents=True, exist_ok=True)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}

    def b_of(wake, recog, text):
        model._prepared_enrollment = None
        _, b, _, _ = model._extract(wake, recog, text)
        return sf.read(str(b), dtype="float32")[0], model._last_extract_schedule["command_dae_seconds"] * 1000

    items = []
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = pos[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        full, full_ms = b_of(wake, recog, text)
        audio, sr = sf.read(str(recog), dtype="float32")
        item = dict(id=sid, dur=round(len(audio) / sr, 2), full_ms=round(full_ms, 1), prefixes={})
        for p in args.prefixes:
            n = min(len(audio), int(p * sr))
            ppath = scratch / f"pos{sid}_prefix_{p}.wav"
            sf.write(str(ppath), audio[:n], sr, subtype="PCM_16")
            pref, pref_ms = b_of(wake, ppath, text)
            m = min(len(pref), len(full), n)
            x, y = full[:m], pref[:m]
            item["prefixes"][str(p)] = dict(
                prefix_ms=round(pref_ms, 1),
                corr=round(float(np.corrcoef(x, y)[0, 1]), 5),
                maxerr=round(float(np.abs(x - y).max()), 4),
                rel_rms=round(float(np.sqrt(((x - y) ** 2).mean()) / max(1e-9, np.sqrt((x ** 2).mean()))), 4))
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    out = dict(device="npu:0", scope="prefix DAE vs full DAE", lstm_manifest=args.lstm_manifest, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
