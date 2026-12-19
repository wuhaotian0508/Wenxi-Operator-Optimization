#!/usr/bin/env python3
"""Presence on stitched (streaming) B vs full B.

The chunked pipeline separates each 3 s piece and stitches the result; presence
scores that stitched waveform.  This checks whether the calibrated presence
probability/decision changes versus the full-utterance B.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="0,225,270,180,2131,2536,2851")
    ap.add_argument("--stitched-dir", default="/dev/shm/stream_chunk")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/presence_stitched.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    sdir = Path(args.stitched_dir)

    items = []
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = pos[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        stitched = sdir / f"pos{sid}_stitched.wav"
        if not stitched.is_file():
            print("missing", sid, flush=True)
            continue
        model._prepared_enrollment = None
        model.prepare_enrollment(wake, text)
        a, b, _, _ = model._extract(wake, recog, text)
        p_full, _ = model._presence(*model._presence_scores(a, recog, b))
        p_stitch, _ = model._presence(*model._presence_scores(a, recog, stitched))
        item = dict(id=sid, dur=round(sf.info(str(recog)).duration, 2),
                    p_full=round(float(p_full), 5), p_stitched=round(float(p_stitch), 5),
                    accept_full=bool(p_full >= model.threshold),
                    accept_stitched=bool(p_stitch >= model.threshold),
                    flip=bool((p_full >= model.threshold) != (p_stitch >= model.threshold)))
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    summary = dict(n=len(items), flips=sum(i["flip"] for i in items),
                   max_abs_diff=round(max(abs(i["p_full"] - i["p_stitched"]) for i in items), 5) if items else None)
    out = dict(device="npu:0", scope="presence on stitched vs full B",
               lstm_manifest=args.lstm_manifest, summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
