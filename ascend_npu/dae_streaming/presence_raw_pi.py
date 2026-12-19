#!/usr/bin/env python3
"""Presence with the raw wake audio instead of the separated enrollment A (board).

If decisions hold, the enrollment DAE output A is not needed for the presence
references, freeing NPU time while the user speaks.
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
    ap.add_argument("--pos", type=int, default=12)
    ap.add_argument("--neg", type=int, default=12)
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/presence_raw.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    root = Path(args.data_root)
    pos_rows = {}
    for line in open(root / "pos.jsonl", encoding="utf-8"):
        row = json.loads(line)
        pos_rows[int(row["id"])] = row
    neg_rows = {}
    for line in open(root / "neg.jsonl", encoding="utf-8"):
        row = json.loads(line)
        neg_rows[int(Path(row["识别音频"]).stem.split("_")[-1])] = row
    pos_ids = sorted(pos_rows)[: args.pos]
    neg_ids = sorted(neg_rows)[: args.neg]

    items = []
    for kind, ids, table in (("pos", pos_ids, pos_rows), ("neg", neg_ids, neg_rows)):
        for sid in ids:
            row = table[sid]
            wake, recog = root / row["唤醒音频"], root / row["识别音频"]
            text = "".join(row["唤醒文本"].split())
            model._prepared_enrollment = None
            model.prepare_enrollment(wake, text)
            a, b, _, _ = model._extract(wake, recog, text)
            p_a, _ = model._presence(*model._presence_scores(a, recog, b))
            model._active_enrollment_references = None
            p_raw, _ = model._presence(*model._presence_scores(wake, recog, b))
            item = dict(kind=kind, id=sid, dur=round(sf.info(str(recog)).duration, 2),
                        p_a=round(float(p_a), 4), p_raw=round(float(p_raw), 4),
                        accept_a=bool(p_a >= model.threshold),
                        accept_raw=bool(p_raw >= model.threshold),
                        flip=bool((p_a >= model.threshold) != (p_raw >= model.threshold)))
            items.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)

    summary = dict(n=len(items),
                   pos_accept_a=sum(1 for i in items if i["kind"] == "pos" and i["accept_a"]),
                   pos_accept_raw=sum(1 for i in items if i["kind"] == "pos" and i["accept_raw"]),
                   neg_accept_a=sum(1 for i in items if i["kind"] == "neg" and i["accept_a"]),
                   neg_accept_raw=sum(1 for i in items if i["kind"] == "neg" and i["accept_raw"]),
                   flips=sum(i["flip"] for i in items),
                   max_abs_diff=round(max(abs(i["p_a"] - i["p_raw"]) for i in items), 4))
    out = dict(device="npu:0", scope="presence with raw wake vs A", lstm_manifest=args.lstm_manifest,
               summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
