#!/usr/bin/env python3
"""Validate 3-block separator pruning on positives and negatives.

Reports transcript CER on accepted positives and the accept/reject behaviour on
negatives, so the demo trade-off is measured rather than assumed.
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
    ap.add_argument("--pos", type=int, default=12)
    ap.add_argument("--neg", type=int, default=12)
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--beams", type=int, default=1, choices=(1, 4))
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/downsample_eval.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sep = model.dae.separator
    original = sep.forward
    factor = args.factor

    def patched(x, spk_embedding, nch=torch.tensor(1)):
        if factor <= 1 or x.shape[-1] < 2 * factor:
            return original(x, spk_embedding, nch)
        steps = x.shape[-1]
        pooled = steps - steps % factor
        x2 = F.avg_pool2d(x[..., :pooled], (1, factor))
        s2 = F.avg_pool2d(spk_embedding[..., :pooled], (1, factor))
        y2 = original(x2, s2, nch)
        return F.interpolate(y2, size=(y2.shape[-2], steps), mode="nearest")

    sep.forward = patched

    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    neg = {}
    for line in open(root / "neg.jsonl", encoding="utf-8"):
        row = json.loads(line)
        neg[int(Path(row["识别音频"]).stem.split("_")[-1])] = row
    pos_ids = sorted(pos)[:: max(1, len(pos) // args.pos)][: args.pos]
    neg_ids = sorted(neg)[:: max(1, len(neg) // args.neg)][: args.neg]

    items, errs, lens = [], 0, 0
    for kind, ids, table in (("pos", pos_ids, pos), ("neg", neg_ids, neg)):
        for sid in ids:
            row = table[sid]
            wake, recog = root / row["唤醒音频"], root / row["识别音频"]
            text = "".join(row["唤醒文本"].split())
            model._prepared_enrollment = None
            model.prepare_enrollment(wake, text)
            a, b, _, _ = model._extract(wake, recog, text)
            prob, _ = model._presence(*model._presence_scores(a, recog, b))
            accepted = bool(prob >= model.threshold)
            out = model._transcribe(b, num_beams=args.beams) if accepted else "NULL"
            item = dict(kind=kind, id=sid, dur=round(sf.info(str(recog)).duration, 2),
                        b_ms=round(model._last_extract_schedule["command_dae_seconds"] * 1000, 1),
                        p=round(float(prob), 4), accepted=accepted, text=out, ref=row["识别文本"])
            if kind == "pos" and accepted and row["识别文本"]:
                r, h = norm(row["识别文本"]), norm(out)
                errs += edit(r, h); lens += len(r)
            items.append(item)
            print(json.dumps({k: item[k] for k in ("kind", "id", "b_ms", "p", "accepted")}, ensure_ascii=False), flush=True)

    pos_acc = sum(1 for i in items if i["kind"] == "pos" and i["accepted"])
    neg_acc = sum(1 for i in items if i["kind"] == "neg" and i["accepted"])
    summary = dict(factor=args.factor, beams=args.beams, pos_n=len(pos_ids), neg_n=len(neg_ids),
                   pos_accept=pos_acc, neg_accept=neg_acc,
                   cer=round(errs / lens, 4) if lens else None,
                   mean_b_ms=round(float(np.mean([i["b_ms"] for i in items])), 1))
    out = dict(device="npu:0", scope="separator x2 downsampling validation", summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    sep.forward = original
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
