#!/usr/bin/env python3
"""Presence window cap on negative samples: any false accept introduced?

Same truncation test as presence_cap_pi.py, but on DatasetA negatives, where the
deployment decision should stay NULL (p < 0.59).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ids", default="", help="explicit neg cmd ids (e.g. 1000,1001)")
    ap.add_argument("--caps", type=float, nargs="+", default=[2.0, 3.0, 4.0, 6.0])
    ap.add_argument("--scratch", default="/dev/shm/presence_cap_neg")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/presence_cap_neg.json")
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
    neg = {}
    for line in open(root / "neg.jsonl", encoding="utf-8"):
        row = json.loads(line)
        neg[int(Path(row["识别音频"]).stem.split("_")[-1])] = row
    all_ids = sorted(neg)
    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip() and int(x) in neg]
    else:
        step = max(1, len(all_ids) // max(1, args.n))
        ids = all_ids[::step][: args.n]
    scratch = Path(args.scratch); scratch.mkdir(parents=True, exist_ok=True)

    w = neg[ids[0]]
    model._prepared_enrollment = None
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model.prepare_enrollment(root / w["唤醒音频"], "".join(w["唤醒文本"].split()))
    a, b, _, _ = model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model._presence_scores(a, root / w["识别音频"], b)

    items = []
    for sid in ids:
        row = neg[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        model._prepared_enrollment = None
        model.prepare_enrollment(wake, text)
        _, (a, b, _, _) = timed(lambda: model._extract(wake, recog, text))
        ms_full, (red, cam, per) = timed(lambda: model._presence_scores(a, recog, b))
        p_full, _ = model._presence(red, cam, per)
        item = dict(id=sid, dur_cmd=round(sf.info(str(recog)).duration, 2),
                    full_ms=round(ms_full, 1), full_prob=round(float(p_full), 5),
                    full_accept=bool(p_full >= model.threshold), caps={})
        for cap in args.caps:
            cmd_a, sr = sf.read(str(recog), dtype="float32")
            cmd_t = scratch / f"neg{sid}_cmd_{cap}.wav"
            sf.write(str(cmd_t), cmd_a[: int(cap * sr)], sr, subtype="PCM_16")
            b_a, sr_b = sf.read(str(b), dtype="float32")
            b_t = scratch / f"neg{sid}_B_{cap}.wav"
            sf.write(str(b_t), b_a[: int(cap * sr_b)], sr_b, subtype="PCM_16")
            ms, (red2, cam2, per2) = timed(lambda: model._presence_scores(a, cmd_t, b_t))
            p, _ = model._presence(red2, cam2, per2)
            item["caps"][str(cap)] = dict(ms=round(ms, 1), prob=round(float(p), 5),
                                          accept=bool(p >= model.threshold))
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    summary = {"n": len(items), "full_accepts": int(sum(i["full_accept"] for i in items))}
    for cap in args.caps:
        flips = [i["id"] for i in items if i["caps"][str(cap)]["accept"] != i["full_accept"]]
        false_accepts = [i["id"] for i in items if i["caps"][str(cap)]["accept"] and not i["full_accept"]]
        summary[str(cap)] = dict(mean_ms=round(float(sum(i["caps"][str(cap)]["ms"] for i in items) / len(items)), 1),
                                 flips=len(flips), flip_ids=flips,
                                 false_accepts=len(false_accepts),
                                 max_prob_diff=round(max(abs(i["caps"][str(cap)]["prob"] - i["full_prob"]) for i in items), 5))
    out = dict(device="npu:0", scope="presence window cap on negatives",
               lstm_manifest=args.lstm_manifest, summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
