#!/usr/bin/env python3
"""Overlap presence scoring with Nano ASR (both only need B).

Serial deployment: presence (~2 s) then ASR (~3.4 s).  This script compares
  A. serial      presence -> ASR
  B. overlap     presence on its own NPU stream in a thread, ASR on the main stream
  C. asr_first   ASR -> presence (same total, shows ordering only)
and checks that the presence probability and transcript do not change.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="0,2,4,5")
    ap.add_argument("--beams", type=int, default=1, choices=(1, 4))
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/e2e_overlap.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize

    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    samples = [pos[i] for i in [int(x) for x in args.ids.split(",") if x.strip()]]

    # warm
    w = samples[0]
    model._prepared_enrollment = None
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model.prepare_enrollment(root / w["唤醒音频"], "".join(w["唤醒文本"].split()))
    a, b, _, _ = model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model._presence_scores(a, root / w["识别音频"], b)
    model._transcribe(b, num_beams=args.beams)

    def t(fn):
        sync(); t0 = time.perf_counter(); out = fn(); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    items = []
    for row in samples:
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        dur = sf.info(str(recog)).duration
        model._prepared_enrollment = None
        ms_prepare, _ = t(lambda: model.prepare_enrollment(wake, text))
        _, (a, b, _, _) = t(lambda: model._extract(wake, recog, text))
        b_ms = model._last_extract_schedule["command_dae_seconds"] * 1000

        # A: serial
        ms_p, (red, cam, per) = t(lambda: model._presence_scores(a, recog, b))
        prob, _ = model._presence(red, cam, per)
        ms_a, text_a = t(lambda: model._transcribe(b, num_beams=args.beams))
        serial_ms = b_ms + ms_p + ms_a

        # B: overlap (presence on its own stream)
        def presence_job():
            model.accelerator.set_device(model.device)
            stream = torch.npu.Stream()
            with torch.inference_mode(), torch.npu.stream(stream):
                out = model._presence_scores(a, recog, b)
            stream.synchronize()
            return out

        def asr_job():
            model.accelerator.set_device(model.device)
            return model._transcribe(b, num_beams=args.beams)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            fp = pool.submit(presence_job)
            fa = pool.submit(asr_job)
            (red2, cam2, per2) = fp.result()
            text_b = fa.result()
        sync()
        overlap_wall = (time.perf_counter() - t0) * 1000.0
        prob2, _ = model._presence(red2, cam2, per2)

        # C: asr first
        t0 = time.perf_counter()
        text_c = model._transcribe(b, num_beams=args.beams)
        (red3, cam3, per3) = model._presence_scores(a, recog, b)
        prob3, _ = model._presence(red3, cam3, per3)
        sync()
        asr_first_ms = (time.perf_counter() - t0) * 1000.0

        item = dict(id=int(row["id"]), dur_cmd=round(dur, 2), prefetch_ms=round(ms_prepare, 1),
                    b_ms=round(b_ms, 1), presence_ms=round(ms_p, 1), asr_ms=round(ms_a, 1),
                    serial_ms=round(serial_ms, 1),
                    overlap_ms=round(b_ms + overlap_wall, 1), asr_first_ms=round(b_ms + asr_first_ms, 1),
                    prob=[round(float(prob), 5), round(float(prob2), 5), round(float(prob3), 5)],
                    same_text=(text_a == text_b == text_c),
                    text=text_a)
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    summary = dict(n=len(items))
    for key in ("serial_ms", "overlap_ms", "asr_first_ms"):
        vals = [i[key] for i in items]
        summary[key] = dict(mean=round(float(np.mean(vals)), 1), p50=round(float(np.median(vals)), 1))
    summary["overlap_speedup"] = round(float(np.mean([i["serial_ms"] for i in items])) /
                                       float(np.mean([i["overlap_ms"] for i in items])), 2)
    summary["all_texts_equal"] = all(i["same_text"] for i in items)
    summary["max_prob_diff"] = max(max(i["prob"]) - min(i["prob"]) for i in items)
    out = dict(device="npu:0", scope="presence/ASR overlap after DAE prefetch",
               lstm_manifest=args.lstm_manifest, summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
