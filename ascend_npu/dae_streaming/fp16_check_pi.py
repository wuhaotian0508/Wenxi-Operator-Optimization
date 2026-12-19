#!/usr/bin/env python3
"""FP16 LSTM OM vs FP32: command-DAE time and end-to-end text.

Loads F210 with a manifest (FP16 I/O kernels compiled with ATC), runs the
prefetch + command pass + presence + beam1 on selected ids, and writes texts so
they can be diffed against the FP32 run (`decode_variants30.json`).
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
    ap.add_argument("--ids", default="0,45,90,135,180,225,270,315,360,2041,2086,2131,2176,2221,2266")
    ap.add_argument("--lstm-manifest", required=True)
    ap.add_argument("--beams", type=int, default=1, choices=(1, 4))
    ap.add_argument("--out", required=True)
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
    ids = [int(x) for x in args.ids.split(",") if x.strip() and int(x) in pos]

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
        model._prepared_enrollment = None
        ms_prep, _ = timed(lambda: model.prepare_enrollment(wake, text))
        ms_ext, (a, b, _, _) = timed(lambda: model._extract(wake, recog, text))
        b_ms = model._last_extract_schedule["command_dae_seconds"] * 1000
        ms_pres, (red, cam, per) = timed(lambda: model._presence_scores(a, recog, b))
        prob, _ = model._presence(red, cam, per)
        ms_asr, out = timed(lambda: model._transcribe(b, num_beams=args.beams))
        item = dict(id=sid, dur_cmd=round(sf.info(str(recog)).duration, 2),
                    prefetch_ms=round(ms_prep, 1), b_ms=round(b_ms, 1),
                    extract_ms=round(ms_ext, 1), presence_ms=round(ms_pres, 1),
                    asr_ms=round(ms_asr, 1), probability=round(float(prob), 4),
                    accepted=bool(prob >= model.threshold), text=out)
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    out = dict(device="npu:0", scope="FP16 LSTM OM A/B", lstm_manifest=args.lstm_manifest,
               beams=args.beams, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
