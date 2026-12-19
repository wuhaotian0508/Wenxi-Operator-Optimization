#!/usr/bin/env python3
"""Where does the command DAE (B) spend its time, and what does cue reuse save?

Wraps the DAE sub-steps with timers (STFT, band split, sub-band BN, KCE cue,
separator, mask, ISTFT) and runs the command pass on commands of different
lengths.  Also compares B with and without the KCE cue produced by the
enrollment pass (`TSASR_REUSE_DAE_CUE`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="5,2,0")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/dae_profile.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest))
    sync = model.accelerator.synchronize
    dae = model.dae

    times = defaultdict(float)
    calls = defaultdict(int)

    def wrap(obj, name, label):
        orig = getattr(obj, name)

        def f(*a, **k):
            sync(); t0 = time.perf_counter()
            out = orig(*a, **k)
            sync(); times[label] += (time.perf_counter() - t0) * 1000
            calls[label] += 1
            return out

        setattr(obj, name, f)

    for name, label in [("forward_stft", "stft"), ("forward_band_split", "band_split"),
                        ("forward_subband_feature", "bn"), ("forward_asr_encoder", "kce_cue"),
                        ("forward_mask", "mask"), ("forward_istft", "istft")]:
        if hasattr(dae, name):
            wrap(dae, name, label)
    if hasattr(dae, "separator"):
        wrap(dae.separator, "forward", "separator")

    def timed_extract(wake, recog, text):
        model._prepared_enrollment = None
        sync(); t0 = time.perf_counter()
        model.prepare_enrollment(wake, text)
        sync()
        prep_ms = (time.perf_counter() - t0) * 1000
        times.clear(); calls.clear()
        sync(); t1 = time.perf_counter()
        a, b, _, _ = model._extract(wake, recog, text)
        sync()
        total_ms = (time.perf_counter() - t1) * 1000
        sched = dict(model._last_extract_schedule)
        return dict(prefetch_ms=round(prep_ms, 1), b_total_ms=round(total_ms, 1),
                    b_dae_ms=round(sched["command_dae_seconds"] * 1000, 1),
                    parts={k: round(v, 1) for k, v in times.items()},
                    calls=dict(calls))

    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    # warm
    w = pos[int(args.ids.split(",")[0])]
    model._prepared_enrollment = None
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))

    items = []
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = pos[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        dur = sf.info(str(recog)).duration
        model.reuse_dae_cue = False
        off = timed_extract(wake, recog, text)
        model.reuse_dae_cue = True
        on = timed_extract(wake, recog, text)
        item = dict(id=sid, dur_cmd=round(dur, 2), cue_off=off, cue_on=on,
                    cue_saving_ms=round(off["b_dae_ms"] - on["b_dae_ms"], 1))
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    out = dict(device="npu:0", scope="F210 command DAE internal profile",
               lstm_manifest=args.lstm_manifest, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
