#!/usr/bin/env python3
"""B time vs temporal bucket size (small buckets for streaming chunks).

For each cut length (1.0/1.5/2.0 s) runs the command pass with the manifest
given on the command line, so 128/192/256-step buckets can be compared.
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
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--cuts", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    ap.add_argument("--scratch", default="/dev/shm/small_bucket")
    ap.add_argument("--lstm-manifest", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    root = Path(args.data_root)
    scratch = Path(args.scratch); scratch.mkdir(parents=True, exist_ok=True)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    row = rows[args.id]
    wake, recog = root / row["唤醒音频"], root / row["识别音频"]
    text = "".join(row["唤醒文本"].split())
    audio, sr = sf.read(str(recog), dtype="float32")

    model._prepared_enrollment = None
    model._extract(wake, recog, text)  # warm

    items = []
    for cut in args.cuts:
        n = min(len(audio), int(cut * sr))
        p = scratch / f"pos{args.id}_{cut}.wav"
        sf.write(str(p), audio[:n], sr, subtype="PCM_16")
        model._prepared_enrollment = None
        model.prepare_enrollment(wake, text)
        _, b, _, _ = model._extract(wake, p, text)
        items.append(dict(cut=round(n / sr, 3), frames=int(n / sr * 125),
                          b_ms=round(model._last_extract_schedule["command_dae_seconds"] * 1000, 1)))
        print(args.tag, items[-1], flush=True)

    out = dict(tag=args.tag, lstm_manifest=args.lstm_manifest, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
