#!/usr/bin/env python3
"""Numeric equivalence of the 512-step temporal bucket vs the 384-step one.

Runs the same samples through `_extract` with the manifest given on the command
line and saves the A/B wavs under /dev/shm/bucket_equiv_<tag>/, so two runs
(384 and 512) can be diffed offline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import soundfile as sf


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--ids", default="0,1,3,20")
    ap.add_argument("--lstm-manifest", required=True)
    ap.add_argument("--out-dir", default="/dev/shm")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest))
    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    dest = Path(args.out_dir) / f"bucket_equiv_{args.tag}"
    dest.mkdir(parents=True, exist_ok=True)

    out = {}
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = pos[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        model._prepared_enrollment = None
        a, b, _, _ = model._extract(wake, recog, text)
        shutil.copyfile(a, dest / f"{sid}_A.wav")
        shutil.copyfile(b, dest / f"{sid}_B.wav")
        out[sid] = dict(b_ms=round(model._last_extract_schedule["command_dae_seconds"] * 1000, 1),
                        a_md5=md5(a), b_md5=md5(b),
                        dur=round(sf.info(str(recog)).duration, 2))
        print(sid, out[sid], flush=True)
    (dest / "summary.json").write_text(json.dumps(out, indent=2))
    print("saved", dest)


if __name__ == "__main__":
    main()
