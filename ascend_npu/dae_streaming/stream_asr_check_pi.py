#!/usr/bin/env python3
"""Does a prefix-computed command B still transcribe correctly?

For each sample: compute B from the full command and from a prefix, then run the
same Nano decoder on both separated waveforms and compare the text.  This is the
end-to-end question behind "process while the audio is still arriving".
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
    ap.add_argument("--ids", default="0,20")
    ap.add_argument("--prefix", type=float, default=3.0)
    ap.add_argument("--scratch", default="/dev/shm/stream_asr")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/stream_asr.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize
    root = Path(args.data_root)
    scratch = Path(args.scratch); scratch.mkdir(parents=True, exist_ok=True)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}

    def b_of(wake, recog, text):
        model._prepared_enrollment = None
        _, b, _, _ = model._extract(wake, recog, text)
        return b

    items = []
    for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
        row = pos[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        full_b = b_of(wake, recog, text)
        audio, sr = sf.read(str(recog), dtype="float32")
        n = min(len(audio), int(args.prefix * sr))
        ppath = scratch / f"pos{sid}_prefix_{args.prefix}.wav"
        sf.write(str(ppath), audio[:n], sr, subtype="PCM_16")
        pref_b = b_of(wake, ppath, text)

        t_full = model._transcribe(full_b, num_beams=4)
        t_pref = model._transcribe(pref_b, num_beams=4)
        item = dict(id=sid, dur=round(len(audio) / sr, 2), prefix=args.prefix,
                    full_text=t_full, prefix_text=t_pref, same=t_full == t_pref)
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    out = dict(device="npu:0", scope="prefix B -> ASR", lstm_manifest=args.lstm_manifest, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
