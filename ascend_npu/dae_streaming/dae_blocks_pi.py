#!/usr/bin/env python3
"""How much time do the 6 BSNet refinement blocks cost, and what breaks?

Runs the command pass with the first 6 / 4 / 3 separator blocks and compares
B time, transcript and presence probability.  Demo-oriented accuracy trade-off.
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
    ap.add_argument("--ids", default="0,2,5,270")
    ap.add_argument("--blocks", type=int, nargs="+", default=[6, 4, 3])
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/dae_blocks.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize
    dae = model.dae
    sep = dae.separator
    full_blocks = list(sep.separation)
    print("separator entries:", [type(m).__name__ for m in full_blocks], flush=True)

    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}

    def timed(fn):
        sync(); t0 = time.perf_counter(); out = fn(); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    items = []
    for keep in args.blocks:
        import torch.nn as nn
        sep.separation = nn.Sequential(*full_blocks[:keep])
        for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
            row = pos[sid]
            wake, recog = root / row["唤醒音频"], root / row["识别音频"]
            text = "".join(row["唤醒文本"].split())
            model._prepared_enrollment = None
            ms_prep, _ = timed(lambda: model.prepare_enrollment(wake, text))
            ms_ext, (a, b, _, _) = timed(lambda: model._extract(wake, recog, text))
            b_ms = model._last_extract_schedule["command_dae_seconds"] * 1000
            ms_p, (red, cam, per) = timed(lambda: model._presence_scores(a, recog, b))
            prob, _ = model._presence(red, cam, per)
            ms_t, out = timed(lambda: model._transcribe(b, num_beams=1))
            item = dict(blocks=keep, id=sid, dur=round(sf.info(str(recog)).duration, 2),
                        b_ms=round(b_ms, 1), presence_ms=round(ms_p, 1),
                        asr_ms=round(ms_t, 1), probability=round(float(prob), 4),
                        accepted=bool(prob >= model.threshold), text=out, ref=row["识别文本"])
            items.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
    import torch.nn as nn
    sep.separation = nn.Sequential(*full_blocks)

    out = dict(device="npu:0", scope="DAE block pruning", lstm_manifest=args.lstm_manifest, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
