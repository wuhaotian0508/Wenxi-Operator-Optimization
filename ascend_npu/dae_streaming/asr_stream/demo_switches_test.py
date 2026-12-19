#!/usr/bin/env python3
"""A/B the demo switches (presence early-accept, CTC decode) on real samples."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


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
    ap.add_argument("--ids", default="0,2,5,270")
    ap.add_argument("--out", default=str(ROOT / "switches_test.json"))
    args = ap.parse_args()

    from voice_assistant.backend import ResidentBackend
    from tsasr_f210 import demo_switches as sw

    backend = ResidentBackend(ROOT / "model", "npu:0", "llm", full_f210=True)
    backend.warmup(str(ROOT / "examples/command.wav"))
    model = backend.full
    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}

    def timed(fn):
        t0 = time.perf_counter(); out = fn()
        return (time.perf_counter() - t0) * 1000.0, out

    variants = {
        "base": lambda: None,
        "early": lambda: sw.install_presence_early(model),
        "ctc": lambda: sw.install_ctc_decode(model),
        "early+ctc": lambda: (sw.install_presence_early(model), sw.install_ctc_decode(model)),
    }
    items = []
    for name, install in variants.items():
        sw.uninstall(model)
        install()
        for sid in [int(x) for x in args.ids.split(",") if x.strip()]:
            row = rows[sid]
            wake, recog = root / row["唤醒音频"], root / row["识别音频"]
            text = "".join(row["唤醒文本"].split())
            model._prepared_enrollment = None
            _, _ = timed(lambda: model.prepare_enrollment(wake, text))
            ms, out = timed(lambda: model.infer(wake, recog, text))
            item = dict(variant=name, id=sid, dur=round(sf.info(str(recog)).duration, 2),
                        ms=round(ms, 1), p=round(float(out["presence_probability"]), 4),
                        accepted=out["accepted"], text=out["output"],
                        ref=row["识别文本"],
                        cer=round(edit(norm(row["识别文本"]), norm(out["output"])) /
                                  max(1, len(norm(row["识别文本"]))), 4),
                        stages={k: (round(v, 1) if isinstance(v, float) else v)
                                for k, v in out["stage_timings"].items() if k != "extract"},
                        decode_ms=round(out["stage_timings"]["decode_seconds"] * 1000, 1),
                        presence_ms=round(out["stage_timings"]["presence_wall_seconds"] * 1000, 1))
            items.append(item)
            print(json.dumps({k: item[k] for k in ("variant", "id", "ms", "p", "accepted", "decode_ms", "presence_ms", "cer")}, ensure_ascii=False), flush=True)
    sw.uninstall(model)
    Path(args.out).write_text(json.dumps(dict(scope="demo switches", items=items), ensure_ascii=False, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
