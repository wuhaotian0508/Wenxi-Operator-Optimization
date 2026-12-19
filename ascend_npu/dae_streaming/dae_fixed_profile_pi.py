#!/usr/bin/env python3
"""Where is the ~1.2 s per-call fixed cost in the command DAE?

Times each separator block and each OM LSTM call (role + shape) for command
audio of 0.5/1.0/2.0 s, so the fixed part can be separated from the
step-proportional part.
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
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--cuts", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--scratch", default="/dev/shm/fixed_profile")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/dae_fixed_profile.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR
    import tsasr_f210.om_lstm as om

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest))
    sync = model.accelerator.synchronize
    dae = model.dae

    lstm_calls = []
    orig_lstm = om.OmLSTM.forward

    def timed_lstm(self, value, hx=None):
        sync(); t0 = time.perf_counter()
        out = orig_lstm(self, value, hx)
        sync()
        lstm_calls.append(dict(role=self.role, shape=list(value.shape),
                               ms=round((time.perf_counter() - t0) * 1000, 1)))
        return out

    om.OmLSTM.forward = timed_lstm

    block_times = defaultdict(float)
    sep = dae.separator
    blocks = getattr(sep, "separation", [])
    for i, module in enumerate(blocks):
        orig = module.forward
        label = f"{i}:{type(module).__name__}"

        def make(orig=orig, label=label):
            def f(*a, **k):
                sync(); t0 = time.perf_counter()
                out = orig(*a, **k)
                sync(); block_times[label] += (time.perf_counter() - t0) * 1000
                return out
            return f

        module.forward = make()

    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    row = rows[args.id]
    wake, recog = root / row["唤醒音频"], root / row["识别音频"]
    text = "".join(row["唤醒文本"].split())
    audio, sr = sf.read(str(recog), dtype="float32")
    scratch = Path(args.scratch); scratch.mkdir(parents=True, exist_ok=True)

    model._prepared_enrollment = None
    model._extract(wake, recog, text)  # warm

    items = []
    for cut in args.cuts:
        n = min(len(audio), int(cut * sr))
        p = scratch / f"pos{args.id}_{cut}.wav"
        sf.write(str(p), audio[:n], sr, subtype="PCM_16")
        model._prepared_enrollment = None
        model.prepare_enrollment(wake, text)
        lstm_calls.clear(); block_times.clear()
        _, b, _, _ = model._extract(wake, p, text)
        item = dict(cut=round(n / sr, 3),
                    b_ms=round(model._last_extract_schedule["command_dae_seconds"] * 1000, 1),
                    blocks={k: round(v, 1) for k, v in block_times.items()},
                    lstm=lstm_calls)
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    out = dict(device="npu:0", scope="DAE fixed-cost profile",
               lstm_manifest=args.lstm_manifest, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
