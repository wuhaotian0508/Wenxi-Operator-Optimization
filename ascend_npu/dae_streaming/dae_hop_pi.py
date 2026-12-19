#!/usr/bin/env python3
"""Half-rate front end: run the DAE with STFT hop 256 instead of 128.

Unlike pooling the separator features, this halves the number of frames at the
front end (mask resolution also halves) and reconstructs with the matching ISTFT.
Compares B time / presence / transcript against the standard hop-128 path.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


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
    ap.add_argument("--hops", type=int, nargs="+", default=[128, 256])
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/dae_hop.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize
    dae = model.dae
    state = {"hop": 128}
    orig_stft, orig_istft = dae.forward_stft, dae.forward_istft

    def stft(x):
        hop = state["hop"]
        if hop == 128:
            return orig_stft(x)
        window = torch.hann_window(dae.win).to(x.device).type(x.type())
        return torch.stft(x, n_fft=dae.win, hop_length=hop, window=window, return_complex=True)

    def istft(wav_input, est_spec):
        hop = state["hop"]
        if hop == 128:
            return orig_istft(wav_input, est_spec)
        batch_size, nsample = wav_input.shape
        window = torch.hann_window(dae.win).to(wav_input.device).type(wav_input.type())
        output = torch.istft(est_spec.view(batch_size * dae.nch, dae.enc_dim, -1),
                             n_fft=dae.win, hop_length=hop, window=window, length=nsample)
        return torch.squeeze(output.view(batch_size, dae.nch, -1), dim=1)

    dae.forward_stft, dae.forward_istft = stft, istft

    def timed(fn):
        sync(); t0 = time.perf_counter(); out = fn(); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    ids = [int(x) for x in args.ids.split(",") if x.strip()]

    w = rows[ids[0]]
    for hop in args.hops:
        state["hop"] = hop
        model._prepared_enrollment = None
        model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))

    items = []
    for sid in ids:
        row = rows[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        entry = dict(id=sid, dur=round(sf.info(str(recog)).duration, 2), variants={})
        for hop in args.hops:
            state["hop"] = hop
            model._prepared_enrollment = None
            _, _ = timed(lambda: model.prepare_enrollment(wake, text))
            _, (a, b, _, _) = timed(lambda: model._extract(wake, recog, text))
            b_ms = model._last_extract_schedule["command_dae_seconds"] * 1000
            _, (red, cam, per) = timed(lambda: model._presence_scores(a, recog, b))
            prob, _ = model._presence(red, cam, per)
            _, out = timed(lambda: model._transcribe(b, num_beams=args.beams))
            entry["variants"][str(hop)] = dict(
                b_ms=round(b_ms, 1), p=round(float(prob), 4),
                accepted=bool(prob >= model.threshold), text=out,
                cer=round(edit(norm(row["识别文本"]), norm(out)) / max(1, len(norm(row["识别文本"]))), 4))
        items.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    out = dict(device="npu:0", scope="DAE STFT hop ablation", items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
