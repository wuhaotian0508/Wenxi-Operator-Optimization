#!/usr/bin/env python3
"""Make a tiny pre-mixed Emilia manifest for a DAE smoke test."""
import argparse
import json
from pathlib import Path

import torch
import torchaudio


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kce_manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--num", type=int, default=4)
    args = p.parse_args()
    rows = [json.loads(x) for x in Path(args.kce_manifest).read_text().splitlines() if x.strip()]
    if len(rows) < 2:
        raise RuntimeError("need at least two KCE rows")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i in range(min(args.num, len(rows) - 1)):
        a, b = rows[i], rows[i + 1]
        wa, sa = torchaudio.load(a["wav"])
        wb, sb = torchaudio.load(b["wav"])
        if sa != 16000:
            wa = torchaudio.functional.resample(wa, sa, 16000)
        if sb != 16000:
            wb = torchaudio.functional.resample(wb, sb, 16000)
        wa, wb = wa.mean(0), wb.mean(0)
        n = max(wa.numel(), wb.numel())
        wa = torch.nn.functional.pad(wa, (0, n - wa.numel()))
        wb = torch.nn.functional.pad(wb, (0, n - wb.numel()))
        mix = 0.7 * wa + 0.5 * wb
        target = out / f"target_{i:04d}.flac"
        mixed = out / f"mix_{i:04d}.flac"
        torchaudio.save(str(target), wa.unsqueeze(0), 16000)
        torchaudio.save(str(mixed), mix.unsqueeze(0), 16000)
        keyword = [word[0] for word in a["phn_label"][: min(6, len(a["phn_label"]))]]
        manifest.append({"mix": str(mixed), "target": str(target), "keyword": keyword})
    with (out / "train.jsonl").open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(manifest)} DAE samples to {out}")


if __name__ == "__main__":
    main()
