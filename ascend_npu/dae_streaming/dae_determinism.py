#!/usr/bin/env python3
"""Is the command DAE (B) deterministic on the NPU, independent of prefetch?

Runs the same long command through `_extract` several times (serial each time)
and then once through the prefetch path, comparing B waveforms pairwise.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="20,0")
    ap.add_argument("--native", action="store_true", help="skip the LSTM OM manifest (torch NPU LSTM)")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    root = Path("/dev/shm/dsA_liu/datasetA")
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    kwargs = {} if args.native else {"lstm_manifest": Path("output/f210/lstm_manifest_tensor.json")}
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0", **kwargs)

    for sid in [int(x) for x in args.ids.split(",")]:
        row = rows[sid]
        wake, cmd = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        waves = []
        for k in range(3):
            model._prepared_enrollment = None
            _, b, _, _ = model._extract(wake, cmd, text)
            waves.append(("serial%d" % k, sf.read(str(b), dtype="float32")[0]))
        model.prepare_enrollment(wake, text)
        _, b, _, _ = model._extract(wake, cmd, text)
        waves.append(("prefetch", sf.read(str(b), dtype="float32")[0]))
        base = waves[0][1]
        print(f"== pos {sid}")
        for name, w in waves[1:]:
            err = float(np.abs(base - w).max()) if base.shape == w.shape else None
            corr = float(np.corrcoef(base, w)[0, 1]) if base.shape == w.shape else None
            print(f"  {name:8s} vs serial0: maxerr={err:.6f} corr={corr:.6f} "
                  f"peak={np.abs(w).max():.3f}")


if __name__ == "__main__":
    main()
