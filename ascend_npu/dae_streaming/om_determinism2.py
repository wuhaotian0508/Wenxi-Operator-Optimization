#!/usr/bin/env python3
"""Narrow the chunked-OM instability: fresh wrapper vs fresh kernel pool.

Three variants, same input:
  A. one OmLSTM, three calls          (fails: calls 2-3 saturate)
  B. new OmLSTM over the same pool, one call each
  C. new pool (re-loaded OM) each time
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path("src").resolve()))
import torch_npu  # noqa: E402
from tsasr_f210.om_lstm import LstmKernelPool, OmLSTM  # noqa: E402

MANIFEST = Path("output/f210/lstm_manifest_tensor.json")


def make_lstm(pool):
    ref = torch.nn.LSTM(128, 256, batch_first=True, bidirectional=True).to("npu:0").half().eval()
    return OmLSTM(ref, pool, "temporal").eval()


def run(om, x):
    with torch.no_grad():
        y, _ = om(x)
        torch.npu.synchronize()
    y = y.float().cpu()
    return bool(torch.isfinite(y).all()), float(y[torch.isfinite(y)].abs().max()), y


def main() -> None:
    torch.manual_seed(0)
    torch.npu.set_device("npu:0")
    x = torch.randn(1, 513, 128, device="npu:0", dtype=torch.float16) * 0.1

    pool = LstmKernelPool(MANIFEST)
    om = make_lstm(pool)
    for k in range(3):
        print("A call", k, run(om, x)[:2], flush=True)

    fresh = []
    for k in range(3):
        om2 = make_lstm(pool)
        ok, peak, y = run(om2, x)
        fresh.append(y)
        print("B fresh wrapper call", k, (ok, peak), flush=True)
    print("B vs A0 maxerr:", float((fresh[0] - run(om, x)[2]).abs().max()))

    for k in range(2):
        p = LstmKernelPool(MANIFEST)
        om3 = make_lstm(p)
        print("C fresh pool call", k, run(om3, x)[:2], flush=True)
        p.close()


if __name__ == "__main__":
    main()
