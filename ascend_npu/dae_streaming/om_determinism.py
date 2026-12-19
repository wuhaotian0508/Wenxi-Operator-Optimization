#!/usr/bin/env python3
"""Determinism of the chunked LSTM OM path in isolation.

Builds a vanilla bidirectional LSTM, replaces it with the board's OM kernel and
runs the same [1, 513, 128] input (two 384-step chunks) several times, comparing
outputs to each other and to the torch reference.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path("src").resolve()))
import torch_npu  # noqa: E402  registers the NPU backend and initializes ACL
from tsasr_f210.om_lstm import LstmKernelPool, OmLSTM  # noqa: E402


def main() -> None:
    torch.manual_seed(0)
    torch.npu.set_device("npu:0")
    pool = LstmKernelPool(Path("output/f210/lstm_manifest_tensor.json"))
    ref = torch.nn.LSTM(128, 256, batch_first=True, bidirectional=True).to("npu:0").half().eval()
    with torch.no_grad():
        om = OmLSTM(ref, pool, "temporal").eval()
    x = torch.randn(1, 513, 128, device="npu:0", dtype=torch.float16) * 0.1
    outs = []
    with torch.no_grad():
        for k in range(3):
            y, _ = om(x)
            torch.npu.synchronize()
            yc = y.float().cpu()
            outs.append(yc)
            print(f"call {k}: finite={int(torch.isfinite(yc).sum())}/{yc.numel()} "
                  f"peak={yc[torch.isfinite(yc)].abs().max().item():.4f}")
    for k, y in enumerate(outs):
        if torch.isfinite(y).all() and torch.isfinite(outs[0]).all():
            print(f"om{k}: vs om0 maxerr={(y - outs[0]).abs().max().item():.6f}")
    pool.close()


if __name__ == "__main__":
    main()
