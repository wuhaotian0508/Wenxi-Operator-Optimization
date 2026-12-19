#!/usr/bin/env python3
"""A/B test the unchanged Qwen3 RMSNorm equation as a tiny Ascend graph."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
from tsasr_f210.device import accelerator
from tsasr_f210.acl_model import OmModel


def main():
    accelerator('npu:0')
    torch.set_num_threads(2)
    x = torch.randn(4, 1024).half().npu()
    w = torch.randn(1024).half().npu()
    def original():
        f = x.float()
        return w * (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
    runtime = OmModel('output/f210/rms/rms_4_1024.om', manage_runtime=False)
    try:
        expected = original().cpu()
        actual = runtime.run_tensors([x, w])[0].cpu()
        torch.testing.assert_close(actual, expected, atol=.002, rtol=.002)
        rows = []
        for name, function in [('original', original), ('om', lambda: runtime.run_tensors([x, w])[0])]:
            for _ in range(3):
                function()
            times = []
            for _ in range(3):
                torch.npu.synchronize()
                started = time.perf_counter()
                for _ in range(100):
                    function()
                torch.npu.synchronize()
                times.append((time.perf_counter() - started) / 100)
            rows.append(dict(name=name, seconds_per_call=times))
        report = dict(scope='RMSNorm microbenchmark only; not complete F210',
                      max_abs_error=float((actual-expected).abs().max()), results=rows)
        Path('output/f210/rms/probe.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        runtime.close()


if __name__ == '__main__':
    with torch.inference_mode():
        main()
