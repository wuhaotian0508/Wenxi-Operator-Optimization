#!/usr/bin/env python3
"""Check a real FP16 NPU matmul before running ASR."""
import faulthandler
import time


def main():
    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=True)
    import torch
    import torch_npu
    print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, flush=True)
    print('NPU available:', torch.npu.is_available(), flush=True)
    started = time.perf_counter()
    print('Initializing npu:0...', flush=True)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_device('npu:0')
    print('Device initialized after', time.perf_counter() - started, 'seconds', flush=True)
    x = torch.ones(16, 16, dtype=torch.float16).to('npu:0')
    actual = (x @ x).cpu()
    torch.testing.assert_close(actual, torch.full((16, 16), 16, dtype=torch.float16))
    torch.npu.synchronize()
    print('NPU matmul passed; total seconds:', time.perf_counter() - started, flush=True)
    faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    main()
