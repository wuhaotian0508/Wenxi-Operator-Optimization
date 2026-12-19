import json
import time
import torch
import torch_npu

print(json.dumps({'torch': torch.__version__, 'torch_npu': torch_npu.__version__,
                  'available': torch.npu.is_available(), 'devices': torch.npu.device_count()}), flush=True)
torch.npu.set_device('npu:0')
torch.npu.set_compile_mode(jit_compile=False)
x = torch.ones((256, 256), device='npu:0', dtype=torch.float16)
torch.npu.synchronize()
start = time.perf_counter()
y = x @ x
torch.npu.synchronize()
elapsed = time.perf_counter() - start
assert bool((y.cpu() == 256).all())
print(json.dumps({'device': str(y.device), 'matmul_correct': True,
                  'first_matmul_seconds': elapsed}), flush=True)
