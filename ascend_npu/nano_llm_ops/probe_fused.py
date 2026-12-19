import json
import torch
import torch_npu
torch.npu.set_device('npu:0')
torch.npu.set_compile_mode(jit_compile=False)
torch.manual_seed(7)
with torch.inference_mode():
    x = torch.randn(1, 1, 1024).half().to('npu:0')
    w = torch.ones(1024, dtype=torch.float16, device='npu:0')
    for name, call in [
        ('rms_norm', lambda: torch_npu.npu_rms_norm(x, w, epsilon=1e-6)[0]),
        ('swiglu', lambda: torch_npu.npu_swiglu(torch.cat((x, x), dim=-1), dim=-1)),
    ]:
        try:
            y = call()
            torch.npu.synchronize()
            ref = (x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()).half() if name == 'rms_norm' else torch.nn.functional.silu(x) * x
            error = float((y-ref).abs().max().cpu())
            print(json.dumps({'op':name,'success':True,'max_error':error}), flush=True)
        except Exception as e:
            print(json.dumps({'op':name,'success':False,'error':str(e)}), flush=True)
