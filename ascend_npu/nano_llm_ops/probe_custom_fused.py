import json
import os
from pathlib import Path
import time
import torch
import torch_npu
from torch.utils.cpp_extension import load

ROOT=Path(__file__).resolve().parent
os.environ['MAX_JOBS']='1'
torch.npu.set_device('npu:0')
torch.npu.set_compile_mode(jit_compile=False)
torch.set_num_threads(4)
npu=Path(torch_npu.__file__).parent
build=ROOT/'torch-fused-build'; build.mkdir(exist_ok=True)
load(name='nano_fused_ops',sources=[str(ROOT/'fused_extension.cpp')],
    extra_include_paths=[str(npu/'include'),'/usr/local/Ascend/cann/include'],
    extra_ldflags=[f'-L{npu}/lib','-ltorch_npu',f'-Wl,-rpath,{npu}/lib'],
    build_directory=str(build),is_python_module=False,verbose=True)
records=[]
with torch.inference_mode():
    for shape in [(1,1,1024),(1,16,128),(1,28,1024)]:
        x=torch.randn(shape).half().to('npu:0'); w=torch.randn(shape[-1]).half().to('npu:0')
        try:
            y=torch.ops.nano_perf.rms(x,w,1e-6)
            torch.npu.synchronize()
            ref=(x.float()*(x.float().square().mean(-1,keepdim=True)+1e-6).rsqrt()).half()*w
            error=float((y-ref).abs().max().cpu())
            times={}
            for label,fn in [('reference',lambda:(x.float()*(x.float().square().mean(-1,keepdim=True)+1e-6).rsqrt()).half()*w),('custom',lambda:torch.ops.nano_perf.rms(x,w,1e-6))]:
                for _ in range(2): fn()
                torch.npu.synchronize(); t=time.perf_counter()
                for _ in range(30): fn()
                torch.npu.synchronize(); times[label]=(time.perf_counter()-t)/30
            row=dict(op='rms',shape=shape,success=True,max_error=error,seconds=times)
        except Exception as e:
            row=dict(op='rms',shape=shape,success=False,error=str(e))
        records.append(row); print(json.dumps(row),flush=True)
    x=torch.randn(1,1,3072).half().to('npu:0'); up=torch.randn_like(x)
    try:
        y=torch.ops.nano_perf.silu_mul(x,up); torch.npu.synchronize()
        row=dict(op='silu_mul',success=True,max_error=float((y-torch.nn.functional.silu(x)*up).abs().max().cpu()))
    except Exception as e:
        row=dict(op='silu_mul',success=False,error=str(e))
    records.append(row); print(json.dumps(row),flush=True)
(ROOT/'stage3_custom_probe.json').write_text(json.dumps(records,indent=2))
