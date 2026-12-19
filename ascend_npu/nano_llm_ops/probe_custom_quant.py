from pathlib import Path
import json
import os
import time
import torch
import torch_npu
from torch.utils.cpp_extension import load
ROOT=Path(__file__).resolve().parent
os.environ['MAX_JOBS']='1'
torch.set_num_threads(4)
torch.npu.set_device('npu:0');torch.npu.set_compile_mode(jit_compile=False)
npu=Path(torch_npu.__file__).parent
build=ROOT/'torch-quant-build';build.mkdir(exist_ok=True)
load(name='nano_quant_ops',sources=[str(ROOT/'quant_extension.cpp')],extra_include_paths=[str(npu/'include'),'/usr/local/Ascend/cann/include'],
     extra_ldflags=[f'-L{npu}/lib','-ltorch_npu',f'-Wl,-rpath,{npu}/lib'],build_directory=str(build),is_python_module=False,verbose=True)
rows=[]
with torch.inference_mode():
    for m,k,n in [(1,1024,1024),(28,1024,1024),(1,1024,8192)]:
        xc=torch.randint(-8,8,(m,k),dtype=torch.int8);wc=torch.randint(-8,8,(k,n),dtype=torch.int8)
        x=xc.to('npu:0');w=wc.to('npu:0')
        try:
            y=torch.ops.nano_quant.mm(x,w);torch.npu.synchronize()
            error=float((y.cpu().float()-(xc.float()@wc.float())).abs().max())
            for _ in range(2):torch.ops.nano_quant.mm(x,w)
            torch.npu.synchronize();t=time.perf_counter()
            for _ in range(10):torch.ops.nano_quant.mm(x,w)
            torch.npu.synchronize()
            row=dict(shape=[m,k,n],success=True,max_integer_error=error,seconds=(time.perf_counter()-t)/10)
        except Exception as e:row=dict(shape=[m,k,n],success=False,error=str(e))
        print(json.dumps(row),flush=True);rows.append(row)
(ROOT/'stage5_custom_quant_probe.json').write_text(json.dumps(rows,indent=2))
