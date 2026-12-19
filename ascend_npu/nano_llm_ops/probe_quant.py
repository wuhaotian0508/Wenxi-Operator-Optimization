"""Test actual 310B INT8 matmul kernels before modifying model weights."""
import json
import torch
import torch_npu
torch.npu.set_device('npu:0')
torch.npu.set_compile_mode(jit_compile=False)
torch.manual_seed(71)
with torch.inference_mode():
    x=torch.randint(-8,8,(1,1024),dtype=torch.int8).to('npu:0')
    w=torch.randint(-8,8,(1024,1024),dtype=torch.int8).to('npu:0')
    s=torch.ones(1024,dtype=torch.float32,device='npu:0')
    packed=torch.ones(1024,dtype=torch.float32).view(torch.int32).to(torch.int64).to('npu:0')
    calls=[('w8a8',lambda:torch_npu.npu_quant_matmul(x,w,s,output_dtype=torch.float16)),
           ('w8a8_packed_scale',lambda:torch_npu.npu_quant_matmul(x,w,packed,output_dtype=torch.float16)),
           ('w8a16',lambda:torch_npu.npu_weight_quant_batchmatmul(x.half(),w,s.half()))]
    results=[]
    for name,call in calls:
        try:
            y=call(); torch.npu.synchronize()
            ref=x.float().cpu()@w.float().cpu()
            row=dict(op=name,success=True,max_error=float((y.float().cpu()-ref).abs().max()))
        except Exception as e:
            row=dict(op=name,success=False,error=str(e))
        print(json.dumps(row),flush=True); results.append(row)
    from pathlib import Path
    Path(__file__).with_name('stage5_quant.json').write_text(json.dumps(results,indent=2))
