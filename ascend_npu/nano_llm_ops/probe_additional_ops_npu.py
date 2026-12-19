"""Check optional native fusion availability on the installed 310B runtime."""
import json
import traceback
from infer_torch_npu import ROOT


def main():
    import torch
    import torch_npu
    from tsasr_f210.device import accelerator
    torch.set_num_threads(4)
    accelerator('npu:0')
    q=torch.randn(1,16,1,128).half().to('npu:0')
    k=torch.randn(1,8,32,128).half().to('npu:0')
    v=torch.randn(1,8,32,128).half().to('npu:0')
    cos=torch.ones(1,1,1,128,dtype=torch.float16,device='npu:0')
    sin=torch.zeros_like(cos)
    x=torch.randn(1,1,1024).half().to('npu:0')
    gamma=torch.ones(1024,dtype=torch.float16,device='npu:0')
    tests={
        'native_rope':lambda:torch_npu.npu_rotary_mul(q,cos,sin),
        'native_add_rms':lambda:torch_npu.npu_add_rms_norm(x,x,gamma,1e-6),
        'native_attention':lambda:torch_npu.npu_fused_infer_attention_score(q,k,v,num_heads=16,
            num_key_value_heads=8,input_layout='BNSD',scale=128**-.5),
    }
    rows={}
    with torch.inference_mode():
        for name,fn in tests.items():
            try:
                result=fn()
                torch.npu.synchronize()
                values=result if isinstance(result,tuple) else (result,)
                rows[name]=dict(available=True,shapes=[list(t.shape) for t in values if isinstance(t,torch.Tensor)])
            except Exception as e:
                rows[name]=dict(available=False,error=str(e))
                traceback.print_exc()
            (ROOT/'additional_ops_probe.json').write_text(json.dumps(rows,indent=2))
            print(name,rows[name]['available'],flush=True)


if __name__=='__main__':main()
