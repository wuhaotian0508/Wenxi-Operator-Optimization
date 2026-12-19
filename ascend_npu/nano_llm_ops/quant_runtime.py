"""Experimental per-channel W8 / per-row dynamic A8, using the local 310B kernel."""
from pathlib import Path
import torch

def load_quant_library():
    import torch_npu
    torch.ops.load_library(str(Path(__file__).resolve().parent/'torch-quant-build/nano_quant_ops.so'))

class DynamicInt8Linear(torch.nn.Module):
    def __init__(self,original):
        super().__init__()
        weight=original.weight.detach().cpu().float()
        scales=weight.abs().amax(-1).clamp_min(1e-8)/127
        quant=(weight/scales[:,None]).round().clamp(-127,127).to(torch.int8)
        self.in_features=original.in_features
        self.out_features=original.out_features
        device=original.weight.device
        # Chunk large heads; the kernel has only been integer-validated through N=8192.
        self.chunks=[]
        for index,start in enumerate(range(0,self.out_features,8192)):
            name=f'weight_{index}'
            self.register_buffer(name,quant[start:start+8192].t().contiguous().to(device))
            self.chunks.append(name)
        self.register_buffer('scales',scales.to(device))
        self.bias=original.bias

    def forward(self,x):
        shape=x.shape
        flat=x.reshape(-1,self.in_features).float()
        sx=flat.abs().amax(-1,keepdim=True).clamp_min(1e-8)/127
        quant=(flat/sx).round().clamp(-127,127).to(torch.int8).contiguous()
        outputs=[torch.ops.nano_quant.mm(quant,getattr(self,name)) for name in self.chunks]
        out=torch.cat(outputs,dim=-1) if len(outputs)>1 else outputs[0]
        out=(out.float()*sx*self.scales).to(x.dtype)
        if self.bias is not None:out=out+self.bias
        return out.reshape(*shape[:-1],self.out_features)

def quant_candidates(llm):
    from tsasr_f210.npu_ops import NpuLinear
    candidates=[]
    for parent_name,parent in list(llm.named_modules()):
        for name,child in list(parent.named_children()):
            if isinstance(child,NpuLinear):
                full=parent_name+'.'+name if parent_name else name
                candidates.append((full,parent,name,child,DynamicInt8Linear(child)))
    torch.npu.synchronize()
    return candidates

def apply_quant(candidates,mode):
    for full,parent,name,original,quant in candidates:
        enable=mode=='int8_all' or (mode=='int8_body' and full!='lm_head')
        setattr(parent,name,quant if enable else original)
