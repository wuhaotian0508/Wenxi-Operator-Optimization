"""Optional locally built 310B fusion modules. No automatic fallback."""
from pathlib import Path
import torch


def load_fused_library():
    import torch_npu  # Register the Python backend before loading its C++ extension.
    torch.ops.load_library(str(Path(__file__).resolve().parent/'torch-fused-build/nano_fused_ops.so'))


class FusedRMS(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight=original.weight
        self.variance_epsilon=original.variance_epsilon

    def forward(self,x):
        return torch.ops.nano_perf.rms(x,self.weight,self.variance_epsilon)


class FusedMLP(torch.nn.Module):
    def __init__(self,original):
        super().__init__()
        self.gate_proj=original.gate_proj
        self.up_proj=original.up_proj
        self.down_proj=original.down_proj

    def forward(self,x):
        gate=self.gate_proj(x)
        up=self.up_proj(x)
        return self.down_proj(torch.ops.nano_perf.silu_mul(gate,up))


def fusion_candidates(llm):
    replacements=[]
    for parent in list(llm.modules()):
        for name,child in list(parent.named_children()):
            if child.__class__.__name__=='Qwen3RMSNorm':
                replacements.append(('rms',parent,name,child,FusedRMS(child)))
            elif child.__class__.__name__=='Qwen3MLP':
                replacements.append(('silu',parent,name,child,FusedMLP(child)))
    return replacements


def apply_fusion(replacements,rms=True,silu=False):
    for kind,parent,name,original,fused in replacements:
        setattr(parent,name,fused if (rms if kind=='rms' else silu) else original)
