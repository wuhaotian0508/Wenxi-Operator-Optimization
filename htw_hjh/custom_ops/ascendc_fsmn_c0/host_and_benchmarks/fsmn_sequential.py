"""Original-order eleven-tap FP32 accumulation with original half operands.

Forward order matched the original hardware convolution on the captured real
fixture; reversing the order differed. Full encoder and logits still require
exact validation. Do not substitute the earlier rejected reduction tree.
"""
import torch

from fsmn_vector import FsmnVector


def sequential_cross_correlation(value, tap_weights):
    if value.ndim != 3 or tap_weights.shape != (11,value.shape[1],1):
        raise ValueError('Expected NCL and eleven tap-major channel weights')
    source=value.float()
    length=source.shape[-1]-10
    if length<1:
        raise ValueError('Input must retain full eleven-tap support')
    output=torch.zeros((*source.shape[:-1],length),device=source.device,dtype=torch.float32)
    for tap in range(11):
        output=torch.addcmul(output,source[...,tap:tap+length],tap_weights[tap,:,0][None,:,None])
    return output.to(value.dtype)


class FsmnSequential(FsmnVector):
    def __init__(self,nano,*,output_format=2):
        if output_format not in (2,3):
            raise ValueError('Only the measured ND or original NC1HWC0 output supported')
        super().__init__(nano)
        self.layers=[(layer,weights.permute(2,0,1).contiguous()) for layer,weights in self.layers]
        self.calls=0
        format_cast=None
        if output_format==3:
            import torch_npu
            format_cast=torch_npu.npu_format_cast
        def counted(value,weights):
            self.calls+=1
            output=sequential_cross_correlation(value,weights)
            return format_cast(output.unsqueeze(-2),3).squeeze(-2) if format_cast else output
        self.operation=counted
        self.metadata=dict(layers=len(self.layers),tap_order=list(range(11)),input_quantization='original FP16',
                           accumulation='FP32 sequential addcmul',output='original FP16',output_format=output_format,
                           numeric_gate='exact full encoder/prompt/logits/tokens')
        torch.npu.synchronize()
