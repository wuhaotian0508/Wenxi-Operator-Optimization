"""Reversible depthwise FSMN cross-correlation candidate for the 70 Conv1d hotspot.

Preserve all eleven taps, channels and output frames. Quantize inputs/weights
to the original autocast FP16 dtype, then multiply/reduce in FP32 and cast the
result back to FP16. Reduction ordering can differ from native convolution;
the runner must check intermediate errors and exact raw tokens before timing.
"""
from contextlib import contextmanager

import torch


def vector_cross_correlation(value, weights):
    if value.ndim != 3 or weights.ndim != 3 or weights.shape[0] != value.shape[1] or weights.shape[1] != 1:
        raise ValueError('Expected [B,C,T] input and [C,1,K] depthwise weights')
    pieces = value.float().unfold(-1, weights.shape[-1], 1)
    return (pieces*weights[:, 0].float()[None, :, None, :]).sum(-1).to(value.dtype)


class FsmnVector:
    def __init__(self, nano):
        self.layers = []
        self.operation = vector_cross_correlation
        for name, layer in nano.audio_encoder.named_modules():
            if not isinstance(layer, torch.nn.Conv1d) or not name.endswith('fsmn_block'):
                continue
            if (layer.groups != 512 or layer.in_channels != 512 or layer.out_channels != 512
                    or layer.kernel_size != (11,) or layer.bias is not None
                    or layer.padding != (0,) or layer.stride != (1,) or layer.dilation != (1,) or layer.training):
                raise ValueError('Unexpected frozen FSMN contract: '+name)
            weights = layer.weight.detach().half().float()
            self.layers.append((layer, weights))
        if len(self.layers) != 70:
            raise ValueError('Expected exactly 70 original FSMN Conv1d layers')
        torch.npu.synchronize()

    @contextmanager
    def bind(self, enabled=False):
        saved = []
        try:
            if enabled:
                if not torch.is_autocast_enabled('npu') or torch.get_autocast_dtype('npu') != torch.float16:
                    raise ValueError('FSMN vector requires original NPU FP16 autocast')
                for layer, weights in self.layers:
                    saved.append((layer, 'forward' in layer.__dict__, layer.__dict__.get('forward')))
                    def forward(value, _weights=weights):
                        typed = value.to(torch.float16)
                        with torch.autocast('npu', enabled=False):
                            return self.operation(typed, _weights)
                    layer.forward = forward
            yield
        finally:
            for layer, existed, original in reversed(saved):
                if existed:
                    layer.forward = original
                else:
                    layer.__dict__.pop('forward', None)
