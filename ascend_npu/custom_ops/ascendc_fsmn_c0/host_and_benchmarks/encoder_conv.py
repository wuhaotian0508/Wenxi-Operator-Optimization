"""Idle-prepared FP16 weights for the encoder's original 70 FSMN Conv1d ops.

Keep the original Conv1d forward, padding, groups and accumulation. The
baseline casts these frozen FP32 weights under NPU FP16 autocast. Prepare
that same cast once, so no new kernels or alternative convolution equations
are introduced. Encoder half-weights never apply to KCE or Presence.
"""
from contextlib import contextmanager

import torch


class EncoderConvWeights:
    def __init__(self, nano):
        self.weights = []
        self.metadata = []
        for name, module in nano.audio_encoder.named_modules():
            if not isinstance(module, torch.nn.Conv1d) or not name.endswith('fsmn_block'):
                continue
            if (module.kernel_size != (11,) or module.groups != 512 or module.in_channels != 512
                    or module.out_channels != 512 or module.bias is not None or module.training
                    or module.stride != (1,) or module.dilation != (1,) or module.padding != (0,)):
                raise ValueError('Unexpected frozen FSMN convolution contract: '+name)
            original = module.weight
            if original.device.type != 'npu':
                raise ValueError('Explicit NPU encoder required')
            half = torch.nn.Parameter(original.detach().to(torch.float16), requires_grad=False)
            self.weights.append((module, original, half))
            self.metadata.append(dict(name=name, original_dtype=str(original.dtype),
                                      candidate_dtype=str(half.dtype), shape=list(original.shape)))
        if len(self.weights) != 70:
            raise ValueError('Expected exactly 70 original FSMN Conv1d layers')
        torch.npu.synchronize()

    @contextmanager
    def bind(self, enabled=False):
        if enabled and (not torch.is_autocast_enabled('npu') or torch.get_autocast_dtype('npu') != torch.float16):
            raise ValueError('Prepared Conv weights require the original NPU FP16 autocast context')
        try:
            for module, original, half in self.weights:
                module.weight = half if enabled else original
            yield
        finally:
            for module, original, _ in self.weights:
                module.weight = original
