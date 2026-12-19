"""Frozen small depthwise convolutions on CPU, with every transfer included.

This is an opt-in hardware placement experiment. It uses the original FP16
quantized operands and all eleven taps; complete model equality is mandatory.
"""
from contextlib import contextmanager

import torch


class EncoderConvCpu:
    def __init__(self, nano):
        self.layers = []
        self.metadata = []
        for name, module in nano.audio_encoder.named_modules():
            if not isinstance(module, torch.nn.Conv1d) or not name.endswith('fsmn_block'):
                continue
            if (module.kernel_size != (11,) or module.groups != 512
                    or module.in_channels != 512 or module.out_channels != 512
                    or module.bias is not None or module.training
                    or module.stride != (1,) or module.dilation != (1,)
                    or module.padding != (0,) or module.weight.device.type != 'npu'):
                raise ValueError('Unexpected original FSMN contract: '+name)
            weight = module.weight.detach().half().float().cpu()
            def forward(value, weight=weight):
                if value.ndim != 3 or value.shape[1] != 512:
                    raise ValueError('Expected original NCL input')
                device = value.device
                with torch.autocast('npu', enabled=False):
                    host = value.half().cpu().float()
                    output = torch.nn.functional.conv1d(host, weight, groups=512)
                    return output.half().to(device)
            self.layers.append((module, forward))
            self.metadata.append(dict(name=name, mode='cpu_fp32_with_original_half_operands',
                                      weight_shape=list(weight.shape), cpu_threads=torch.get_num_threads()))
        if len(self.layers) != 70:
            raise ValueError('Expected exactly70 original FSMN layers')
        torch.npu.synchronize()

    @contextmanager
    def bind(self, enabled=False):
        if enabled and (not torch.is_autocast_enabled('npu')
                        or torch.get_autocast_dtype('npu') != torch.float16):
            raise ValueError('Require original NPU FP16 autocast')
        replaced = []
        try:
            if enabled:
                for module, candidate in self.layers:
                    replaced.append((module, 'forward' in module.__dict__, module.__dict__.get('forward')))
                    module.forward = candidate
            yield
        finally:
            for module, existed, original in reversed(replaced):
                if existed:
                    module.forward = original
                else:
                    del module.forward
