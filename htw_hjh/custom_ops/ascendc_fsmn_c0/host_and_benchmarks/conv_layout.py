"""Reversible FSMN convolution layout experiments, preserving all eleven taps.

An operator-screen pass does not qualify a mode: the runner additionally
requires exact encoder, prompt, logits, masks and raw generated tokens.
"""
from contextlib import contextmanager

import torch
import torch_npu


MODES = ('hw', 'wh', 'hw_half', 'wh_half', 'hw_pack', 'wh_pack',
         'hw_pack_input3', 'wh_pack_input3')


class EncoderConvLayout:
    def __init__(self, nano, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.layers = []
        self.metadata = []
        orientation = -2 if mode.startswith('hw') else -1
        for name, module in nano.audio_encoder.named_modules():
            if not isinstance(module, torch.nn.Conv1d) or not name.endswith('fsmn_block'):
                continue
            if (module.kernel_size != (11,) or module.groups != 512
                    or module.in_channels != 512 or module.out_channels != 512
                    or module.bias is not None or module.training
                    or module.stride != (1,) or module.dilation != (1,)
                    or module.padding != (0,) or module.weight.device.type != 'npu'):
                raise ValueError('Unexpected original FSMN contract: '+name)
            weight = module.weight.detach().unsqueeze(orientation)
            if 'half' in mode or 'pack' in mode:
                weight = weight.half()
            if 'pack' in mode:
                weight = torch_npu.npu_format_cast(weight, 4)

            def forward(value, weight=weight, orientation=orientation):
                if value.ndim != 3 or value.shape[1] != 512:
                    raise ValueError('Expected original NCL FSMN input')
                value = value.unsqueeze(orientation)
                if 'input3' in self.mode:
                    value = torch_npu.npu_format_cast(value, 3)
                return torch.nn.functional.conv2d(value, weight, groups=512).squeeze(orientation)

            self.layers.append((module, forward))
            self.metadata.append(dict(name=name, mode=mode,
                                      prepared_dtype=str(weight.dtype),
                                      prepared_shape=list(weight.shape),
                                      prepared_format=torch_npu.get_npu_format(weight)))
        if len(self.layers) != 70:
            raise ValueError('Expected exactly70 original FSMN convolutions')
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
