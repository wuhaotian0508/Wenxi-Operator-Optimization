#!/usr/bin/env python3
"""Export only the frozen original ReDimNet neural network (no spectral frontend)."""
import json
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from persona.redimnet import ReDimNetEncoder
from persona.audio import fixed_length, load_audio_numpy
from tsasr_f210.npu_ops import replace_group_norm, replace_batch_norm, freeze_presence_ops


class NeuralRedim(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.pool = model.pool
        self.bn = model.bn
        self.linear = model.linear
        self.bn2 = model.bn2
        self.before_pool_offset = model.before_pool_offset

    def forward(self, features):
        value = features.unsqueeze(1) if features.ndim == 3 else features
        value = self.backbone(value)
        if value.ndim == 4:
            batch, channels, frequencies, frames = value.shape
            value = value.reshape(batch, channels * frequencies, frames)
        if self.before_pool_offset is not None:
            value = value[:, :, self.before_pool_offset:]
        value = self.linear(self.bn(self.pool(value)))
        if self.bn2 is not None:
            value = self.bn2(value)
        return F.normalize(value, dim=-1)


class StaticNearest(nn.Module):
    """Integer nearest expansion without the unsupported 3D Resize operator."""
    def __init__(self, factor):
        super().__init__()
        self.factor = int(factor)
        if self.factor != factor:
            raise ValueError('Expected integer temporal upsampling')

    def forward(self, value):
        batch, channels, frames = value.shape
        return value.unsqueeze(-1).expand(batch, channels, frames, self.factor).reshape(
            batch, channels, frames * self.factor)


def replace_resize(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Upsample):
            if child.mode != 'nearest':
                raise ValueError('Unexpected interpolation mode')
            setattr(module, name, StaticNearest(child.scale_factor))
        else:
            replace_resize(child)


def main():
    torch.set_num_threads(2)
    directory = Path('output/f210/redim')
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = Path('model/presence/redimnet2_b6_cnc2_lm.pt')
    encoder = ReDimNetEncoder(checkpoint).eval()
    manifest = dict(scope='Original frozen ReDimNet; original spectral frontend',
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    graphs={'149': 'enrollment.om', '199': 'command_precise.om'})
    manifest['validation_status'] = 'incomplete'
    (directory / 'candidate_manifest.json').write_text(json.dumps(manifest, indent=2))
    report = dict(scope='original frozen F210 ReDimNet neural graph', exports=[])
    for name, path, length in [
        ('enrollment', 'output/f210/cpu_dae_enroll_A_listen.wav', 24000),
        ('command', 'output/f210/cpu_dae_command_B_listen.wav', 32000),
    ]:
        waveform = torch.from_numpy(fixed_length(load_audio_numpy(Path(path)), length))[None]
        with torch.inference_mode():
            expected = encoder(waveform)
            features = encoder.model.spec(waveform)
        neural = NeuralRedim(encoder.model).eval()
        replace_group_norm(neural)
        replace_batch_norm(neural)
        freeze_presence_ops(neural)
        replace_resize(neural)
        with torch.inference_mode():
            actual = neural(features)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-3)
        target = directory / (name + '.onnx')
        started = time.perf_counter()
        with torch.inference_mode():
            torch.onnx.export(neural, features, str(target), input_names=['features'],
                output_names=['embedding'], opset_version=14)
        np.savez(directory / (name + '_reference.npz'), features=features.numpy(), embedding=expected.numpy())
        row = dict(name=name, shape=list(features.shape), seconds=time.perf_counter()-started,
                   max_abs_folding_error=float((actual - expected).abs().max()), path=str(target))
        report['exports'].append(row)
        (directory / 'export_report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(row), flush=True)
    report['status'] = 'passed'
    (directory / 'export_report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
