"""Original ReDimNet neural inference through static Ascend graphs."""
import json
import hashlib
from pathlib import Path
import torch
from torch import nn
from .acl_model import OmModel


class OmRedimEncoder(nn.Module):
    def __init__(self, original, manifest, checkpoint):
        super().__init__()
        if original.model.pad_right_samples not in (None, 0):
            raise ValueError('Static ReDim export requires the original unpadded frontend')
        self.frontend = original.model.spec
        self.original = original
        manifest = Path(manifest).resolve()
        config = json.loads(manifest.read_text())
        if config.get('validation_status') != 'passed':
            raise ValueError('ReDim manifest has not passed numerical validation')
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != config['checkpoint_sha256']:
            raise ValueError('Compiled ReDim graphs do not match the original checkpoint')
        self.graphs = {}
        try:
            for frames, relative in config['graphs'].items():
                self.graphs[int(frames)] = OmModel(manifest.parent / relative, manage_runtime=False)
        except Exception:
            self.close()
            raise

    @torch.inference_mode()
    def forward(self, waveform):
        # Retain the checkpoint's CPU spectral frontend. Independent batch
        # elements use the same frozen B=1 graph; no temporal splitting occurs.
        frames = {24000: 149, 32000: 199}.get(waveform.shape[-1])
        if frames not in self.graphs:
            # Shapes intentionally excluded from the validated static manifest
            # retain the original adapted NPU network, never a CPU network.
            return self.original(waveform)
        with torch.autocast('npu', enabled=False):
            features = self.frontend(waveform).float()
            frames = features.shape[-1]
            if frames not in self.graphs:
                raise ValueError(f'No compiled original ReDim graph for {frames} frames')
            graph = self.graphs[frames]
            return torch.cat([graph.run_tensors([piece.contiguous()])[0]
                              for piece in features.split(1)], dim=0)

    def close(self):
        for graph in self.graphs.values():
            graph.close()

