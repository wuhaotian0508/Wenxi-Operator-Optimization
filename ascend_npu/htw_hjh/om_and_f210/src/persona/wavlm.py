"""Frozen WavLM frontend and attentive statistics pooling used by Persona."""

from pathlib import Path

import torch
import torch.nn as nn
import torchaudio


class FrozenWavLMFrontend(nn.Module):
    def __init__(self, checkpoint: str | Path) -> None:
        super().__init__()
        checkpoint = Path(checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"WavLM Base+ checkpoint not found: {checkpoint}")
        if checkpoint.name != "wavlm_base_plus.pth":
            raise ValueError("torchaudio expects checkpoint name wavlm_base_plus.pth")
        model = torchaudio.pipelines.WAVLM_BASE_PLUS.get_model(
            dl_kwargs={"model_dir": str(checkpoint.parent)})
        self.feature_extractor = model.feature_extractor
        self.feature_projection = model.encoder.feature_projection
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor, lengths: torch.Tensor):
        convolutional, output_lengths = self.feature_extractor(waveform, lengths)
        frontend = self.feature_projection(convolutional)
        if output_lengths is None:
            output_lengths = torch.full((waveform.shape[0],), frontend.shape[1],
                dtype=torch.long, device=waveform.device)
        return frontend, None, output_lengths


def lengths_to_mask(lengths: torch.Tensor, maximum: int) -> torch.Tensor:
    source = 'cpu' if lengths.device.type == 'npu' else lengths.device
    return torch.arange(maximum, device=source).to(lengths.device)[None] < lengths[:, None]


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, input_size: int = 128, attention_size: int = 64) -> None:
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(input_size, attention_size), nn.Tanh(),
                                       nn.Linear(attention_size, 1))

    def forward(self, frames: torch.Tensor, valid: torch.Tensor):
        logits = self.attention(frames).squeeze(-1).masked_fill(~valid, -torch.inf)
        weights = logits.softmax(dim=1)
        mean = (weights[..., None] * frames).sum(dim=1)
        second = (weights[..., None] * frames.square()).sum(dim=1)
        std = (second - mean.square()).clamp_min(1e-5).sqrt()
        return torch.cat([mean, std], dim=-1), weights
