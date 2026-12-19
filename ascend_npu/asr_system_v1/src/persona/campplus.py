"""One CAM++ implementation shared by caching, training, and deployment."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import torchaudio.compliance.kaldi as Kaldi


class CampPlusEncoder(nn.Module):
    def __init__(self, checkpoint: str | Path) -> None:
        super().__init__()
        try:
            from funasr.models.campplus.model import CAMPPlus
        except ImportError as exc:
            raise ImportError("CampPlusEncoder requires the evo-tse environment with FunASR") from exc
        self.model = CAMPPlus(
            feat_dim=80, embedding_size=192, growth_rate=32, bn_size=4,
            init_channels=128, config_str="batchnorm-relu", memory_efficient=True,
            output_level="segment",
        )
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def features(waveform: torch.Tensor) -> torch.Tensor:
        feature = Kaldi.fbank(
            waveform.unsqueeze(0).cpu(), num_mel_bins=80, sample_frequency=16000,
        )
        return feature - feature.mean(dim=0, keepdim=True)

    @staticmethod
    def features_batch(waveform: torch.Tensor) -> torch.Tensor:
        """Exact default Kaldi FBank for an equal-length CUDA batch.

        torchaudio's public compliance function selects a single channel, so the
        same operations are vectorized here over a leading batch dimension.
        """
        if waveform.ndim != 2 or waveform.shape[1] < 400:
            raise ValueError(f"expected equal-length waveforms [B,T>=400], got {tuple(waveform.shape)}")
        frames = waveform.unfold(1, 400, 160)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        previous = F.pad(frames, (1, 0), mode="replicate")[..., :-1]
        frames = frames - 0.97 * previous
        window = Kaldi._feature_window_function(
            Kaldi.POVEY, 400, 0.42, waveform.device, waveform.dtype
        )
        frames = F.pad(frames * window, (0, 112))
        spectrum = torch.fft.rfft(frames).abs().pow(2.0)
        mel, _ = Kaldi.get_mel_banks(
            80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0
        )
        mel = F.pad(mel.to(device=waveform.device, dtype=waveform.dtype), (0, 1))
        features = torch.matmul(spectrum, mel.T)
        features = features.clamp_min(torch.finfo(features.dtype).eps).log()
        return features - features.mean(dim=1, keepdim=True)

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.forward_waveforms(waveform, lengths)

    @torch.no_grad()
    def forward_waveforms(
        self, waveform: torch.Tensor, lengths: torch.Tensor, *, micro_batch_size: int = 64,
    ) -> torch.Tensor:
        """Extract exact CAMP++ embeddings with FBank and CAM++ both on GPU."""
        device = next(self.model.parameters()).device
        waveform = waveform.to(device, non_blocking=True)
        length_values = [int(value) for value in lengths.tolist()]
        groups: dict[int, list[int]] = {}
        for index, length in enumerate(length_values):
            groups.setdefault(length, []).append(index)
        result: list[torch.Tensor | None] = [None] * len(length_values)
        for length, indices in groups.items():
            for start in range(0, len(indices), micro_batch_size):
                positions = indices[start:start + micro_batch_size]
                position_tensor = torch.tensor(positions, device=device)
                equal_waveforms = waveform.index_select(0, position_tensor)[:, :length]
                encoded = self.model(self.features_batch(equal_waveforms))
                for index, value in zip(positions, encoded, strict=True):
                    result[index] = value
        if any(value is None for value in result):
            raise AssertionError("missing CAMPPlus output")
        return F.normalize(torch.stack(result), dim=-1)

    @torch.no_grad()
    def forward_features(
        self, features: list[torch.Tensor], *, micro_batch_size: int = 64,
    ) -> torch.Tensor:
        """Encode FBanks while batching only examples with equal frame counts.

        CAMPPlus segment pooling has no length mask, so padding unrelated feature
        lengths would change embeddings. Online enrollment duration buckets make
        exact batching possible without changing the feature definition.
        """
        if not features:
            return torch.empty(0, 192, device=next(self.model.parameters()).device)
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        device = next(self.model.parameters()).device
        groups: dict[int, list[int]] = {}
        for index, feature in enumerate(features):
            if feature.ndim != 2 or feature.shape[1] != 80:
                raise ValueError(
                    f"expected CAMPPlus feature [T,80], got {tuple(feature.shape)}"
                )
            groups.setdefault(int(feature.shape[0]), []).append(index)
        result: list[torch.Tensor | None] = [None] * len(features)
        for indices in groups.values():
            for start in range(0, len(indices), micro_batch_size):
                positions = indices[start:start + micro_batch_size]
                batch = torch.stack([features[index] for index in positions]).to(
                    device, non_blocking=True
                )
                encoded = self.model(batch)
                for index, value in zip(positions, encoded, strict=True):
                    result[index] = value
        if any(value is None for value in result):
            raise AssertionError("missing CAMPPlus output")
        return F.normalize(torch.stack(result), dim=-1)
