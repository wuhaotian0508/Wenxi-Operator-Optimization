"""Frozen-WavLM target-presence gate using raw and/or frozen-TSE speech."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavlm import (
    AttentiveStatisticsPooling, FrozenWavLMFrontend, lengths_to_mask,
)


class PersonaTSEPresenceGate(nn.Module):
    def __init__(self, wavlm_checkpoint: str | Path, *, branches: str = "raw_tse",
                 enrollment_reduction: str = "max", topk: int = 5) -> None:
        super().__init__()
        if branches not in {"raw_tse", "tse_only"}:
            raise ValueError("branches must be raw_tse or tse_only")
        if enrollment_reduction not in {"max", "mean", "topk_mean"}:
            raise ValueError("invalid enrollment_reduction")
        self.branches = branches
        self.enrollment_reduction = enrollment_reduction
        self.topk = int(topk)
        self.wavlm_frontend = FrozenWavLMFrontend(wavlm_checkpoint)
        self.shared_projection = nn.Sequential(
            nn.Linear(768, 128), nn.ReLU(), nn.Linear(128, 128),
        )
        number_of_scores = 2 if branches == "raw_tse" else 1
        self.score_projection = nn.Sequential(
            nn.Linear(number_of_scores, 128), nn.ReLU(),
        )
        self.pooling = AttentiveStatisticsPooling(128, 64)
        self.summary_score = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(257, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.wavlm_frontend.eval()
        return self

    def _reduce(self, similarity: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        similarity = similarity.masked_fill(~valid[:, None], -torch.inf)
        if self.enrollment_reduction == "max":
            return similarity.max(-1).values
        if self.enrollment_reduction == "topk_mean":
            k = min(self.topk, int(valid.sum(1).min()))
            return similarity.topk(k, dim=-1).values.mean(-1)
        value = similarity.masked_fill(~valid[:, None], 0)
        return value.sum(-1) / valid.sum(-1).clamp_min(1)[:, None]

    def _score(self, frames: torch.Tensor, enrollment: torch.Tensor,
               enrollment_valid: torch.Tensor) -> torch.Tensor:
        frames = F.normalize(self.shared_projection(frames), dim=-1)
        similarity = torch.bmm(frames, enrollment.transpose(1, 2))
        return self._reduce(similarity, enrollment_valid)

    def forward(self, mixture: torch.Tensor, extracted: torch.Tensor,
                lengths: torch.Tensor, enrollment: torch.Tensor,
                enrollment_lengths: torch.Tensor, *,
                enrollment_features: torch.Tensor | None = None,
                enrollment_feature_lengths: torch.Tensor | None = None,
                return_diagnostics=False):
        if self.branches == "raw_tse":
            # Raw and TSE waveforms have identical lengths; one frontend call is faster.
            paired = torch.cat([mixture, extracted], dim=0)
            paired_lengths = torch.cat([lengths, lengths], dim=0)
            paired_features, _, feature_lengths = self.wavlm_frontend(
                paired, paired_lengths
            )
            raw_features, tse_features = paired_features.chunk(2, dim=0)
            raw_lengths, tse_lengths = feature_lengths.chunk(2, dim=0)
            if not torch.equal(raw_lengths, tse_lengths):
                raise RuntimeError("raw/TSE WavLM time bases differ")
        else:
            tse_features, _, tse_lengths = self.wavlm_frontend(extracted, lengths)
            raw_features, raw_lengths = None, tse_lengths
        if enrollment_features is None:
            enrollment_features, _, enrollment_feature_lengths = self.wavlm_frontend(
                enrollment, enrollment_lengths
            )
        elif enrollment_feature_lengths is None:
            enrollment_feature_lengths = torch.full(
                (enrollment_features.shape[0],), enrollment_features.shape[1],
                dtype=torch.long, device=enrollment_features.device,
            )
        enrollment_match = F.normalize(
            self.shared_projection(enrollment_features), dim=-1
        )
        enrollment_valid = lengths_to_mask(
            enrollment_feature_lengths, enrollment_features.shape[1]
        )
        tse_score = self._score(tse_features, enrollment_match, enrollment_valid)
        scores = [tse_score]
        raw_score = None
        if self.branches == "raw_tse":
            assert raw_features is not None
            raw_score = self._score(raw_features, enrollment_match, enrollment_valid)
            scores = [raw_score, tse_score]
        frame_scores = torch.stack(scores, dim=-1)
        valid = lengths_to_mask(tse_lengths, tse_features.shape[1])
        frames = self.score_projection(frame_scores)
        summary, weights = self.pooling(frames, valid)
        global_score = self.summary_score(summary)
        logit = self.classifier(torch.cat([summary, global_score], -1)).squeeze(-1)
        if return_diagnostics:
            return logit, {
                "raw_scores": raw_score, "tse_scores": tse_score,
                "pooling_weights": weights, "valid": valid,
            }
        return logit

    def gate_state_dict(self):
        return {k: v for k, v in self.state_dict().items()
                if not k.startswith("wavlm_frontend.")}

    def load_gate_state_dict(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [x for x in missing if not x.startswith("wavlm_frontend.")]
        if missing or unexpected:
            raise RuntimeError(f"state mismatch: missing={missing}, unexpected={unexpected}")
