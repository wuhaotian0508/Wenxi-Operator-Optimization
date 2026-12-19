"""Frozen official ReDimNet2 speaker encoder."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from redimnet2.redimnet2 import ReDimNet2Wrap


class ReDimNetEncoder(nn.Module):
    def __init__(self, checkpoint: str | Path) -> None:
        super().__init__()
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        if set(state) != {"model_config", "state_dict"}:
            raise ValueError("unexpected ReDimNet2 checkpoint format")
        self.model = ReDimNet2Wrap(**state["model_config"])
        self.model.load_state_dict(state["state_dict"], strict=True)
        self.model.eval().requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.inference_mode()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.model(waveform), dim=-1)
