"""Optional GTCRN speech-enhancement front-end for DAE-TSE."""
from pathlib import Path
import torch
import torch.nn as nn

from gtcrn.gtcrn import GTCRN


class GTCRNPreEnhance(nn.Module):
    def __init__(self, base_model, checkpoint, trainable=False, n_fft=512, hop=256):
        super().__init__()
        self.base_model = base_model
        self.gtcrn = GTCRN()
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        state = state.get("model", state)
        self.gtcrn.load_state_dict(state, strict=True)
        self.n_fft, self.hop = n_fft, hop
        self.trainable = bool(trainable)
        for p in self.gtcrn.parameters():
            p.requires_grad_(self.trainable)
        if not self.trainable:
            self.gtcrn.eval()

    def train(self, mode=True):
        super().train(mode)
        if not self.trainable:
            self.gtcrn.eval()
        return self

    def enhance(self, wav):
        if wav.ndim != 2:
            raise ValueError(f"GTCRN expects (B,T), got {tuple(wav.shape)}")
        length = wav.shape[-1]
        window = torch.hann_window(self.n_fft, device=wav.device, dtype=wav.dtype).pow(0.5)
        spec = torch.stft(wav, self.n_fft, self.hop, self.n_fft, window, return_complex=False)
        if self.trainable:
            enhanced_spec = self.gtcrn(spec)
            enhanced_spec = torch.view_as_complex(enhanced_spec.contiguous())
            out = torch.istft(enhanced_spec, self.n_fft, self.hop, self.n_fft, window, length=length)
        else:
            with torch.no_grad():
                enhanced_spec = self.gtcrn(spec)
                enhanced_spec = torch.view_as_complex(enhanced_spec.contiguous())
                out = torch.istft(enhanced_spec, self.n_fft, self.hop, self.n_fft, window, length=length)
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(self, wav_input, spk_emb_input, additional_input=None):
        if additional_input is None:
            additional_input = {}
        enhanced_mix = self.enhance(wav_input)
        additional = dict(additional_input)
        data = dict(additional.get("data", {}))
        if "mix_enroll" in data:
            data["mix_enroll"] = self.enhance(data["mix_enroll"])
        additional["data"] = data
        return self.base_model(enhanced_mix, spk_emb_input, additional)
