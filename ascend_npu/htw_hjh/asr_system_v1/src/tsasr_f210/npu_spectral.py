"""Explicit host FFT boundary for the original BSRNN on Ascend 310B.

Complex spectra stay on the host; the learned bottleneck, separator and mask
networks stay on the accelerator. No model weights or separation equations change.
"""
import types
import torch
from torch import nn


class HostFrontend(nn.Module):
    """Keep the original spectral frontend and its buffers on CPU."""
    def __init__(self, frontend):
        super().__init__()
        self.frontend = frontend.cpu()

    def forward(self, value):
        return self.frontend(value.cpu().float()).to(value.device)


def adapt_presence_models(persona, campplus, redimnet):
    from .npu_ops import replace_group_norm, replace_linear, replace_batch_norm, freeze_presence_ops
    for model in [persona, campplus, redimnet]:
        replace_group_norm(model)
        replace_linear(model)
        replace_batch_norm(model)
        freeze_presence_ops(model)
    frontend = campplus.features_batch
    campplus.features_batch = lambda waveform: frontend(waveform.cpu().float()).to(waveform.device)
    redimnet.model.spec = HostFrontend(redimnet.model.spec)


def adapt_dae_spectral(model):
    device = next(model.parameters()).device
    original_stft = model.forward_stft
    original_split = model.forward_band_split
    original_istft = model.forward_istft
    original_frontend = model.asr_encoder.frontend

    def frontend(waveform, **kwargs):
        return original_frontend(waveform.cpu(), **kwargs).to(device)

    model.asr_encoder.frontend = frontend

    def stft(self, waveform):
        return original_stft(waveform.cpu())

    def split(self, spectrum):
        bands, mixture = original_split(spectrum)
        return [band.to(device) for band in bands], mixture

    def mask(self, separated, mixture):
        batch = separated.shape[0]
        estimates = []
        # One host transfer for all masks rather than one per frequency band.
        masks = [network(separated[:, i]).view(
            batch * self.nch, 2, 2, self.band_width[i], -1)
            for i, network in enumerate(self.mask)]
        packed = torch.cat([value.flatten() for value in masks]).cpu()
        offset = 0
        for value, spectrum in zip(masks, mixture):
            count = value.numel()
            value = packed[offset:offset + count].view(value.shape)
            offset += count
            value = value[:, 0] * torch.sigmoid(value[:, 1])
            real, imag = value[:, 0], value[:, 1]
            estimates.append(torch.complex(
                spectrum.real * real - spectrum.imag * imag,
                spectrum.real * imag + spectrum.imag * real))
        return torch.cat(estimates, 1)

    def istft(self, waveform, spectrum):
        return original_istft(waveform.cpu(), spectrum).to(device)

    if model.residual_gate is not None or model.target_presence_gate is not None:
        raise ValueError('Host spectral boundary requires the original ungated F210 DAE')
    for name, function in [('forward_stft', stft), ('forward_band_split', split),
                           ('forward_mask', mask), ('forward_istft', istft)]:
        setattr(model, name, types.MethodType(function, model))
    return model
