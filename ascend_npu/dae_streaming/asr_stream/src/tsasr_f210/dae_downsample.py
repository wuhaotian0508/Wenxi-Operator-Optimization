"""Env-driven separator temporal downsampling for the demo.

TSASR_DAE_DOWNSAMPLE=2  -> avg-pool the separator time axis x2, nearest upsample
TSASR_DAE_DOWNSAMPLE=1  -> exact path (default)

Installed by ResidentBackend at construction; also usable directly:

    from tsasr_f210.dae_downsample import install
    install(model, 2)
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def install(model, factor: int = 2):
    if factor <= 1:
        return None
    separator = model.dae.separator
    if getattr(separator, "_dae_downsample_factor", None):
        return separator
    original = separator.forward

    def patched(x, spk_embedding, nch=torch.tensor(1)):
        if x.shape[-1] < 2 * factor:
            return original(x, spk_embedding, nch)
        steps = x.shape[-1]
        pooled = steps - steps % factor
        x2 = F.avg_pool2d(x[..., :pooled], (1, factor))
        s2 = F.avg_pool2d(spk_embedding[..., :pooled], (1, factor))
        y2 = original(x2, s2, nch)
        return F.interpolate(y2, size=(y2.shape[-2], steps), mode="nearest")

    separator.forward = patched
    separator._dae_downsample_factor = factor
    separator._dae_downsample_original = original
    return separator


def uninstall(model):
    separator = model.dae.separator
    original = getattr(separator, "_dae_downsample_original", None)
    if original is not None:
        separator.forward = original
        separator._dae_downsample_factor = None


def factor_from_env() -> int:
    try:
        return max(1, int(os.environ.get("TSASR_DAE_DOWNSAMPLE", "1") or 1))
    except ValueError:
        return 1
