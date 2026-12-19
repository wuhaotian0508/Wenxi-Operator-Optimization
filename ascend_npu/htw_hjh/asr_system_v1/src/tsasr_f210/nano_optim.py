"""Optional Nano/Qwen optimizations adapted from caibinghao's runner.

Every optimization is opt-in through an environment variable.  The default
path remains the validated F210 implementation; callers can enable one item at
a time and compare tokens/CER before making it a board profile default.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch


def prepack_qwen_weights(model) -> int:
    """Pre-format normal and optionally packed projections once for matmul."""
    import torch_npu
    from .npu_ops import NpuLinear, PackedLinear

    count = 0
    for module in model.modules():
        if isinstance(module, (NpuLinear, PackedLinear)) and not getattr(module, "_nano_prepacked", False):
            module.weight = torch.nn.Parameter(
                torch_npu.npu_format_cast(module.weight.detach(), 29), requires_grad=False
            )
            module._nano_prepacked = True
            count += 1
    if count and hasattr(torch, "npu"):
        torch.npu.synchronize()
    return count


def prepack_audio_encoder_weights(nano) -> int:
    """Opt-in layout-only experiment on the native Nano acoustic encoder.

    The loader calls this separately from LLM prepack and reports its own
    count. Call after adapt_nano/optimize_nano, preferably before an optional
    encoder-OM replacement. Existing weight dtype/values and CTC/ASR paths are
    retained; both must nevertheless be validated on the device before use.
    """
    encoder = getattr(nano, "audio_encoder", None)
    if encoder is None:
        raise AttributeError("Nano model has no audio_encoder")
    return prepack_qwen_weights(encoder)


def install_decode_attention_variant(nano, *, joint_rotary=False, grouped_attention=False):
    """Lazily install the independent RoPE/GQA experiments, disabled by default."""
    if not joint_rotary and not grouped_attention:
        return 0
    from .nano_attention_variants import install_decode_attention_variant as install

    return install(nano, joint_rotary=joint_rotary, grouped_attention=grouped_attention)


class FusedRMS(torch.nn.Module):
    """Original parameters/epsilon, custom NPU kernel, reversible at idle boundaries."""
    def __init__(self, original, op=None):
        super().__init__()
        self.weight = original.weight
        self.variance_epsilon = original.variance_epsilon
        self.enabled = True
        self._nano_fused = True
        object.__setattr__(self, '_original_forward', original.forward)
        object.__setattr__(self, '_op', op)

    def forward(self, value):
        if not self.enabled:
            return self._original_forward(value)
        if (value.dtype != torch.float16 or self.weight.dtype != torch.float16
                or self.weight.ndim != 1 or value.ndim < 1
                or value.shape[-1] != self.weight.numel() or value.device != self.weight.device):
            raise ValueError('fused RMSNorm requires matching FP16 input and one-dimensional weight')
        op = self._op if self._op is not None else torch.ops.nano_perf.rms
        # Packed QKV slices may be strided; the custom kernel consumes ND rows.
        return op(value.contiguous(), self.weight, self.variance_epsilon)


def set_fused_rms_enabled(model, enabled: bool) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, FusedRMS):
            module.enabled = bool(enabled)
            count += 1
    return count


def apply_fused_rms(model, library: str | None = None) -> int:
    """Install caibinghao's fused RMSNorm kernel when ABI-compatible."""
    library = library or os.environ.get(
        "TSASR_NANO_FUSED_LIBRARY",
        str(Path(__file__).resolve().parents[2] / "runtime_assets/nano_fused/nano_fused_ops.so"),
    )
    path = Path(library).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Nano fused library not found: {path}")
    torch.ops.load_library(str(path))
    candidates = [(parent, name, child) for parent in list(model.modules())
                  for name, child in list(parent.named_children())
                  if child.__class__.__name__ == 'Qwen3RMSNorm'
                  and not getattr(child, '_nano_fused', False)]
    for _, _, child in candidates:
        if (child.weight.dtype != torch.float16 or child.weight.ndim != 1
                or child.weight.numel() % 16 or child.weight.numel() > 4096):
            raise ValueError('unsupported fused RMSNorm weight contract; model unchanged')
    count = 0
    for parent, name, child in candidates:
        setattr(parent, name, FusedRMS(child))
        count += 1
    return count


def install_encoder_om(model, path: str | Path):
    """Use the optional 64-frame Nano acoustic OM for short inputs."""
    from .nano_om import HybridOmEncoder

    encoder = getattr(model, "audio_encoder", None)
    if encoder is None:
        raise AttributeError("Nano model has no audio_encoder")
    replacement = HybridOmEncoder(encoder, Path(path).expanduser())
    model.audio_encoder = replacement
    return replacement
