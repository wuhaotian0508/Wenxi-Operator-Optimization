"""Explicit accelerator selection; never silently fall back to CPU."""
import torch
import os
from pathlib import Path


class CpuReference:
    """Explicit reference backend, never an accelerator fallback."""

    @staticmethod
    def empty_cache():
        pass


def accelerator(device):
    kind = str(device).split(':')[0]
    if kind == 'npu':
        import torch_npu  # registers the NPU device with PyTorch
        backend = torch.npu
    elif kind == 'cuda':
        backend = torch.cuda
    elif kind == 'cpu':
        return CpuReference()
    else:
        raise ValueError('F210 requires cuda:N, npu:N, or explicit cpu reference')
    if not backend.is_available():
        raise RuntimeError(f'{kind} is unavailable; check driver and runtime environment')
    if kind == "npu":
        cache = Path(os.environ.get('TSASR_OP_CACHE',
            str(Path(__file__).resolve().parents[2] / 'output/f210/op_cache')))
        cache.mkdir(parents=True, exist_ok=True)
        backend.set_option({'ACL_OP_COMPILER_CACHE_MODE': 'enable',
                            'ACL_OP_COMPILER_CACHE_DIR': str(cache)})
        backend.set_compile_mode(jit_compile=False)
    backend.set_device(device)
    if kind == "npu":
        backend.manual_seed_all(torch.initial_seed())
    return backend
