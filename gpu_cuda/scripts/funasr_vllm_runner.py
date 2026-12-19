#!/usr/bin/env python3
"""F4 FunASR entry point: vLLM is mandatory and audio encoder compile is on."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path

import torch


def configure_max_speed_runtime() -> None:
    """Enable backend-level inference kernels used by the F4 deployment path.

    These switches are process-local and do not change checkpoint values.  SDPA
    still chooses the valid FlashAttention, memory-efficient, or math kernel for
    the actual shape and mask at runtime.
    """
    os.environ.setdefault("FORMER_USE_SDPA", "1")
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    for name in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_math_sdp"):
        setter = getattr(torch.backends.cuda, name, None)
        if setter is not None:
            setter(True)


def disable_ctc_timestamps(engine) -> None:
    """Keep the post-construction guard for engines exposing optional CTC fields."""
    for name in ("ctc_decoder", "ctc", "ctc_tokenizer"):
        if hasattr(engine, name):
            setattr(engine, name, None)


@contextmanager
def funasr_without_ctc(model_dir: str):
    """Prevent FunASR from constructing timestamp-only CTC components.

    FunASR's vLLM engine discovers optional CTC modules from ``config.yaml``.
    F4 never requests timestamps, so removing those keys while the model is
    constructed avoids allocating the decoder/tokenizer and avoids loading
    their checkpoint tensors.  The patch is process-local and restored before
    returning to callers.
    """
    from omegaconf import OmegaConf

    original_load = OmegaConf.load
    config_path = os.path.abspath(os.path.join(model_dir, "config.yaml"))

    def load_without_ctc(path, *args, **kwargs):
        config = original_load(path, *args, **kwargs)
        try:
            loaded_path = os.path.abspath(os.fspath(path))
        except TypeError:
            loaded_path = ""
        if loaded_path == config_path:
            for key in (
                "ctc_decoder",
                "ctc_decoder_conf",
                "ctc_conf",
                "ctc_vocab_size",
            ):
                config.pop(key, None)
            dataset_conf = config.get("dataset_conf")
            if dataset_conf is not None:
                dataset_conf.pop("ctc_tokenizer", None)
                dataset_conf.pop("ctc_tokenizer_conf", None)
        return config

    OmegaConf.load = load_without_ctc
    try:
        yield
    finally:
        OmegaConf.load = original_load


def build_model(model_dir: str, device: str = "cuda:0", tensor_parallel_size: int = 1):
    configure_max_speed_runtime()
    try:
        from funasr.auto.auto_model_vllm import AutoModelVLLM
    except ImportError as exc:
        raise RuntimeError(
            "F4 requires FunASR AutoModelVLLM; install requirements-vllm.txt in this environment"
        ) from exc
    with funasr_without_ctc(model_dir):
        model = AutoModelVLLM(
            model=model_dir,
            hub="hf",
            device=device,
            dtype="bf16",
            tensor_parallel_size=tensor_parallel_size,
            enforce_eager=False,
        )
    engine = getattr(model, "_engine", None)
    if engine is None or not hasattr(engine, "audio_encoder"):
        raise RuntimeError("F4 vLLM model does not expose audio_encoder for compilation")
    disable_ctc_timestamps(engine)
    engine.audio_encoder = torch.compile(
        engine.audio_encoder,
        mode="reduce-overhead",
        dynamic=True,
    )
    model.f4_backend = "vllm"
    model.f4_audio_encoder_compiled = True
    model.f4_ctc_timestamps_disabled = True
    model.f4_ctc_components_loaded = any(
        getattr(engine, name, None) is not None
        for name in ("ctc_decoder", "ctc", "ctc_tokenizer")
    )
    if model.f4_ctc_components_loaded:
        raise RuntimeError("F4 CTC removal failed: timestamp modules were constructed")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    args = parser.parse_args()
    model = build_model(args.model, args.device, args.tensor_parallel_size)
    print({
        "backend": model.f4_backend,
        "audio_encoder_compiled": model.f4_audio_encoder_compiled,
        "ctc_timestamps_disabled": model.f4_ctc_timestamps_disabled,
        "ctc_components_loaded": model.f4_ctc_components_loaded,
        "torch": torch.__version__,
    })


if __name__ == "__main__":
    main()
