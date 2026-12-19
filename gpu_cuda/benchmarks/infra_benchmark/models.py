"""DAE 目标说话人提取与 Fun-ASR 识别模型的加载封装。

``DAEModel`` 接收 16 kHz 混音和唤醒词，输出目标说话人的波形；
``FunASRModel`` 再将该内存波形转成文本。二者均在管线创建时常驻 GPU，避免临时 WAV
文件和逐样本加载开销。
"""

from __future__ import annotations

import copy
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


class DAEModel:
    """Load DAE/KCE and extract a keyword-conditioned target waveform.

    ``mix`` is a mono 16 kHz float32 array. ``keyword_tensors``
    converts wake text to phoneme ids; ``infer`` returns a ``[B, samples]``
    tensor that is handed to rejection and ASR without a temporary WAV file.
    """

    def __init__(
        self,
        project_root: Path,
        release_root: Path,
        checkpoint: Path,
        device: torch.device,
        grouped_subbands: bool = False,
    ) -> None:
        for name, path in {
            "DAE release": release_root,
            "DAE checkpoint": checkpoint,
            "DAE config": release_root / "backbone.yaml",
            "KCE checkpoint": release_root / "kce_epoch9.pt",
            "KCE config": release_root / "model.yaml",
            "KCE frontend config": release_root / "kce_data.yaml",
            "phoneme vocabulary": release_root / "phoneme2int.txt",
        }.items():
            if not path.exists():
                raise FileNotFoundError(f"{name} not found: {path}")

        sys.path.insert(0, str(project_root))
        sys.path.insert(0, str(project_root / "kce/src"))
        from g2p_en import G2p
        from g2p_zh_en.g2p_zh_en import G2P
        from wesep.models import get_model

        started = time.perf_counter()
        config_path = release_root / "backbone.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config = copy.deepcopy(config)
        # 发布的主权重不含冻结 KCE backbone，因此在 YAML 中补齐本地 KCE 文件路径。
        asr = config["model_args"]["tse_model"]["asr_encoder"]
        asr["checkpoint_path"] = str((release_root / "kce_epoch9.pt").resolve())
        asr["model_config_path"] = str((release_root / "model.yaml").resolve())
        asr["frontend_config_path"] = str((release_root / "kce_data.yaml").resolve())
        asr["backbone_freeze"] = True
        model = get_model(config["model"]["tse_model"])(
            **config["model_args"]["tse_model"]
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("models", [state])[0]
        current = model.state_dict()
        # 名称和形状匹配的分离器权重从主 checkpoint 加载；KCE 子模块另行加载。
        compatible = {
            key: value
            for key, value in state.items()
            if not key.startswith("asr_encoder.tcasr_encoder.")
            and key in current
            and current[key].shape == value.shape
        }
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        self.model = model.to(device).eval()
        if grouped_subbands:
            from wesep.utils.inference_optimization import (
                enable_grouped_subband_inference,
            )

            enable_grouped_subband_inference(self.model)
        self.device = device
        self.load_seconds = time.perf_counter() - started
        self.load_stats = {
            "checkpoint_tensors": len(state),
            "loaded_tensors": len(compatible),
            "missing_tensors": len(missing),
            "unexpected_tensors": len(unexpected),
        }
        self.vocab = self._load_vocab(release_root / "phoneme2int.txt")
        self.zh_g2p = G2P()
        self.en_g2p = G2p()

    @staticmethod
    def _load_vocab(path: Path) -> dict[str, int]:
        """Read ``phone integer_id`` pairs used by the packaged KCE model."""

        vocab: dict[str, int] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[1].lstrip("-").isdigit():
                vocab[fields[0]] = int(fields[1])
        return vocab

    def keyword_tensors(self, keyword: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert Chinese/English text to padded KCE ids and sequence length."""

        phones = (
            self.zh_g2p.g2p(language="zh-cn", text=keyword)
            if any("\u4e00" <= char <= "\u9fff" for char in keyword)
            else self.en_g2p(keyword)
        )
        phones = [str(phone) for phone in phones if str(phone).strip()]
        unknown = [phone for phone in phones if phone not in self.vocab]
        if unknown:
            raise ValueError(f"keyword phones absent from vocabulary: {unknown}")
        ids = torch.tensor(
            [[71] + [self.vocab[phone] for phone in phones] + [72]],
            dtype=torch.long,
            device=self.device,
        )
        lengths = torch.tensor([ids.shape[1]], dtype=torch.long, device=self.device)
        return ids, lengths

    @torch.inference_mode()
    def infer(self, mix: np.ndarray, keyword: str) -> torch.Tensor:
        """Extract a target waveform from the mixture using a keyword cue."""

        mix_tensor = torch.from_numpy(mix).unsqueeze(0).to(self.device)
        keyword_ids, keyword_lengths = self.keyword_tensors(keyword)
        output, _ = self.model(
            mix_tensor,
            None,
            {
                "data_type": "TC-ASR",
                "data": {
                    "kw_label": keyword_ids,
                    "kw_len": keyword_lengths,
                },
            },
        )
        return output


class FunASRModel:
    """Resident Fun-ASR wrapper with vLLM and PyTorch backends.

    The default submission path uses ``AutoModelVLLM`` and applies
    ``torch.compile`` only to its ``audio_encoder``. The language-model engine
    and audio adaptor remain under vLLM control. If requested, initialization
    failures fall back to the regular FunASR ``AutoModel`` and are exposed in
    ``runtime_info`` instead of being hidden.
    """

    def __init__(
        self,
        model_root: Path,
        device: str,
        max_new_tokens: int,
        backend: str = "pytorch",
        compile_audio_encoder: bool = False,
        compile_mode: str = "reduce-overhead",
        gpu_memory_utilization: float = 0.12,
        max_model_len: int = 2048,
        dtype: str = "bf16",
        fallback_to_pytorch: bool = True,
    ) -> None:
        if not model_root.is_dir():
            raise FileNotFoundError(f"Fun-ASR model not found: {model_root}")
        if backend not in {"pytorch", "vllm"}:
            raise ValueError("ASR backend must be 'pytorch' or 'vllm'")
        if not 0 < gpu_memory_utilization <= 1:
            raise ValueError("vLLM gpu_memory_utilization must be in (0, 1]")
        if max_model_len < 1:
            raise ValueError("vLLM max_model_len must be positive")

        self.requested_backend = backend
        self.backend = backend
        self.compile_audio_encoder = compile_audio_encoder
        self.compile_mode = compile_mode
        self.audio_encoder_compiled = False
        self.fallback_reason: str | None = None
        self.max_new_tokens = max_new_tokens
        started = time.perf_counter()
        try:
            if backend == "vllm":
                self._load_vllm(
                    model_root,
                    device,
                    dtype,
                    gpu_memory_utilization,
                    max_model_len,
                )
            else:
                self._load_pytorch(model_root, device)
        except Exception as error:
            if backend != "vllm" or not fallback_to_pytorch:
                raise
            # vLLM 不可用时保留原异常原因，并切换到接口相同的 PyTorch 实现。
            self.fallback_reason = f"{type(error).__name__}: {error}"
            warnings.warn(
                "vLLM initialization failed; falling back to PyTorch: "
                f"{self.fallback_reason}",
                RuntimeWarning,
                stacklevel=2,
            )
            self.model = None
            torch.cuda.empty_cache()
            self.backend = "pytorch"
            self.audio_encoder_compiled = False
            self._load_pytorch(model_root, device)
        self.load_seconds = time.perf_counter() - started

    def _load_pytorch(self, model_root: Path, device: str) -> None:
        """Load the standard FunASR backend for explicit use or fallback."""

        from funasr import AutoModel

        self.model = AutoModel(
            model=str(model_root),
            hub="hf",
            trust_remote_code=True,
            remote_code="./model.py",
            device=device,
            disable_update=True,
            disable_pbar=True,
        )

    def _load_vllm(
        self,
        model_root: Path,
        device: str,
        dtype: str,
        gpu_memory_utilization: float,
        max_model_len: int,
    ) -> None:
        """Load vLLM and optionally wrap only the audio encoder with compile."""

        from funasr.auto.auto_model_vllm import AutoModelVLLM

        self.model = AutoModelVLLM(
            model=str(model_root),
            hub="hf",
            device=device,
            dtype=dtype,
            tensor_parallel_size=1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=False,
        )
        if self.compile_audio_encoder:
            # 仅编译音频编码器，避免将 vLLM 管理的解码引擎和 adaptor 纳入图编译。
            engine = getattr(self.model, "_engine", None)
            audio_encoder = getattr(engine, "audio_encoder", None)
            if audio_encoder is None:
                raise RuntimeError("AutoModelVLLM does not expose _engine.audio_encoder")
            engine.audio_encoder = torch.compile(
                audio_encoder,
                mode=self.compile_mode,
                dynamic=True,
            )
            self.audio_encoder_compiled = True

    def runtime_info(self) -> dict[str, Any]:
        """Return the requested/active backend and compile/fallback state."""

        return {
            "requested_backend": self.requested_backend,
            "active_backend": self.backend,
            "audio_encoder_compiled": self.audio_encoder_compiled,
            "compile_mode": self.compile_mode if self.audio_encoder_compiled else None,
            "fallback_reason": self.fallback_reason,
        }

    def infer(self, waveform: np.ndarray, language: str | None, itn: bool) -> str:
        """Decode one contiguous float32 waveform and return its text field."""

        audio = np.ascontiguousarray(waveform, dtype=np.float32)
        if self.backend == "vllm":
            output: list[dict[str, Any]] = self.model.generate(
                [audio],
                language=language,
                itn=itn,
                max_new_tokens=self.max_new_tokens,
                temperature=0.0,
            )
        else:
            # FunASR-Nano's ChatML adapter branches on paths and torch.Tensor.
            # A CPU tensor preserves the in-memory DAE-to-ASR handoff.
            output = self.model.generate(
                input=torch.from_numpy(audio),
                cache={},
                batch_size=1,
                language=language,
                itn=itn,
                max_new_tokens=self.max_new_tokens,
            )
        return str(output[0].get("text", ""))
