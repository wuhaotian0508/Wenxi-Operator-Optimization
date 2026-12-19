"""Single-query F210 inference used by the competition workspace.

The implementation reproduces the frozen F210 route evaluated on DatasetA:

    keyword + wake/command audio -> KCE-conditioned DAE extraction
    -> ReDimNet2/CAM++/Persona presence fusion -> NULL or Nano beam-1/4 ASR

No label, split metadata, training, threshold search, or online update is used.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import yaml


SAMPLE_RATE = 16000


def _seed_model_construction() -> None:
    """Make direct F210 construction agree with the official entry point."""
    seed = int(os.environ.get("TSASR_SEED", "20260904"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_output(text: object) -> str:
    """Match the normalization used for the validated F210 CER."""
    value = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(char for char in value if char.isalnum())


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class F210ModelPaths:
    root: Path
    dae_config: Path
    kce_model_config: Path
    kce_frontend_config: Path
    phoneme_vocab: Path
    dae_checkpoint: Path
    kce_checkpoint: Path
    nano_dir: Path
    nano_lora: Path
    persona_checkpoint: Path
    wavlm_checkpoint: Path
    campplus_checkpoint: Path
    redimnet_checkpoint: Path
    calibrator: Path

    @classmethod
    def from_root(cls, root: Path) -> "F210ModelPaths":
        value = root.expanduser().resolve()
        return cls(
            root=value,
            dae_config=value / "dae/configs/dae_bsrnn.yaml",
            kce_model_config=value / "dae/configs/kce_model.yaml",
            kce_frontend_config=value / "dae/configs/kce_data.yaml",
            phoneme_vocab=value / "dae/configs/phoneme2int_extended.txt",
            dae_checkpoint=value / "dae/checkpoints/v6b_multisegment_s800_epoch1.pt",
            kce_checkpoint=value / "dae/checkpoints/kce_en30_resume_best.pt",
            nano_dir=value / "nano/Fun-ASR-Nano-2512",
            nano_lora=value / "nano/funasr_lora_dae_step1600.pt",
            persona_checkpoint=value / "presence/persona_best.pt",
            wavlm_checkpoint=value / "presence/wavlm_base_plus.pth",
            campplus_checkpoint=value / "presence/campplus_cn_common.bin",
            redimnet_checkpoint=value / "presence/redimnet2_b6_cnc2_lm.pt",
            calibrator=value / "presence/calibrator_redimnet_2s_campplus_persona.json",
        )

    def assets(self) -> dict[str, Path]:
        return {
            "dae_config": self.dae_config,
            "kce_model_config": self.kce_model_config,
            "kce_frontend_config": self.kce_frontend_config,
            "phoneme_vocab": self.phoneme_vocab,
            "dae_checkpoint": self.dae_checkpoint,
            "kce_checkpoint": self.kce_checkpoint,
            "nano_model": self.nano_dir / "model.pt",
            "nano_lora": self.nano_lora,
            "persona": self.persona_checkpoint,
            "wavlm": self.wavlm_checkpoint,
            "campplus": self.campplus_checkpoint,
            "redimnet": self.redimnet_checkpoint,
            "calibrator": self.calibrator,
        }


def _read_vocab(path: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1].lstrip("-").isdigit():
            result[fields[0]] = int(fields[1])
    if not result:
        raise ValueError(f"empty phoneme vocabulary: {path}")
    return result


@lru_cache(maxsize=256)
def _keyword_phones(text: str) -> tuple[str, ...]:
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        from g2p_zh_en.g2p_zh_en import G2P

        return tuple(G2P().g2p(language="zh-cn", text=text))
    from g2p_en import G2p

    return tuple(G2p()(text))


def _keyword_ids(text: str, vocab: dict[str, int]) -> tuple[list[int], list[str]]:
    ids: list[int] = []
    missing: list[str] = []
    for phone in (str(item).strip() for item in _keyword_phones(text)):
        if not phone or phone in {" ", "<unk>"}:
            continue
        if phone in vocab:
            ids.append(vocab[phone])
        elif phone + "1" in vocab:
            ids.append(vocab[phone + "1"])
        else:
            missing.append(phone)
    if not ids:
        raise ValueError(f"wake text produced no known phones: {text!r}; missing={missing}")
    return ids, missing


def _load_dae_audio(path: Path, target_rms: float = 0.1) -> torch.Tensor:
    waveform, rate = sf.read(str(path), dtype="float32", always_2d=True)
    value = np.asarray(waveform).mean(axis=1)
    if int(rate) != SAMPLE_RATE:
        old = np.arange(len(value), dtype=np.float64)
        new_length = round(len(value) * SAMPLE_RATE / int(rate))
        value = np.interp(
            np.linspace(0, max(0, len(value) - 1), new_length), old, value
        ).astype("float32")
    if value.size == 0:
        raise ValueError(f"empty audio: {path}")
    if target_rms > 0:
        rms = float(np.sqrt(np.mean(value * value) + 1e-12))
        value = value * (target_rms / max(rms, 1e-6))
    return torch.from_numpy(value.astype("float32"))


def _merge_nano_lora(model: torch.nn.Module, state: dict[str, torch.Tensor], *, rank: int = 16, alpha: int = 32) -> None:
    adapter_state = {key: value for key, value in state.items() if ".lora_" not in key}
    incompatible = model.load_state_dict(adapter_state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"unexpected Nano adapter keys: {incompatible.unexpected_keys[:8]}")
    lora_a = {key[:-7]: value for key, value in state.items() if key.endswith(".lora_A")}
    lora_b = {key[:-7]: value for key, value in state.items() if key.endswith(".lora_B")}
    if not lora_a or set(lora_a) != set(lora_b):
        raise RuntimeError("invalid Nano LoRA tensor pairs")
    scale = float(alpha) / float(rank)
    with torch.no_grad():
        for module_name in sorted(lora_a):
            module = model.get_submodule(module_name)
            if not isinstance(module, torch.nn.Linear):
                raise TypeError(f"LoRA target is not Linear: {module_name}")
            left = lora_a[module_name].to(module.weight.device, torch.float32)
            right = lora_b[module_name].to(module.weight.device, torch.float32)
            delta = (right @ left).mul_(scale).to(module.weight.dtype)
            if delta.shape != module.weight.shape:
                raise RuntimeError(f"LoRA shape mismatch for {module_name}")
            module.weight.add_(delta)


class F210TSASR:
    """Frozen F210 quality model with the user-selected 0.59 threshold."""

    def __init__(
        self,
        paths: F210ModelPaths,
        *,
        device: str = "cuda:0",
        threshold: float = 0.59,
        verify_sha256: bool = False,
        manifest_path: Path | None = None,
        _nano_wrapper: Any | None = None,
        lstm_manifest: Path | None = None,
        redim_manifest: Path | None = None,
        dae_load_mode: str | None = None,
        nano_num_beams: int | None = None,
        presence_parallel: str | None = None,
        reuse_dae_cue: bool | None = None,
    ) -> None:
        # ``run_test.load_model`` also seeds before construction.  Keep the
        # invariant here so direct library callers cannot silently instantiate
        # a numerically different F210 pipeline.
        _seed_model_construction()
        self.paths = paths
        from .device import accelerator
        self.accelerator = accelerator(device)
        self.device = torch.device(device)
        self.threshold = float(threshold)
        self.nano_num_beams = int(
            nano_num_beams if nano_num_beams is not None
            else os.environ.get("TSASR_NANO_NUM_BEAMS", "4")
        )
        if self.nano_num_beams not in {1, 4}:
            raise ValueError("nano_num_beams must be 1 or 4")
        self.presence_parallel = str(
            presence_parallel if presence_parallel is not None
            else os.environ.get("TSASR_PRESENCE_PARALLEL", "serial")
        ).lower()
        if self.presence_parallel not in {"serial", "cpu_npu", "npu_streams", "auto"}:
            raise ValueError("presence_parallel must be serial, cpu_npu, npu_streams, or auto")
        self.reuse_dae_cue = (
            bool(reuse_dae_cue) if reuse_dae_cue is not None
            else os.environ.get("TSASR_REUSE_DAE_CUE", "0") == "1"
        )
        self.dae_load_mode = dae_load_mode or os.environ.get("TSASR_DAE_LOAD_MODE", "standard")
        if self.dae_load_mode not in {"standard", "mmap"}:
            raise ValueError("dae_load_mode must be standard or mmap")
        self._verify_assets(verify_sha256, manifest_path)
        self.vocab = _read_vocab(paths.phoneme_vocab)
        self.calibrator = json.loads(paths.calibrator.read_text(encoding="utf-8"))
        expected_features = [
            "redimnet_2s_mean",
            "campplus_1s_mean",
            "campplus_1.5s_mean",
            "campplus_2s_mean",
            "persona_probability",
        ]
        if self.calibrator.get("features") != expected_features:
            raise ValueError("unexpected F210 presence calibrator feature order")
        self.cal_mean = torch.tensor(self.calibrator["mean"], dtype=torch.float32)
        self.cal_std = torch.tensor(self.calibrator["std"], dtype=torch.float32)
        self.cal_weight = torch.tensor(self.calibrator["weight"], dtype=torch.float32)
        self.cal_bias = float(self.calibrator["bias"])
        scratch_dir = os.environ.get("TSASR_SCRATCH_DIR")
        if scratch_dir:
            Path(scratch_dir).expanduser().mkdir(parents=True, exist_ok=True)
        self._scratch = tempfile.TemporaryDirectory(prefix="tsasr_f210_", dir=scratch_dir)

        self.dae = self._load_dae()
        self.persona = self._load_persona()
        from persona.campplus import CampPlusEncoder
        from persona.redimnet import ReDimNetEncoder

        self.campplus = CampPlusEncoder(paths.campplus_checkpoint).to(self.device).eval()
        self.redimnet = ReDimNetEncoder(paths.redimnet_checkpoint).to(self.device).eval()
        if self.device.type == "npu":
            from .npu_spectral import adapt_presence_models
            adapt_presence_models(self.persona, self.campplus, self.redimnet)
            selected_redim_manifest = redim_manifest or os.environ.get('TSASR_REDIM_MANIFEST')
            if selected_redim_manifest:
                from .om_redim import OmRedimEncoder
                self.redimnet = OmRedimEncoder(
                    self.redimnet, selected_redim_manifest, paths.redimnet_checkpoint
                )
        if _nano_wrapper is not None:
            if next(_nano_wrapper.model.parameters()).device != self.device:
                raise ValueError('Resident Nano wrapper device does not match F210')
            self.nano_wrapper = _nano_wrapper
        else:
            self.nano_wrapper = self._load_nano()
        selected_manifest = lstm_manifest
        if selected_manifest is None and self.device.type == 'npu':
            selected_manifest = os.environ.get('TSASR_LSTM_MANIFEST')
        if selected_manifest is not None:
            if self.device.type != 'npu':
                raise ValueError('OM LSTM requires an NPU device')
            from .om_lstm import replace_lstm
            self._om_lstm_pool = replace_lstm(self.dae, selected_manifest)

    def _verify_assets(self, verify_sha256: bool, manifest_path: Path | None) -> None:
        for name, path in self.paths.assets().items():
            if not path.is_file():
                raise FileNotFoundError(f"missing F210 asset {name}: {path}")
        if not verify_sha256:
            return
        if manifest_path is None:
            raise ValueError("manifest_path is required for SHA256 verification")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, path in self.paths.assets().items():
            spec = manifest["assets"][name]
            if path.stat().st_size != int(spec["size_bytes"]) or _sha256(path) != spec["sha256"]:
                raise ValueError(f"asset verification failed: {name}")

    def _load_dae(self) -> torch.nn.Module:
        from wesep.models import get_model

        cfg = yaml.safe_load(self.paths.dae_config.read_text(encoding="utf-8"))
        cfg = copy.deepcopy(cfg)
        encoder = cfg["model_args"]["tse_model"]["asr_encoder"]
        encoder["checkpoint_path"] = str(self.paths.kce_checkpoint)
        encoder["model_config_path"] = str(self.paths.kce_model_config)
        encoder["frontend_config_path"] = str(self.paths.kce_frontend_config)
        encoder["backbone_freeze"] = True
        model = get_model(cfg["model"]["tse_model"])(**cfg["model_args"]["tse_model"])
        state = torch.load(
            str(self.paths.dae_checkpoint) if self.dae_load_mode == "mmap" else self.paths.dae_checkpoint,
            map_location="cpu",
            weights_only=True,
            mmap=self.dae_load_mode == "mmap",
        )
        state = state.get("models", [state])[0]
        current = model.state_dict()
        compatible = {
            key: value for key, value in state.items()
            if not key.startswith("asr_encoder.tcasr_encoder.")
            and key in current and current[key].shape == value.shape
        }
        model.load_state_dict(compatible, strict=False)
        model = model.to(self.device).eval().requires_grad_(False)
        if self.device.type == "npu":
            from .npu_spectral import adapt_dae_spectral
            from .npu_ops import replace_group_norm, replace_linear
            adapt_dae_spectral(model)
            replace_group_norm(model)
            replace_linear(model)
        return model

    def _load_persona(self) -> torch.nn.Module:
        from persona.model import PersonaTSEPresenceGate

        checkpoint = torch.load(self.paths.persona_checkpoint, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]["model"]
        model = PersonaTSEPresenceGate(
            self.paths.wavlm_checkpoint,
            branches=cfg["branches"],
            enrollment_reduction=cfg.get("enrollment_reduction", "max"),
            topk=cfg.get("topk", 5),
        ).to(self.device).eval()
        model.load_gate_state_dict(checkpoint["gate"])
        return model.eval().requires_grad_(False)

    def _load_nano(self) -> Any:
        from funasr import AutoModel
        from transformers.modeling_utils import no_init_weights

        options = {}
        if self.device.type in {"npu", "cpu"}:
            options = {"device": "cpu", "llm_conf": {"llm_dtype": "fp32", "load_kwargs": {"attn_implementation": "eager"}}}
        else:
            options = {"device": str(self.device)}
        # The frozen base checkpoint covers every Nano parameter (verified by
        # the loader). Avoid initializing the large decoder before overwriting it.
        with no_init_weights():
            wrapper = AutoModel(model=str(self.paths.nano_dir), disable_update=True, **options)
        nano = wrapper.model
        state = torch.load(self.paths.nano_lora, map_location="cpu", weights_only=True)["asr"]
        if hasattr(nano, "_apply_lora_to_llm"):
            nano._apply_lora_to_llm({
                "freeze": True,
                "lora_conf": {
                    "r": 16,
                    "lora_alpha": 32,
                    "lora_dropout": 0.05,
                    "target_modules": ["q_proj", "v_proj"],
                },
            })
            incompatible = nano.load_state_dict(state, strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(f"unexpected Nano LoRA keys: {incompatible.unexpected_keys[:8]}")
            for name, parameter in nano.named_parameters():
                if "lora" in name.lower():
                    parameter.data = parameter.data.to(self.device)
        else:
            _merge_nano_lora(nano, state)
        if self.device.type == "npu":
            nano.llm.half()
            nano.llm_dtype = "fp16"
            nano.to(self.device)
            from .npu_ops import adapt_nano, optimize_nano, adapt_beam_search
            adapt_nano(nano)
            optimize_nano(nano)
            adapt_beam_search(nano.llm)
            wrapper.kwargs["device"] = str(self.device)
        nano.eval()
        nano.llm.config.use_cache = True
        self.accelerator.empty_cache()
        return wrapper

    def _condition(self, enrollment: torch.Tensor, text: str) -> tuple[dict[str, Any], list[int], list[str]]:
        ids, missing = _keyword_ids(text, self.vocab)
        labels = torch.tensor([[71] + ids + [72]], dtype=torch.long, device=self.device)
        lengths = torch.tensor([labels.shape[1]], dtype=torch.long, device=self.device)
        return {
            "data_type": "TC-ASR",
            "data": {"mix_enroll": enrollment, "kw_label": labels, "kw_len": lengths},
        }, ids, missing

    def _listen_file(self, name: str, waveform: torch.Tensor) -> Path:
        value = waveform.detach().float().cpu().numpy()
        if not np.isfinite(value).all():
            raise RuntimeError('F210 separation produced a non-finite waveform')
        maximum = float(np.max(np.abs(value))) if value.size else 0.0
        if maximum > 0.9:
            value = value * (0.9 / maximum)
        path = Path(self._scratch.name) / name
        sf.write(path, value, SAMPLE_RATE, subtype="PCM_16")
        return path

    @torch.inference_mode()
    def _separate_enrollment(self, wake_path: Path, text: str):
        started = time.perf_counter()
        enrollment = _load_dae_audio(wake_path).unsqueeze(0).to(self.device)
        condition_a, ids, missing = self._condition(enrollment, text)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "npu"):
            dae_output = self.dae(
                enrollment, enrollment, {**condition_a, 'return_cue': True}
            )
        if len(dae_output) == 3:
            estimate_a, _, cue = dae_output
        else:
            estimate_a, _ = dae_output
            cue = None
        self._last_enrollment_dae_seconds = time.perf_counter() - started
        return dict(waveform=enrollment, path=self._listen_file("enroll_A_listen.wav", estimate_a[0]),
                    ids=ids, missing=missing, cue=cue, rng_state=torch.get_rng_state())

    @torch.inference_mode()
    def prepare_enrollment(self, wake_path: Path, text: str):
        """Run the unchanged enrollment separation while the user speaks."""
        text = ''.join(str(text).split())
        _seed_model_construction()
        prepared = self._separate_enrollment(wake_path, text)
        if os.environ.get('TSASR_PREFETCH_PRESENCE') == '1':
            # Both frozen reference encoders are deterministic in eval mode.
            # Only move enrollment work; command windows remain unchanged.
            prepared['references'] = dict(
                path=prepared['path'], campplus=self._campplus_reference(prepared['path']),
                redimnet=self._redimnet_reference(prepared['path']),
                persona=self._persona_enrollment_features(prepared['path']))
            # The enrollment worker may run on a separate Python thread while
            # NPU kernels remain asynchronous. Do not publish cached tensors
            # until every reference encoder has completed.
            if self.device.type in {'npu', 'cuda'}:
                self.accelerator.synchronize()
            torch.set_rng_state(prepared['rng_state'])
        prepared['key'] = (_sha256(wake_path), text)
        self._prepared_enrollment = prepared

    @torch.inference_mode()
    def _extract(self, wake_path: Path, command_path: Path, text: str) -> tuple[Path, Path, list[int], list[str]]:
        started = time.perf_counter()
        prepared = getattr(self, '_prepared_enrollment', None)
        self._prepared_enrollment = None  # A prefetch is consumed exactly once.
        if prepared is not None and prepared['key'] == (_sha256(wake_path), text):
            torch.set_rng_state(prepared['rng_state'])
        else:
            prepared = self._separate_enrollment(wake_path, text)
        enrollment_seconds = float(getattr(self, '_last_enrollment_dae_seconds', 0.0))
        if prepared is not None and prepared.get('references') is not None:
            enrollment_seconds = float(getattr(self, '_last_enrollment_dae_seconds', enrollment_seconds))
        self._active_enrollment_references = prepared.get('references')
        enrollment = prepared['waveform']
        command = _load_dae_audio(command_path).unsqueeze(0).to(self.device)
        condition_b, _, _ = self._condition(enrollment, text)
        if prepared.get('cue') is not None and self.reuse_dae_cue:
            condition_b['cached_cue'] = prepared['cue']
        command_started = time.perf_counter()
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "npu"):
            estimate_b, _ = self.dae(command, enrollment, condition_b)
        command_seconds = time.perf_counter() - command_started
        self._last_extract_schedule = {
            "total_seconds": time.perf_counter() - started,
            "enrollment_dae_seconds": enrollment_seconds,
            "command_dae_seconds": command_seconds,
            "enrollment_prefetched": bool(prepared.get("key") if prepared is not None else False),
        }
        return (
            prepared['path'],
            self._listen_file("command_B_listen.wav", estimate_b[0]),
            prepared['ids'],
            prepared['missing'],
        )

    @torch.inference_mode()
    def _persona_probability(self, raw_path: Path, extracted_path: Path, enrollment_path: Path) -> float:
        from persona.audio import load_audio

        raw = load_audio(raw_path, SAMPLE_RATE)
        raw = raw * (0.1 / raw.square().mean().sqrt().clamp_min(1e-6))
        extracted = load_audio(extracted_path, SAMPLE_RATE)
        size = min(raw.numel(), extracted.numel())
        raw = raw[:size][None].to(self.device)
        extracted = extracted[:size][None].to(self.device)
        enrollment = load_audio(enrollment_path, SAMPLE_RATE)[None].to(self.device)
        lengths = torch.tensor([size], device=self.device)
        enrollment_lengths = torch.tensor([enrollment.shape[1]], device=self.device)
        persona_features = None
        persona_feature_lengths = None
        cached = getattr(self, '_active_enrollment_references', None)
        if cached is not None and cached.get('path') == enrollment_path:
            persona_features, persona_feature_lengths = cached.get('persona', (None, None))
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type != "cpu"):
            logit = self.persona(
                raw, extracted, lengths, enrollment, enrollment_lengths,
                enrollment_features=persona_features,
                enrollment_feature_lengths=persona_feature_lengths,
            )
        return float(logit.float().sigmoid().item())

    @torch.inference_mode()
    def _campplus_reference(self, enrollment_path: Path):
        from persona.audio import fixed_length, load_audio_numpy
        enrollment_np = fixed_length(load_audio_numpy(enrollment_path), 24000)
        enrollment = torch.from_numpy(enrollment_np)[None].to(self.device)
        enrollment_length = torch.tensor([enrollment.shape[1]], device=self.device)
        with torch.autocast(self.device.type, enabled=False):
            return self.campplus(enrollment, enrollment_length)[0]

    @torch.inference_mode()
    def _persona_enrollment_features(self, enrollment_path: Path):
        """Cache deterministic WavLM enrollment features during prefetch."""
        from persona.audio import load_audio

        enrollment = load_audio(enrollment_path, SAMPLE_RATE)[None].to(self.device)
        lengths = torch.tensor([enrollment.shape[1]], device=self.device)
        with torch.autocast(self.device.type, dtype=torch.float16,
                            enabled=self.device.type != "cpu"):
            features, _, feature_lengths = self.persona.wavlm_frontend(enrollment, lengths)
        return features, feature_lengths

    @torch.inference_mode()
    def _campplus_scores(self, enrollment_path: Path, command_path: Path) -> list[float]:
        from persona.audio import load_audio_numpy, windows
        cached = getattr(self, '_active_enrollment_references', None)
        reference = (cached['campplus'] if cached is not None and cached['path'] == enrollment_path
                     else self._campplus_reference(enrollment_path))
        command = load_audio_numpy(command_path)
        result: list[float] = []
        for seconds in (1.0, 1.5, 2.0):
            pieces = windows(command, round(seconds * SAMPLE_RATE), 0.5)
            batch = torch.from_numpy(np.stack(pieces)).to(self.device)
            lengths = torch.full((len(pieces),), batch.shape[1], dtype=torch.long, device=self.device)
            with torch.autocast(self.device.type, enabled=False):
                embeddings = self.campplus(batch, lengths)
            result.append(float((embeddings * reference[None]).sum(-1).mean().item()))
        return result

    @torch.inference_mode()
    def _redimnet_reference(self, enrollment_path: Path):
        from persona.audio import fixed_length, load_audio_numpy
        enrollment_np = fixed_length(load_audio_numpy(enrollment_path), 24000)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type != "cpu"):
            return self.redimnet(torch.from_numpy(enrollment_np)[None].to(self.device))[0]

    @torch.inference_mode()
    def _redimnet_2s_score(self, enrollment_path: Path, command_path: Path) -> float:
        from persona.audio import load_audio_numpy, windows

        cached = getattr(self, '_active_enrollment_references', None)
        reference = (cached['redimnet'] if cached is not None and cached['path'] == enrollment_path
                     else self._redimnet_reference(enrollment_path))
        command = load_audio_numpy(command_path)
        pieces = windows(command, 2 * SAMPLE_RATE, 0.5)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type != "cpu"):
            embeddings = self.redimnet(torch.from_numpy(np.stack(pieces)).to(self.device))
        return float((embeddings.float() * reference.float()[None]).sum(-1).mean().item())

    def _presence(self, redimnet: float, campplus: list[float], persona: float) -> tuple[float, list[float]]:
        features = [redimnet, *campplus, persona]
        value = torch.tensor(features, dtype=torch.float32)
        logit = ((value - self.cal_mean) / self.cal_std) @ self.cal_weight + self.cal_bias
        probability = float(torch.sigmoid(logit).item())
        if not math.isfinite(probability):
            raise RuntimeError("non-finite presence probability")
        return probability, features

    def _presence_mode(self) -> str:
        """Resolve the safe default for component scheduling.

        ``auto`` deliberately remains serial on an NPU until a board-specific
        benchmark opts into a parallel mode.  The NPU path contains static OM
        calls that synchronize their ACL stream, so unconditional threading can
        increase latency while preserving numerically identical results.
        """
        if self.presence_parallel == "auto":
            return "serial" if self.device.type == "npu" else "cpu_npu"
        return self.presence_parallel

    def _presence_scores(
        self, enrollment_path: Path, command_path: Path, extracted_path: Path
    ) -> tuple[float, list[float], float]:
        """Compute the three independent presence branches.

        The parallel modes overlap CPU audio/window preparation and independent
        frozen models.  They return the same scalar values as the serial path;
        callers still run the single calibrated fusion step afterwards.
        """
        tasks = {
            "persona": lambda: self._persona_probability(command_path, extracted_path, enrollment_path),
            "campplus": lambda: self._campplus_scores(enrollment_path, extracted_path),
            "redimnet": lambda: self._redimnet_2s_score(enrollment_path, extracted_path),
        }
        mode = self._presence_mode()
        schedule = {
            "mode": mode, "started_at": time.perf_counter(), "tasks": {},
        }
        self._last_presence_schedule = schedule
        if mode == "serial":
            values = {}
            for name in ("persona", "campplus", "redimnet"):
                started = time.perf_counter()
                values[name] = tasks[name]()
                schedule["tasks"][name] = {
                    "seconds": time.perf_counter() - started,
                    "started_offset": started - schedule["started_at"],
                }
            schedule["seconds"] = time.perf_counter() - schedule["started_at"]
            return values["redimnet"], values["campplus"], values["persona"]

        streams = {}
        try:
            if mode == "npu_streams":
                if self.device.type != "npu" or not hasattr(torch, "npu") or not hasattr(torch.npu, "Stream"):
                    raise RuntimeError("NPU streams are unavailable")
                streams = {name: torch.npu.Stream() for name in tasks}

            def invoke(name, function):
                if self.device.type in {"npu", "cuda"}:
                    self.accelerator.set_device(self.device)
                started = time.perf_counter()
                if streams:
                    with torch.inference_mode(), torch.npu.stream(streams[name]):
                        value = function()
                    streams[name].synchronize()
                else:
                    with torch.inference_mode():
                        value = function()
                schedule["tasks"][name] = {
                    "seconds": time.perf_counter() - started,
                    "started_offset": started - schedule["started_at"],
                }
                return value

            with ThreadPoolExecutor(max_workers=3, thread_name_prefix="f210_presence") as pool:
                futures = {name: pool.submit(invoke, name, function)
                           for name, function in tasks.items()}
                values = {name: future.result() for name, future in futures.items()}
            if self.device.type == "npu":
                self.accelerator.synchronize()
            schedule["seconds"] = time.perf_counter() - schedule["started_at"]
            return values["redimnet"], values["campplus"], values["persona"]
        except (RuntimeError, NotImplementedError, AttributeError):
            if self.presence_parallel != "auto":
                raise
            schedule["fallback"] = "serial"
            values = {name: tasks[name]() for name in ("redimnet", "campplus", "persona")}
            schedule["seconds"] = time.perf_counter() - schedule["started_at"]
            return values["redimnet"], values["campplus"], values["persona"]

    @torch.inference_mode()
    def _transcribe(self, path: Path, *, num_beams: int | None = None) -> str:
        beams = self.nano_num_beams if num_beams is None else int(num_beams)
        if beams not in {1, 4}:
            raise ValueError("num_beams must be 1 or 4")
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "npu"):
            nano = self.nano_wrapper.model
            tokenizer = self.nano_wrapper.kwargs["tokenizer"]
            prompt = nano.get_prompt([], None, True)
            runtime = dict(self.nano_wrapper.kwargs)
            runtime.pop("frontend", None)
            runtime.pop("tokenizer", None)
            runtime.update({"device": str(self.device), "language": None, "use_itn": False})
            data = [nano.generate_chatml(prompt, str(path))]
            embeds, _contents, batch, _source_ids, _meta = nano.inference_prepare(
                data,
                key=[path.stem],
                tokenizer=tokenizer,
                frontend=self.nano_wrapper.kwargs["frontend"],
                **runtime,
            )
            shared = embeds.to(dtype=next(nano.llm.parameters()).dtype)
            attention_mask = batch.get("attention_mask")
            pad_token_id = nano.llm.config.pad_token_id or nano.llm.config.eos_token_id
            generated = nano.llm.generate(
                inputs_embeds=shared,
                attention_mask=attention_mask,
                max_new_tokens=64,
                pad_token_id=pad_token_id,
                do_sample=False,
                num_beams=beams,
                num_return_sequences=1,
                length_penalty=1.0,
                early_stopping=True,
            )
            if generated.shape[0] != 1:
                raise RuntimeError(f"Nano beam{beams} returned an unexpected batch")
            return normalize_output(tokenizer.batch_decode(generated, skip_special_tokens=True)[0])

    def _transcribe_beam4(self, path: Path) -> str:
        """Backward-compatible validated beam=4 entry point."""
        return self._transcribe(path, num_beams=4)

    @torch.inference_mode()
    def infer(
        self, enrollment_audio: Path, recognition_audio: Path, enrollment_text: str,
        *, num_beams: int | None = None,
    ) -> dict[str, Any]:
        wake_path = enrollment_audio.expanduser().resolve()
        command_path = recognition_audio.expanduser().resolve()
        text = "".join(str(enrollment_text).split())
        if not wake_path.is_file() or not command_path.is_file():
            raise FileNotFoundError("wake or recognition audio is missing")
        if not text:
            raise ValueError("enrollment_text must be non-empty")

        total_started = time.perf_counter()
        enrollment_a, command_b, phone_ids, missing = self._extract(wake_path, command_path, text)
        extract_schedule = dict(getattr(self, "_last_extract_schedule", {}))
        presence_started = time.perf_counter()
        redimnet, campplus, persona = self._presence_scores(enrollment_a, command_path, command_b)
        presence_wall_seconds = time.perf_counter() - presence_started
        probability, features = self._presence(redimnet, campplus, persona)
        accepted = probability >= self.threshold
        selected_beams = self.nano_num_beams if num_beams is None else int(num_beams)
        decode_started = time.perf_counter()
        transcript = self._transcribe(command_b, num_beams=selected_beams) if accepted else ""
        decode_seconds = time.perf_counter() - decode_started
        return {
            "output": transcript if accepted else "NULL",
            "accepted": accepted,
            "transcript": transcript,
            "presence_probability": probability,
            "presence_threshold": self.threshold,
            "presence_features": {
                name: value for name, value in zip(self.calibrator["features"], features, strict=True)
            },
            "keyword_phone_ids": phone_ids,
            "missing_keyword_phones": missing,
            "nano_num_beams": selected_beams,
            "presence_parallel": self._presence_mode(),
            "presence_schedule": getattr(self, "_last_presence_schedule", None),
            "stage_timings": {
                "extract": extract_schedule,
                "presence_wall_seconds": presence_wall_seconds,
                "decode_seconds": decode_seconds,
                "total_seconds": time.perf_counter() - total_started,
            },
        }

    def close(self) -> None:
        if hasattr(getattr(self, 'redimnet', None), 'close'):
            self.redimnet.close()
        if hasattr(self, '_om_lstm_pool'):
            self._om_lstm_pool.close()
        if hasattr(self, '_scratch'):
            self._scratch.cleanup()

    def __enter__(self) -> "F210TSASR":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
