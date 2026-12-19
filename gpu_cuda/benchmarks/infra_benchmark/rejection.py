"""目标说话人在场检测所需的分离、选路和拒识模型。

MossFormer2 分别把唤醒音频和命令音频分成两路。CLAP-IPA 用唤醒文本从两路唤醒音频
中选择 ``enroll_tar``；ReDimNet2 再比较该 enroll 与两路命令音频的声纹余弦相似度。
两路最大值是 presence score，数值越大越可能存在目标说话人。

多森林后端不使用参考文本或分离结果。它用 CAMPPlus 从原始 wake/mix 及 mix 滑窗提取
9 维说话人相似度、能量和时长特征，再平均多个树模型的目标在场概率。
"""

from __future__ import annotations

import io
import pickle
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


FOREST_FEATURE_NAMES = (
    "cos",
    "sims_max",
    "sims_top4",
    "sims_mean",
    "sims_firsthalf",
    "rms_mix",
    "dur_mix",
    "rms_wake",
    "dur_wake",
)


class MossFormerSeparator:
    """把 16 kHz 单声道混音分离为两个说话人候选波形。"""

    def __init__(
        self,
        source_root: Path,
        checkpoint: Path,
        device: torch.device,
    ) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"MossFormer checkpoint not found: {checkpoint}")
        sys.path.insert(0, str(source_root))
        from mossformer2_ss.mossformer2 import MossFormer2_SS_16K

        args = SimpleNamespace(
            encoder_embedding_dim=512,
            mossformer_sequence_dim=512,
            num_mossformer_layer=24,
            encoder_kernel_size=16,
            num_spks=2,
        )
        started = time.perf_counter()
        self.model = MossFormer2_SS_16K(args).model
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        current = self.model.state_dict()
        compatible = {}
        for key, value in current.items():
            # 不同训练封装可能有或没有 ``module.`` 前缀，三种键均尝试一次。
            candidates = (key, key.removeprefix("module."), f"module.{key}")
            for candidate in candidates:
                if candidate in state and state[candidate].shape == value.shape:
                    compatible[key] = state[candidate]
                    break
        self.model.load_state_dict(compatible, strict=False)
        if len(compatible) != len(current):
            raise RuntimeError(
                f"MossFormer checkpoint mismatch: loaded {len(compatible)}/{len(current)} tensors"
            )
        self.model.to(device).eval().requires_grad_(False)
        self.device = device
        self.load_seconds = time.perf_counter() - started

    @torch.inference_mode()
    def separate(self, waveform: np.ndarray) -> list[np.ndarray]:
        """Return two source waveforms, each cropped to the original length."""

        value = torch.from_numpy(
            np.ascontiguousarray(waveform, dtype=np.float32)
        ).unsqueeze(0).to(self.device)
        outputs = self.model(value)
        return [
            output[0, : len(waveform)].float().cpu().numpy() for output in outputs
        ]


class ClapIPAValidator:
    """用 CLAP-IPA 依据关键词 IPA 从两路 wake 中选择 enroll。"""

    def __init__(
        self,
        model_root: Path,
        source_root: Path,
        device: torch.device,
        speech_checkpoint: Path | None = None,
        phone_cache_size: int = 128,
    ) -> None:
        sys.path.insert(0, str(source_root))
        from clap.encoders import PhoneEncoder, SpeechEncoder
        from transformers import DebertaV2Tokenizer, WhisperFeatureExtractor

        paths = {
            "phone": model_root / "phone",
            "speech": model_root / "speech",
            "tokenizer": model_root / "tokenizer",
            "processor": model_root / "processor",
        }
        for name, path in paths.items():
            if not path.is_dir():
                raise FileNotFoundError(f"CLAP-IPA {name} not found: {path}")
        started = time.perf_counter()
        self.phone = PhoneEncoder.from_pretrained(paths["phone"], local_files_only=True)
        self.speech = SpeechEncoder.from_pretrained(paths["speech"], local_files_only=True)
        if speech_checkpoint is not None:
            self._load_speech_checkpoint(self.speech, speech_checkpoint)
        self.tokenizer = DebertaV2Tokenizer.from_pretrained(
            paths["tokenizer"], local_files_only=True
        )
        self.processor = WhisperFeatureExtractor.from_pretrained(
            paths["processor"], local_files_only=True
        )
        self.phone.to(device).eval().requires_grad_(False)
        self.speech.to(device).eval().requires_grad_(False)
        self.device = device
        self.speech_checkpoint = speech_checkpoint
        self.phone_cache_size = max(0, int(phone_cache_size))
        self._phone_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.load_seconds = time.perf_counter() - started

    @staticmethod
    def _load_speech_checkpoint(model: torch.nn.Module, checkpoint: Path) -> None:
        """Load the tuned SpeechEncoder format produced by joint route training."""

        if not checkpoint.is_file():
            raise FileNotFoundError(f"CLAP-IPA speech checkpoint not found: {checkpoint}")
        release = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = release.get("model", release) if isinstance(release, dict) else release
        if not isinstance(state, dict):
            raise ValueError("CLAP-IPA speech checkpoint must contain a state dictionary")
        model.load_state_dict(state, strict=True)

    @torch.inference_mode()
    def phone_embedding(self, keyword_ipa: str) -> torch.Tensor:
        """把 IPA 字符串编码为归一化的 512 维 CLAP phone embedding。"""

        keyword_ipa = re.sub(r"\s+", " ", keyword_ipa.strip())
        if not keyword_ipa:
            raise ValueError("keyword_ipa must not be empty")
        cached = self._phone_cache.get(keyword_ipa)
        if cached is not None:
            self._phone_cache.move_to_end(keyword_ipa)
            return cached
        phones = self.tokenizer(
            keyword_ipa,
            return_token_type_ids=False,
            return_tensors="pt",
        ).to(self.device)
        phone = self.phone(**phones).pooler_output
        embedding = F.normalize(phone.float(), dim=-1)
        if self.phone_cache_size:
            self._phone_cache[keyword_ipa] = embedding
            self._phone_cache.move_to_end(keyword_ipa)
            while len(self._phone_cache) > self.phone_cache_size:
                self._phone_cache.popitem(last=False)
        return embedding

    @torch.inference_mode()
    def speech_embedding(self, waveform: np.ndarray) -> torch.Tensor:
        """把 wake 候选编码为归一化的 512 维 CLAP speech embedding。"""

        return self.speech_embeddings([waveform])[0:1]

    @torch.inference_mode()
    def speech_embeddings(self, waveforms: list[np.ndarray]) -> torch.Tensor:
        """Batch equal- or variable-length wake candidates into one encoder call."""

        if not waveforms:
            raise ValueError("waveforms must not be empty")
        audio = self.processor(
            [np.ascontiguousarray(waveform, dtype=np.float32) for waveform in waveforms],
            sampling_rate=16000,
            padding="longest",
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)
        speech = self.speech(**audio).pooler_output
        return F.normalize(speech.float(), dim=-1)

    @torch.inference_mode()
    def score_sources(
        self,
        waveforms: list[np.ndarray],
        keyword_ipa: str,
        batch_sources: bool = False,
    ) -> list[float]:
        """一次编码关键词，返回每路 wake 与该关键词的余弦相似度。"""

        phone = self.phone_embedding(keyword_ipa)
        if batch_sources:
            speech = self.speech_embeddings(waveforms)
        else:
            speech = torch.cat(
                [self.speech_embedding(waveform) for waveform in waveforms], dim=0
            )
        scores = F.cosine_similarity(speech, phone.expand_as(speech), dim=-1)
        return [float(score) for score in scores.cpu().tolist()]

    @torch.inference_mode()
    def score(self, waveform: np.ndarray, keyword_ipa: str) -> float:
        """返回单路音频与关键词 IPA 的余弦相似度。"""

        return self.score_sources([waveform], keyword_ipa)[0]


class ReDimNetSpeakerVerifier:
    """ReDimNet2-B6 说话人验证器，与原 RR 评测脚本保持相同加载方式。"""

    def __init__(
        self,
        source_root: Path,
        checkpoint: Path,
        device: torch.device,
        threshold: float,
    ) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"ReDimNet2 checkpoint not found: {checkpoint}")
        sys.path.insert(0, str(source_root))
        from redimnet2.redimnet2 import ReDimNet2Wrap

        started = time.perf_counter()
        # 该 release checkpoint 包含精确的 B6 结构参数，不能用手写默认参数替代。
        release = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model = ReDimNet2Wrap(**release["model_config"])
        self.model.load_state_dict(release["state_dict"], strict=True)
        self.model.to(device).eval().requires_grad_(False)
        self.device = device
        self.threshold = threshold
        self.load_seconds = time.perf_counter() - started

    @torch.inference_mode()
    def embed(self, waveform: np.ndarray) -> torch.Tensor:
        """返回一个 L2 归一化 speaker embedding；输入为 16 kHz float32 波形。"""

        return self.embed_batch([waveform])[0:1]

    @torch.inference_mode()
    def embed_batch(self, waveforms: list[np.ndarray]) -> torch.Tensor:
        """Encode equal-length waveforms in one ReDimNet forward."""

        if not waveforms:
            raise ValueError("waveforms must not be empty")
        lengths = {len(waveform) for waveform in waveforms}
        if len(lengths) != 1:
            raise ValueError("ReDimNet batch requires equal-length waveforms")
        value = torch.from_numpy(
            np.stack(
                [np.ascontiguousarray(waveform, dtype=np.float32) for waveform in waveforms]
            )
        ).to(self.device)
        return F.normalize(self.model(value).float(), dim=-1)

    @torch.inference_mode()
    def score_sources(
        self,
        enroll: np.ndarray,
        commands: list[np.ndarray],
        batch_sources: bool = False,
    ) -> list[float]:
        """返回 enroll 与各路 cmd 的余弦相似度，最大值用于 presence gate。"""

        enroll_embedding = self.embed(enroll)
        if batch_sources:
            command_embeddings = self.embed_batch(commands)
        else:
            command_embeddings = torch.cat(
                [self.embed(command) for command in commands], dim=0
            )
        scores = F.cosine_similarity(
            enroll_embedding.expand_as(command_embeddings), command_embeddings, dim=-1
        )
        return [float(score) for score in scores.cpu().tolist()]


class MultiForestRejector:
    """用 CAMPPlus 音频特征和多树模型估计目标说话人在场概率。"""

    SAMPLE_RATE = 16000
    WINDOW_SAMPLES = 16000
    HOP_SAMPLES = 8000
    MIN_WINDOW_SAMPLES = 8000

    def __init__(
        self,
        campplus_checkpoint: Path,
        forest_checkpoint: Path,
        device: torch.device,
    ) -> None:
        for name, path in (
            ("CAMPPlus checkpoint", campplus_checkpoint),
            ("forest checkpoint", forest_checkpoint),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"{name} not found: {path}")

        # Pickle is only loaded from the packaged, checksum-tracked model directory.
        with forest_checkpoint.open("rb") as handle:
            release = pickle.load(handle)
        self.models = self._validate_release(release)

        from funasr.models.campplus.model import CAMPPlus

        started = time.perf_counter()
        state = torch.load(campplus_checkpoint, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        self.campplus = CAMPPlus(embedding_size=192, output_level="segment")
        self.campplus.load_state_dict(state, strict=True)
        self.campplus.to(device).eval().requires_grad_(False)
        self.device = device
        self.forest_checkpoint = forest_checkpoint
        self.load_seconds = time.perf_counter() - started

    @staticmethod
    def _validate_release(release: Any) -> list[dict[str, Any]]:
        """验证 pickle 的最小可信结构，避免静默使用错位特征。"""

        if not isinstance(release, dict):
            raise ValueError("forest checkpoint must contain a dictionary")
        if tuple(release.get("feat_names", ())) != FOREST_FEATURE_NAMES:
            raise ValueError(
                "forest feature order mismatch: "
                f"expected {FOREST_FEATURE_NAMES}, got {release.get('feat_names')}"
            )
        models = release.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError("forest checkpoint has no models")
        for index, item in enumerate(models):
            if not isinstance(item, dict) or not {"name", "model", "feat_idx"} <= item.keys():
                raise ValueError(f"invalid forest model entry at index {index}")
            feature_indices = item["feat_idx"]
            if not feature_indices or any(
                not isinstance(value, (int, np.integer))
                or value < 0
                or value >= len(FOREST_FEATURE_NAMES)
                for value in feature_indices
            ):
                raise ValueError(f"invalid feature indices for forest model {item['name']}")
            estimator = item["model"]
            if not callable(getattr(estimator, "predict_proba", None)):
                raise ValueError(f"forest model {item['name']} has no predict_proba")
            # 训练时的 n_jobs=16 对单样本预测会反复产生 joblib 调度开销。
            if hasattr(estimator, "n_jobs"):
                estimator.n_jobs = 1
            classes = np.asarray(getattr(estimator, "classes_", []))
            if classes.tolist() != [0.0, 1.0] and classes.tolist() != [0, 1]:
                raise ValueError(
                    f"forest model {item['name']} has unsupported classes: {classes.tolist()}"
                )
        return models

    @classmethod
    def windows(cls, waveform: np.ndarray) -> list[np.ndarray]:
        """按训练/评测口径生成 1 秒、0.5 秒步长的 mix 滑窗。"""

        if len(waveform) <= cls.WINDOW_SAMPLES:
            if len(waveform) < cls.MIN_WINDOW_SAMPLES:
                waveform = np.pad(
                    waveform, (0, cls.MIN_WINDOW_SAMPLES - len(waveform))
                )
            return [np.ascontiguousarray(waveform, dtype=np.float32)]
        output = []
        for start in range(
            0, len(waveform) - cls.MIN_WINDOW_SAMPLES + 1, cls.HOP_SAMPLES
        ):
            end = min(start + cls.WINDOW_SAMPLES, len(waveform))
            if end - start >= cls.MIN_WINDOW_SAMPLES:
                output.append(
                    np.ascontiguousarray(waveform[start:end], dtype=np.float32)
                )
        return output

    def _fbank(self, waveform: np.ndarray) -> torch.Tensor:
        """在内存中复现原脚本 PCM16 临时 WAV 和逐条 fbank CMVN。"""

        # 训练和历史特征脚本均先用 soundfile 写默认 PCM16 WAV 再交给 FunASR。
        # 用内存缓冲复现量化，避免并发请求争用固定的 /tmp 文件。
        buffer = io.BytesIO()
        sf.write(buffer, waveform, self.SAMPLE_RATE, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        quantized, _ = sf.read(buffer, dtype="float32")
        value = torch.from_numpy(
            np.ascontiguousarray(quantized, dtype=np.float32)
        ).unsqueeze(0)
        from torchaudio.compliance import kaldi

        feature = kaldi.fbank(value, num_mel_bins=80)
        return feature - feature.mean(dim=0, keepdim=True)

    @torch.inference_mode()
    def embed_batch(self, waveforms: list[np.ndarray]) -> list[torch.Tensor]:
        """逐条提 fbank，再按相同帧长成批前向，避免 padding 改变统计池化。"""

        features = [self._fbank(waveform) for waveform in waveforms]
        by_length: dict[int, list[int]] = {}
        for index, feature in enumerate(features):
            by_length.setdefault(len(feature), []).append(index)
        output: list[torch.Tensor | None] = [None] * len(features)
        for indices in by_length.values():
            batch = torch.stack([features[index] for index in indices]).to(
                self.device, dtype=torch.float32
            )
            embeddings = F.normalize(self.campplus(batch).float(), dim=-1)
            for index, embedding in zip(indices, embeddings):
                output[index] = embedding
        if any(embedding is None for embedding in output):
            raise RuntimeError("CAMPPlus failed to produce all embeddings")
        return [embedding for embedding in output if embedding is not None]

    def embed(self, waveform: np.ndarray) -> torch.Tensor:
        """返回单条波形的归一化 CAMPPlus embedding。"""

        return self.embed_batch([waveform])[0]

    @staticmethod
    def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
        """返回两个已归一化 embedding 的余弦相似度。"""

        return float(torch.dot(left, right).item())

    def extract_features(self, wake: np.ndarray, mix: np.ndarray) -> np.ndarray:
        """按 checkpoint 固定顺序返回 9 维原始音频特征。"""

        windows = self.windows(mix)
        embeddings = self.embed_batch([wake, mix, *windows])
        wake_embedding, mix_embedding = embeddings[:2]
        similarities = np.asarray(
            [
                self._cosine(wake_embedding, window_embedding)
                for window_embedding in embeddings[2:]
            ],
            dtype=np.float64,
        )
        if similarities.size == 0:
            window_features = [-1.0] * 4
        else:
            half = max(len(similarities) // 2, 1)
            count = min(4, len(similarities))
            window_features = [
                float(similarities.max()),
                float(np.partition(similarities, -count)[-count:].mean()),
                float(similarities.mean()),
                float(similarities[:half].max()),
            ]
        return np.asarray(
            [
                self._cosine(wake_embedding, mix_embedding),
                *window_features,
                float(np.sqrt(np.mean(np.square(mix), dtype=np.float64))),
                len(mix) / self.SAMPLE_RATE,
                float(np.sqrt(np.mean(np.square(wake), dtype=np.float64))),
                len(wake) / self.SAMPLE_RATE,
            ],
            dtype=np.float64,
        )

    def predict_features(
        self, features: np.ndarray
    ) -> tuple[float, list[dict[str, float | str]]]:
        """平均各子模型的正类概率，并返回逐模型诊断。"""

        values = np.asarray(features, dtype=np.float64).reshape(1, -1)
        if values.shape[1] != len(FOREST_FEATURE_NAMES):
            raise ValueError(
                f"forest expects {len(FOREST_FEATURE_NAMES)} features, got {values.shape[1]}"
            )
        probabilities = []
        diagnostics: list[dict[str, float | str]] = []
        for item in self.models:
            probability = float(
                item["model"].predict_proba(values[:, item["feat_idx"]])[0, 1]
            )
            probabilities.append(probability)
            diagnostics.append({"name": str(item["name"]), "probability": probability})
        return float(np.mean(probabilities)), diagnostics

    def score(
        self, wake: np.ndarray, mix: np.ndarray
    ) -> tuple[float, np.ndarray, list[dict[str, float | str]]]:
        """返回融合在场概率、9 维特征和逐模型概率。"""

        features = self.extract_features(wake, mix)
        probability, diagnostics = self.predict_features(features)
        return probability, features, diagnostics
