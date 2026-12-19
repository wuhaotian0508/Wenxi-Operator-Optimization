"""DAE-TSE + 可选 ReDimNet/forest 拒识 + FunASR 端到端推理编排。

默认拒识严格复现原 ReDimNet 评测拓扑；实验 forest 后端从原始 wake/mix 提取
CAMPPlus 特征并融合多模型概率。两种模式共用 CLAP enroll、统一早退和后续 DAE-TSE，
DAE 波形直接交给 FunASR，不写临时 WAV。
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .audio import load_audio
from .keyword_ipa import resolve_keyword_ipa
from .models import DAEModel, FunASRModel
from .rejection import (
    FOREST_FEATURE_NAMES,
    ClapIPAValidator,
    MossFormerSeparator,
    MultiForestRejector,
    ReDimNetSpeakerVerifier,
)


class InferencePipeline:
    """单进程加载完整模型，并为每条样本执行拒识、DAE-TSE 和 ASR。"""

    def __init__(
        self,
        config_path: Path,
        model_root: Path | None = None,
        device: str | None = None,
        config_override: dict[str, Any] | None = None,
    ) -> None:
        self.root = config_path.resolve().parents[1]
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if config_override is not None:
            self.config = config_override
        runtime = self.config["runtime"]
        seed = int(runtime.get("seed", 2026))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.device = torch.device(device or runtime.get("device", "cuda:0"))
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        torch.cuda.set_device(self.device)

        model = self.config["model"]
        self.model_root = model_root.resolve() if model_root is not None else None
        self.max_audio_seconds = float(runtime.get("max_audio_seconds", 12.0))
        self.dae = DAEModel(
            self.root,
            self._path(model["dae_release"]),
            self._path(model["dae_checkpoint"]),
            self.device,
            bool(runtime.get("grouped_subbands", False)),
        )
        self.asr = None
        if runtime.get("load_asr", True):
            self.asr = FunASRModel(
                self._path(model["funasr"]), str(self.device),
                int(runtime.get("max_new_tokens", 512)),
                backend=str(runtime.get("asr_backend", "pytorch")),
                compile_audio_encoder=bool(runtime.get("compile_audio_encoder", False)),
                compile_mode=str(runtime.get("compile_mode", "reduce-overhead")),
                gpu_memory_utilization=float(runtime.get("vllm_gpu_memory_utilization", 0.12)),
                max_model_len=int(runtime.get("vllm_max_model_len", 2048)),
                dtype=str(runtime.get("vllm_dtype", "bf16")),
                fallback_to_pytorch=bool(runtime.get("fallback_to_pytorch", True)),
            )
        rejection = self.config["rejection"]
        self.rejection_backend = str(rejection.get("backend", "redimnet"))
        if self.rejection_backend not in {"redimnet", "forest"}:
            raise ValueError("rejection.backend must be 'redimnet' or 'forest'")
        self.mossformer = None
        if rejection.get("enable_mossformer", False):
            self.mossformer = MossFormerSeparator(
                self._path(model["mossformer_source"]),
                self._path(model["mossformer_checkpoint"]),
                self.device,
            )
        self.clap = None
        if rejection.get("enable_clap_ipa", False):
            clap_checkpoint = model.get("clap_ipa_speech_checkpoint")
            self.clap = ClapIPAValidator(
                self._path(model["clap_ipa"]),
                self._path(model["clap_ipa_source"]),
                self.device,
                speech_checkpoint=(
                    self._path(clap_checkpoint) if clap_checkpoint else None
                ),
                phone_cache_size=int(runtime.get("clap_phone_cache_size", 128)),
            )
        self.redimnet = None
        if (
            self.rejection_backend == "redimnet"
            and rejection.get("enable_redimnet", False)
        ):
            self.redimnet = ReDimNetSpeakerVerifier(
                self._path(model["redimnet_source"]),
                self._path(model["redimnet_checkpoint"]),
                self.device,
                float(
                    rejection.get(
                        "redimnet_threshold", rejection.get("presence_threshold", 0.48)
                    )
                ),
            )
        self.forest_rejector = None
        if self.rejection_backend == "forest":
            self.forest_rejector = MultiForestRejector(
                self._path(model["campplus_checkpoint"]),
                self._path(model["forest_rejector_checkpoint"]),
                self.device,
            )
        if rejection.get("enabled", True):
            if not all((self.mossformer, self.clap)):
                raise ValueError(
                    "rejection.enabled requires MossFormer2 and CLAP-IPA for enroll selection"
                )
            if self.rejection_backend == "redimnet" and self.redimnet is None:
                raise ValueError("redimnet rejection requires ReDimNet2")
            if self.rejection_backend == "forest" and self.forest_rejector is None:
                raise ValueError("forest rejection requires CAMPPlus and a forest checkpoint")

    def _path(self, value: str) -> Path:
        """Resolve packaged model paths, honoring a caller-supplied model root."""

        path = Path(value)
        if path.is_absolute():
            return path
        if self.model_root is not None and path.parts and path.parts[0] == "model":
            return self.model_root.joinpath(*path.parts[1:])
        return self.root / path

    @staticmethod
    def _sync() -> None:
        """Wait for all CUDA work so stage timings include kernel execution."""

        torch.cuda.synchronize()

    def _timed(self, call):
        """Run one model stage between CUDA synchronizations and return ms."""

        self._sync()
        started = time.perf_counter_ns()
        value = call()
        self._sync()
        return value, (time.perf_counter_ns() - started) / 1_000_000

    def infer(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """推理一条样本并返回文本、拒识诊断和 CUDA 同步后的阶段延迟。

        ``enroll_clap`` 是 wake 两路与关键词的相似度。redimnet 后端将选中 enroll
        与 cmd 两路比较；forest 后端从原始 wake/mix 提取 CAMPPlus 特征。统一的
        ``presence_score`` 低于当前后端阈值时跳过 DAE 与 ASR，输出空文本。
        """

        for field in ("mix_audio", "wake_audio", "wake_text"):
            if field not in input_data:
                raise ValueError(f"input_data is missing required field: {field}")
        # 原 RR 脚本把文件中的 float32 波形直接送入 MossFormer，不做 RMS/峰值归一化。
        # 保持这一点才能使 0.48 阈值和历史分数处在同一标尺上。
        mix = load_audio(
            Path(input_data["mix_audio"]), self.max_audio_seconds, normalize=False
        )
        wake = load_audio(
            Path(input_data["wake_audio"]), self.max_audio_seconds, normalize=False
        )
        keyword = str(input_data["wake_text"]).strip()
        if not keyword:
            raise ValueError("wake_text must not be empty")

        wake_sources = [wake]
        cmd_sources = [mix]
        wake_mossformer_ms = 0.0
        cmd_mossformer_ms = 0.0
        if self.mossformer is not None:
            # wake 侧分离结果仅用于拒识侧选择 enrollment。
            wake_sources, wake_mossformer_ms = self._timed(
                lambda: self.mossformer.separate(wake)
            )
        needs_cmd_sources = self.rejection_backend == "redimnet" or (
            self.config["runtime"].get("asr_audio_source", "dae") == "mossformer"
        )
        if self.mossformer is not None and needs_cmd_sources:
            cmd_sources, cmd_mossformer_ms = self._timed(
                lambda: self.mossformer.separate(mix)
            )

        keyword_ipa = None
        enroll_scores = [1.0 for _ in wake_sources]
        enroll_selected = 0
        clap_ms = 0.0
        if self.clap is not None:
            # 显式 keyword_ipa 优先；否则由中英文 wake_text 生成 phone 字符串。
            keyword_ipa = resolve_keyword_ipa(input_data)
            enroll_scores, clap_ms = self._timed(
                lambda: self.clap.score_sources(
                    wake_sources,
                    keyword_ipa,
                    batch_sources=bool(
                        self.config["runtime"].get(
                            "batch_clap_sources",
                            self.config["runtime"].get("batch_rejection_sources", False),
                        )
                    ),
                )
            )
            enroll_selected = int(np.argmax(enroll_scores))
        enroll_waveform = wake_sources[enroll_selected]

        cmd_scores = [1.0 for _ in cmd_sources]
        cmd_selected = 0
        redimnet_ms = 0.0
        forest_ms = 0.0
        presence_score = 1.0
        forest_features: np.ndarray | None = None
        forest_model_probabilities: list[dict[str, float | str]] = []
        if self.redimnet is not None:
            cmd_scores, redimnet_ms = self._timed(
                lambda: self.redimnet.score_sources(
                    enroll_waveform,
                    cmd_sources,
                    batch_sources=bool(
                        self.config["runtime"].get(
                            "batch_redimnet_sources",
                            self.config["runtime"].get("batch_rejection_sources", False),
                        )
                    ),
                )
            )
            cmd_selected = int(np.argmax(cmd_scores))
            presence_score = cmd_scores[cmd_selected]
        elif self.forest_rejector is not None:
            forest_result, forest_ms = self._timed(
                lambda: self.forest_rejector.score(wake, mix)
            )
            presence_score, forest_features, forest_model_probabilities = forest_result
            cmd_scores = []
        selected_cmd = cmd_sources[cmd_selected]

        rejection = self.config["rejection"]
        if self.rejection_backend == "forest":
            presence_threshold = float(rejection.get("forest_threshold", 0.27))
        else:
            presence_threshold = float(
                rejection.get(
                    "redimnet_threshold", rejection.get("presence_threshold", 0.48)
                )
            )
        rejected_reasons = (
            ["target_speaker_absent"]
            if rejection.get("enabled", True) and presence_score < presence_threshold
            else []
        )
        rejected = bool(rejected_reasons)
        dae_ms = 0.0
        dae_waveform = selected_cmd
        raw_text = ""
        asr_ms = 0.0
        run_dae = bool(self.config["runtime"].get("run_dae_after_accept", True))
        if not rejected and run_dae:
            # 通过 gate 后才运行关键词引导的 DAE-TSE。
            dae_output, dae_ms = self._timed(
                lambda: self.dae.infer(mix, keyword)
            )
            dae_waveform = dae_output.squeeze(0).float().cpu().numpy()
        if not rejected and self.asr is not None:
            asr_source = self.config["runtime"].get("asr_audio_source", "dae")
            if asr_source not in {"dae", "mossformer"}:
                raise ValueError("runtime.asr_audio_source must be 'dae' or 'mossformer'")
            asr_waveform = dae_waveform if asr_source == "dae" else selected_cmd
            raw_text, asr_ms = self._timed(
                lambda: self.asr.infer(
                    asr_waveform,
                    self.config["runtime"].get("language", "\u4e2d\u6587"),
                    bool(self.config["runtime"].get("itn", False)),
                )
            )
        mossformer_ms = wake_mossformer_ms + cmd_mossformer_ms
        rejection_ms = clap_ms + redimnet_ms + forest_ms
        total_ms = mossformer_ms + rejection_ms + dae_ms + asr_ms
        forest_feature_values = (
            {
                name: round(float(value), 6)
                for name, value in zip(FOREST_FEATURE_NAMES, forest_features)
            }
            if forest_features is not None
            else None
        )
        return {
            "id": input_data.get("id"),
            "text": "" if rejected else raw_text,
            "raw_text": raw_text,
            "rejected": rejected,
            "rejection_reasons": rejected_reasons,
            "scores": {
                "rejection_backend": self.rejection_backend,
                "enroll_clap": [round(score, 6) for score in enroll_scores],
                "enroll_selected": enroll_selected,
                "cmd_redimnet": [round(score, 6) for score in cmd_scores],
                "cmd_selected": cmd_selected,
                "presence_score": round(presence_score, 6),
                "presence_threshold": presence_threshold,
                "keyword_ipa": keyword_ipa,
                "forest_features": forest_feature_values,
                "forest_models": [
                    {
                        "name": item["name"],
                        "probability": round(float(item["probability"]), 6),
                    }
                    for item in forest_model_probabilities
                ],
            },
            "selected_audio": (
                f"mossformer_{cmd_selected}" if needs_cmd_sources else "mix"
            ),
            "selected_enroll": f"mossformer_{enroll_selected}",
            "asr_runtime": self.asr.runtime_info() if self.asr is not None else {"active_backend": "disabled_for_rejection_benchmark"},
            "latency_ms": {
                "dae": round(dae_ms, 3),
                "mossformer": round(mossformer_ms, 3),
                "wake_mossformer": round(wake_mossformer_ms, 3),
                "cmd_mossformer": round(cmd_mossformer_ms, 3),
                "clap_enroll": round(clap_ms, 3),
                "redimnet_presence": round(redimnet_ms, 3),
                "forest_presence": round(forest_ms, 3),
                "rejection": round(rejection_ms, 3),
                "asr": round(asr_ms, 3),
                "total_model": round(total_ms, 3),
            },
        }
