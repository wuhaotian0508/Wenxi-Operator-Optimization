"""Online, single-file simulation of the F210 target-speaker ASR pipeline.

The hardware assistant receives 20 ms microphone frames.  This module keeps
the same ordering while replacing the microphone/OLED with a WAV reader and a
JSON report:

    wake audio -> enrollment DAE (prefetched after wake end)
    command frames -> streamed DAE B (while frames arrive)
    command end -> presence fusion -> Nano ASR or ``NULL``

The model implementation is deliberately imported from the local ``src``
copy, so this directory is self-contained and can be moved as one pipeline.
Large model assets remain configurable through ``--model-root``.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import unicodedata
import uuid
from difflib import SequenceMatcher
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SAMPLE_RATE = 16_000


def _seconds(value: Any, *, field: str) -> float:
    """Read a timestamp in seconds and reject ambiguous/invalid values."""
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number of seconds") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{field} must be a finite non-negative timestamp")
    return result


def _timestamp(
    annotation: dict[str, Any],
    seconds_key: str,
    ms_key: str,
    aliases: tuple[str, ...] = (),
) -> float:
    for key in (seconds_key, *aliases):
        if key in annotation:
            return _seconds(annotation[key], field=key)
    if ms_key in annotation:
        return _seconds(annotation[ms_key], field=ms_key) / 1000.0
    raise ValueError(f"annotation is missing {seconds_key!r} (or {ms_key!r})")


@dataclass(frozen=True)
class AudioAnnotation:
    audio: Path
    wake_word: str
    wake_start: float
    wake_end: float
    command_start: float
    command_end: float
    label: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any], *, base_dir: Path) -> "AudioAnnotation":
        audio_value = value.get(
            "audio", value.get("输入音频", value.get("wav", value.get("path")))
        )
        if not audio_value:
            raise ValueError("annotation is missing audio")
        audio = Path(str(audio_value)).expanduser()
        if not audio.is_absolute():
            audio = (base_dir / audio).resolve()
        wake_word = value.get(
            "wake_word",
            value.get("唤醒文本", value.get("唤醒词", value.get("enrollment_text"))),
        )
        if not isinstance(wake_word, str) or not "".join(wake_word.split()):
            raise ValueError("annotation is missing a non-empty wake_word")
        wake_start = _timestamp(
            value,
            "wake_start",
            "wake_start_ms",
            ("wake_start_time", "唤醒开始", "唤醒词开始时间"),
        )
        wake_end = _timestamp(
            value,
            "wake_end",
            "wake_end_ms",
            ("wake_end_time", "唤醒结束", "唤醒词结束时间"),
        )
        command_start = _timestamp(
            value,
            "command_start",
            "command_start_ms",
            ("command_start_time", "speech_start", "说话开始", "说话开始时间"),
        )
        command_end = _timestamp(
            value,
            "command_end",
            "command_end_ms",
            ("command_end_time", "speech_end", "说话结束", "说话结束时间"),
        )
        if not wake_start <= wake_end <= command_start < command_end:
            raise ValueError(
                "timestamps must satisfy wake_start <= wake_end <= "
                "command_start < command_end"
            )
        return cls(
            audio,
            "".join(wake_word.split()),
            wake_start,
            wake_end,
            command_start,
            command_end,
            value.get("label", value.get("识别文本")),
        )


def load_annotation(path: Path) -> AudioAnnotation:
    """Load one JSON object, or the first object from a JSONL file."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"empty annotation: {path}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        # JSONL is intentionally accepted for datasets exported one row per
        # line.  A pretty-printed JSON object is handled by the first branch.
        value = json.loads(raw.splitlines()[0])
    if isinstance(value, list):
        if not value:
            raise ValueError(f"empty annotation list: {path}")
        value = value[0]
    if not isinstance(value, dict):
        raise ValueError("annotation must be a JSON object")
    return AudioAnnotation.from_dict(value, base_dir=path.parent)


def load_pcm16(path: Path) -> np.ndarray:
    """Decode any soundfile-readable WAV and return mono 16 kHz float32."""
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    value = np.asarray(audio, dtype=np.float32).mean(axis=1)
    if value.size == 0:
        raise ValueError(f"empty audio: {path}")
    if int(rate) != SAMPLE_RATE:
        # scipy is already part of the validated environment.  The fallback
        # keeps annotation/timing tests usable in a minimal Python install.
        try:
            from scipy.signal import resample_poly

            gcd = math.gcd(int(rate), SAMPLE_RATE)
            value = resample_poly(value, SAMPLE_RATE // gcd, int(rate) // gcd).astype(
                np.float32
            )
        except ImportError:
            old = np.arange(value.size, dtype=np.float64)
            new_size = max(1, round(value.size * SAMPLE_RATE / int(rate)))
            value = np.interp(
                np.linspace(0, value.size - 1, new_size), old, value
            ).astype(np.float32)
    return np.clip(value, -1.0, 1.0)


def pcm16(value: np.ndarray) -> bytes:
    return (np.clip(value, -1.0, 1.0) * 32767.0).astype("<i2", copy=False).tobytes()


def _text_edit_distance(left: str, right: str) -> int:
    prev = list(range(len(right) + 1))
    for i, ca in enumerate(left, 1):
        cur = [i]
        for j, cb in enumerate(right, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _wake_similarity(expected: str, actual: str) -> dict[str, Any]:
    """Return text/pinyin similarity used by wake verification."""
    normalize = lambda value: "".join(
        char
        for char in unicodedata.normalize("NFKC", str(value)).casefold()
        if char.isalnum()
    )
    expected_text, actual_text = normalize(expected), normalize(actual)
    text_ratio = SequenceMatcher(None, expected_text, actual_text).ratio()
    pinyin_ratio = 0.0
    phonetic_ratio = 0.0
    expected_py = actual_py = []
    if expected_text and actual_text:
        try:
            from pypinyin import Style, lazy_pinyin
            expected_py = lazy_pinyin(expected_text)
            actual_py = lazy_pinyin(actual_text)
            pinyin_ratio = SequenceMatcher(None, expected_py, actual_py).ratio()
            expected_initial = lazy_pinyin(expected_text, style=Style.INITIALS)
            actual_initial = lazy_pinyin(actual_text, style=Style.INITIALS)
            expected_final = lazy_pinyin(expected_text, style=Style.FINALS)
            actual_final = lazy_pinyin(actual_text, style=Style.FINALS)
            parts = []
            for index in range(max(len(expected_py), len(actual_py))):
                if index >= len(expected_py) or index >= len(actual_py):
                    parts.append(0.0)
                    continue
                initial = float(expected_initial[index] == actual_initial[index])
                final = float(expected_final[index] == actual_final[index])
                parts.append((initial + final) / 2.0)
            phonetic_ratio = sum(parts) / max(len(expected_py), len(actual_py), 1)
        except Exception:
            pinyin_ratio = text_ratio
            phonetic_ratio = text_ratio
    return {
        "expected": expected_text,
        "actual": actual_text,
        "text_ratio": float(text_ratio),
        "pinyin_ratio": float(pinyin_ratio),
        "phonetic_ratio": float(phonetic_ratio),
        "expected_pinyin": expected_py,
        "actual_pinyin": actual_py,
        "actual_length": len(actual_text),
    }


def _wake_matches(expected: str, actual: str) -> bool:
    """Use text and pinyin similarity instead of a brittle exact string."""
    score = _wake_similarity(expected, actual)
    if score["actual_length"] < 3:
        return False
    if score["expected"] in score["actual"] or score["actual"] in score["expected"]:
        return True
    # Four-character Chinese wake words commonly lose or substitute one CTC
    # character.  Pinyin similarity catches homophone substitutions such as
    # 科目/科慕 and remains stricter than accepting any "你好+..." text.
    return score["pinyin_ratio"] >= 0.50 or score["phonetic_ratio"] >= 0.50 or (
        score["text_ratio"] >= 0.75 and score["pinyin_ratio"] >= 0.40
    )


class _StreamController:
    """Queue command frames until enrollment is ready, then run streamed DAE."""

    def __init__(
        self,
        model: Any,
        prepared_future: Future[Any],
        wake_word: str,
        scratch: Path,
        *,
        chunk_seconds: float,
        overlap_seconds: float,
        min_stream_seconds: float | None = None,
        first_chunk_seconds: float | None = None,
    ):
        self.model = model
        self.future = prepared_future
        self.dae_future = getattr(prepared_future, "dae_ready", prepared_future)
        self.buffer_bytes = 0
        self.wake_word = wake_word
        self.scratch = scratch
        self.chunk_seconds = chunk_seconds
        self.first_chunk_seconds = (
            chunk_seconds if first_chunk_seconds is None else first_chunk_seconds
        )
        self.overlap_seconds = overlap_seconds
        self.min_stream_seconds = float(
            self.first_chunk_seconds
            if min_stream_seconds is None
            else min_stream_seconds
        )
        self.buffer: list[bytes] = []
        self.stream: Any | None = None
        self.error: str | None = None
        self.started_at: float | None = None
        self.target_cache = None
        self.first_window_presence = None
        self.endpoint_reason = None

    def _start_if_ready(self) -> None:
        if (
            self.stream is not None
            or self.error is not None
            or not self.dae_future.done()
            or self.buffer_bytes < self.min_stream_seconds * SAMPLE_RATE * 2
        ):
            return
        try:
            # The fine-grained DAE-ready future can complete before references.
            # Legacy models return None and publish their prepared record.
            value = self.dae_future.result()
            prepared = (
                value
                if isinstance(value, dict)
                else getattr(self.model, "_prepared_enrollment", None)
            )
            if prepared is None:
                raise RuntimeError("enrollment completed without prepared state")
            if os.environ.get("TSASR_FIRST_WINDOW_PRESENCE") == "1":
                from tsasr_f210.first_window_presence import FirstWindowPresence
                self.first_window_presence = FirstWindowPresence(
                    self.model, self.future, self.scratch, prepared["session_id"],
                    lambda samples: bytes(self.stream._pcm[:samples * 2]),
                )
                prepared = dict(prepared, stable_prefix_callback=self.first_window_presence.on_piece)
            elif getattr(self.model, "presence_precompute", False):
                from tsasr_f210.presence_cache import PrefixSpeakerCache

                self.target_cache = PrefixSpeakerCache(
                    self.model, prepared.get("session_id", "stream")
                )
                prepared = dict(
                    prepared, stable_prefix_callback=self.target_cache.on_piece
                )
                if os.environ.get("TSASR_PRESENCE_FREEZE_AT_ENDPOINT") == "1":
                    prepared["command_endpoint_callback"] = self.target_cache.freeze
            from voice_assistant.streaming_dae import StreamingDAE

            self.stream = StreamingDAE(
                self.model,
                prepared,
                self.wake_word,
                self.scratch,
                chunk=self.chunk_seconds,
                overlap=self.overlap_seconds,
                first_chunk=self.first_chunk_seconds,
            )
            self.started_at = time.perf_counter()
            if self.endpoint_reason is not None:
                self.stream.mark_endpoint(reason=self.endpoint_reason)
            queued, self.buffer = self.buffer, []
            self.buffer_bytes = 0
            for frame in queued:
                self.stream.push(frame)
        except BaseException as exc:  # surfaced as a safe full-DAE fallback
            self.error = f"stream setup failed: {type(exc).__name__}: {exc}"

    def push(self, frame: bytes) -> None:
        if self.error is not None:
            return
        self.buffer.append(frame)
        self.buffer_bytes += len(frame)
        self._start_if_ready()
        if self.stream is not None and self.buffer:
            queued, self.buffer = self.buffer, []
            self.buffer_bytes = 0
            try:
                for item in queued:
                    self.stream.push(item)
            except Exception as exc:
                self.error = f"stream push failed: {type(exc).__name__}: {exc}"

    def mark_endpoint(self, reason="command_endpoint_ready"):
        self.endpoint_reason = reason
        if self.stream is not None:
            return self.stream.mark_endpoint(reason=reason)
        return None

    def finish(self) -> Path | None:
        if self.error is not None:
            if self.stream is not None:
                self.stream.cancel()
            return None
        try:
            self.dae_future.result()
        except BaseException as exc:
            self.error = self.error or f"enrollment failed: {type(exc).__name__}: {exc}"
            return None
        # Short commands stay on the exact full-utterance path.  A chunked
        # bidirectional DAE has no opportunity to overlap for them.
        if (
            self.stream is None
            and self.buffer_bytes < self.min_stream_seconds * SAMPLE_RATE * 2
        ):
            return None
        self._start_if_ready()
        if self.stream is None:
            return None
        self.mark_endpoint()
        try:
            for item in self.buffer:
                self.stream.push(item)
            self.buffer.clear()
            path = self.stream.finish()
            if path is None and self.stream.error is not None:
                self.error = str(self.stream.error)
            return path
        except BaseException as exc:
            self.error = f"stream finish failed: {type(exc).__name__}: {exc}"
            return None


class OnlineF210Pipeline:
    """Run one annotated long recording through a streaming F210 pipeline."""

    def __init__(
        self,
        *,
        model_root: Path,
        device: str = "npu:0",
        mode: str = "streaming",
        chunk_ms: int = 20,
        stream_chunk_seconds: float = 3.0,
        stream_overlap_seconds: float = 0.15,
        stream_first_chunk_seconds: float | None = None,
        threshold: float = 0.59,
        beams: int = 4,
        prefetch: bool = True,
        downsample: int = 1,
        lstm_manifest: Path | None = None,
        redim_manifest: Path | None = None,
        model: Any | None = None,
        scheduler_policy: str = "stage_v2",
        max_npu_concurrency: int = 2,
        trace_enabled: bool = False,
        presence_precompute: bool = False,
        speculative_enrollment: bool = False,
        endpoint_dae_prefetch: bool = False,
    ):
        if mode not in {"streaming", "full"}:
            raise ValueError("mode must be streaming or full")
        if chunk_ms <= 0 or 1000 % chunk_ms:
            raise ValueError("chunk_ms must be a positive divisor of 1000")
        if beams not in {1, 4}:
            raise ValueError("beams must be 1 or 4")
        self.model_root = Path(model_root).expanduser().resolve()
        self.device = device
        self.mode = mode
        self.chunk_samples = SAMPLE_RATE * chunk_ms // 1000
        self.stream_first_chunk_seconds = float(
            stream_chunk_seconds
            if stream_first_chunk_seconds is None
            else stream_first_chunk_seconds
        )
        if (
            not 0.2 <= self.stream_first_chunk_seconds <= stream_chunk_seconds
            or stream_overlap_seconds >= self.stream_first_chunk_seconds
        ):
            raise ValueError("invalid DAE first-window/overlap configuration")
        self.stream_chunk_seconds = float(stream_chunk_seconds)
        self.stream_overlap_seconds = float(stream_overlap_seconds)
        self.threshold = float(threshold)
        self.beams = int(beams)
        self.prefetch = bool(prefetch)
        self.downsample = max(1, int(downsample))
        self.lstm_manifest = lstm_manifest
        self.redim_manifest = redim_manifest
        self.model = model
        self.scheduler_policy = scheduler_policy
        self.max_npu_concurrency = max_npu_concurrency
        self.trace_enabled = trace_enabled
        self.presence_precompute = presence_precompute
        self.speculative_enrollment = speculative_enrollment
        self.endpoint_dae_prefetch = endpoint_dae_prefetch
        self._session_id = uuid.uuid4().hex
        self._worker: ThreadPoolExecutor | None = None
        self._future: Future[Any] | None = None
        self._scratch_dir = tempfile.TemporaryDirectory(prefix="asr_online_")
        self._scratch = Path(self._scratch_dir.name)
        self._wake_path = self._scratch / "wake.wav"
        self._command_path = self._scratch / "command.wav"

    def load_model(self) -> Any:
        if self.model is not None:
            return self.model
        from tsasr_f210 import F210ModelPaths, F210TSASR

        if self.trace_enabled:
            os.environ["TSASR_TRACE_ACL"] = "1"

        if self.device.startswith("npu"):
            if self.lstm_manifest is not None:
                os.environ.setdefault("TSASR_LSTM_MANIFEST", str(self.lstm_manifest))
            if self.redim_manifest is not None:
                os.environ.setdefault("TSASR_REDIM_MANIFEST", str(self.redim_manifest))
            os.environ.setdefault(
                "TSASR_PREFETCH_PRESENCE", "1" if self.prefetch else "0"
            )
        os.environ.setdefault("TSASR_NANO_NUM_BEAMS", str(self.beams))
        if self.downsample > 1:
            os.environ["TSASR_DAE_DOWNSAMPLE"] = str(self.downsample)
        from tsasr_f210.device import accelerator

        accelerator(self.device)
        lstm_manifest = self.lstm_manifest if self.device.startswith("npu") else None
        redim_manifest = self.redim_manifest if self.device.startswith("npu") else None
        self.model = F210TSASR(
            F210ModelPaths.from_root(self.model_root),
            device=self.device,
            threshold=self.threshold,
            nano_num_beams=self.beams,
            lstm_manifest=lstm_manifest,
            redim_manifest=redim_manifest,
            scheduler_policy=self.scheduler_policy,
            max_npu_concurrency=self.max_npu_concurrency,
            trace_enabled=self.trace_enabled,
        )
        if os.environ.get("TSASR_ASR_MODE", "nano") in {"ctc", "cascade"}:
            from tsasr_f210.demo_switches import install_from_env

            install_from_env(self.model)
        self.model.presence_precompute = self.presence_precompute
        if self.downsample > 1:
            from tsasr_f210.dae_downsample import install

            install(self.model, self.downsample)
        return self.model

    def begin_session(self, session_id=None):
        self._session_id = session_id or uuid.uuid4().hex
        scratch = self._scratch / self._session_id
        scratch.mkdir(parents=True, exist_ok=True)
        self._wake_path = scratch / "wake.wav"
        self._command_path = scratch / "command.wav"
        if self.model is not None:
            self.model._artifact_root = scratch
        return self._session_id

    def _submit_enrollment(
        self, wake_pcm: bytes, wake_word: str, verification=None
    ) -> Future[Any]:
        import soundfile as sf

        self._wake_path = self._wake_path.parent / ("wake_" + uuid.uuid4().hex + ".wav")
        sf.write(
            str(self._wake_path),
            np.frombuffer(wake_pcm, dtype="<i2"),
            SAMPLE_RATE,
            subtype="PCM_16",
        )
        model = self.load_model()
        if self._worker is None:
            self._worker = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="online_enrollment"
            )
        if hasattr(model, "start_enrollment") and self.prefetch:
            plan = model.start_enrollment(
                self._wake_path, wake_word, self._session_id, verification=verification
            )
            plan.complete.dae_ready = plan.dae_ready
            self._future = plan.complete
            return plan.complete
        if not self.prefetch:
            model.prepare_enrollment(self._wake_path, wake_word)
            future: Future[Any] = Future()
            future.set_result(getattr(model, "_prepared_enrollment", None))
            self._future = future
            return future
        self._future = self._worker.submit(
            model.prepare_enrollment, self._wake_path, wake_word
        )
        return self._future

    def _infer_with_streamed_b(
        self, wake_word: str, command_pcm: bytes, b_path: Path, target_cache=None,
        presence_future=None,
    ) -> dict[str, Any]:
        import soundfile as sf

        model = self.load_model()
        sf.write(
            str(self._command_path),
            np.frombuffer(command_pcm, dtype="<i2"),
            SAMPLE_RATE,
            subtype="PCM_16",
        )
        if self._future is not None and hasattr(self._future, "dae_ready"):
            result = model.infer_plan(
                self._future,
                self._command_path,
                b_path,
                num_beams=self.beams,
                streamed=True,
                target_cache=target_cache,
                presence_future=presence_future,
            )
            if target_cache is not None:
                result["presence_precompute"] = dict(
                    hits=target_cache.hits, misses=target_cache.misses
                )
            return result
        prepared = (
            self._future.result()
            if self._future is not None
            else getattr(model, "_prepared_enrollment", None)
        )
        if prepared is None:
            prepared = getattr(model, "_prepared_enrollment", None)
        if prepared is None:
            return model.infer(
                self._wake_path, self._command_path, wake_word, num_beams=self.beams
            )
        if target_cache is not None:
            prepared = dict(
                prepared,
                references=dict(
                    prepared.get("references") or {}, target_cache=target_cache
                ),
            )
        result = model.infer_prepared(
            prepared, self._command_path, b_path, num_beams=self.beams
        )
        if target_cache is not None:
            result["presence_precompute"] = dict(
                hits=target_cache.hits, misses=target_cache.misses
            )
        return result

    def _infer_full_command(self, wake_word):
        model = self.load_model()
        future = self._future
        if future is None or not hasattr(future, "dae_ready"):
            if future is not None:
                future.result()
            return model.infer(
                self._wake_path, self._command_path, wake_word, num_beams=self.beams
            )
        ready = future.dae_ready
        command = model.runtime.submit(
            self._session_id,
            "full_command_dae",
            lambda: model.separate_command(
                ready.result(), self._command_path, wake_word
            ),
            depends=(ready,),
            priority=2,
        )
        b_path = command.result()
        return model.infer_plan(
            future, self._command_path, b_path, num_beams=self.beams
        )

    def warmup(self, wake_audio: Path, command_audio: Path) -> dict[str, Any]:
        """Execute one complete resident request before accepting live data.

        Loading weights and OM objects does not compile every DAE/presence/Nano
        shape.  A real request would otherwise pay that cold cost, especially
        on the first enrollment DAE.  The returned timings are startup-only
        and are intentionally excluded from later request measurements.
        """
        model = self.load_model()
        started = time.perf_counter()
        result = model.infer(
            Path(wake_audio).expanduser().resolve(),
            Path(command_audio).expanduser().resolve(),
            "你好科慕",
            num_beams=self.beams,
        )
        return {
            "seconds": time.perf_counter() - started,
            "output": result.get("output"),
            "stage_timings": result.get("stage_timings"),
        }

    def _ctc_wake(self, pcm: bytes) -> str:
        """Decode one endpointed wake utterance with resident Nano CTC."""
        import torch
        from funasr.utils.load_utils import extract_fbank

        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0
        nano = self.load_model().nano_wrapper.model
        speech, lengths = extract_fbank(
            audio, frontend=self.load_model().nano_wrapper.kwargs["frontend"]
        )
        with torch.inference_mode(), torch.autocast(
            self.device.split(":")[0],
            dtype=torch.float16,
            enabled=self.device.split(":")[0] != "cpu",
        ):
            encoded, encoded_lengths = nano.encode(
                speech.to(self.device), lengths.to(self.device)
            )
            decoded, _ = nano.ctc_decoder(encoded, encoded_lengths)
            ids = nano.ctc.ctc_lo(decoded).argmax(-1)[0]
            ids = torch.unique_consecutive(ids).cpu().tolist()
            text = nano.ctc_tokenizer.decode([i for i in ids if i != nano.blank_id])
        return text.replace("<|nospeech|>", "").strip()

    def run_detected(
        self, annotation: AudioAnnotation, *, realtime: bool = False
    ) -> dict[str, Any]:
        from stream_protocol import PcmStreamSession

        audio = load_pcm16(annotation.audio)
        session = PcmStreamSession(self, annotation.wake_word)
        started = time.perf_counter()
        result = None
        try:
            for offset in range(0, len(audio), self.chunk_samples):
                end = min(len(audio), offset + self.chunk_samples)
                if realtime:
                    time.sleep(
                        max(0, started + end / SAMPLE_RATE - time.perf_counter())
                    )
                events = session.push(pcm16(audio[offset:end]), offset / SAMPLE_RATE)
                for event in events:
                    if event.get("event") == "result":
                        result = event["result"]
                if result is not None:
                    break
            if result is None:
                events = session.flush(wait=True)
                result = next(
                    (e["result"] for e in events if e.get("event") == "result"), None
                )
            if result is None:
                raise RuntimeError(
                    f"online endpointing failed: wake_text={session.wake_ctc_text!r}"
                )
            result.update(
                input_audio=str(annotation.audio),
                annotation=dict(
                    wake_start=annotation.wake_start,
                    wake_end=annotation.wake_end,
                    command_start=annotation.command_start,
                    command_end=annotation.command_end,
                    label=annotation.label,
                ),
            )
            return result
        finally:
            session.close()

    def run(
        self, annotation: AudioAnnotation, *, realtime: bool = False
    ) -> dict[str, Any]:
        import soundfile as sf

        self.begin_session()
        audio = load_pcm16(annotation.audio)
        duration = len(audio) / SAMPLE_RATE
        if annotation.command_end > duration + 1 / SAMPLE_RATE:
            raise ValueError(
                f"command_end {annotation.command_end} exceeds audio duration {duration:.3f}"
            )
        model = self.load_model()
        wake_start = max(0, round(annotation.wake_start * SAMPLE_RATE))
        wake_end = round(annotation.wake_end * SAMPLE_RATE)
        command_start = round(annotation.command_start * SAMPLE_RATE)
        command_end = round(annotation.command_end * SAMPLE_RATE)
        wake_pcm = pcm16(audio[wake_start:wake_end])
        command_pcm_parts: list[bytes] = []
        future: Future[Any] | None = None
        stream_controller: _StreamController | None = None
        event_times: dict[str, float] = {}
        run_started = time.perf_counter()
        last_feed = run_started
        for offset in range(0, len(audio), self.chunk_samples):
            end = min(len(audio), offset + self.chunk_samples)
            if future is None and end >= wake_end:
                event_times["wake_end_seen"] = time.perf_counter()
                future = self._submit_enrollment(wake_pcm, annotation.wake_word)
                # A short command cannot overlap a complete streaming window.
                # Starting a chunked bidirectional DAE in that case only adds
                # a second separation pass, so use the exact full-utterance
                # path after enrollment instead.
                if (
                    self.mode == "streaming"
                    and annotation.command_end - annotation.command_start
                    >= self.stream_first_chunk_seconds
                ):
                    stream_controller = _StreamController(
                        model,
                        future,
                        annotation.wake_word,
                        self._scratch / self._session_id / "stream",
                        chunk_seconds=self.stream_chunk_seconds,
                        overlap_seconds=self.stream_overlap_seconds,
                        first_chunk_seconds=self.stream_first_chunk_seconds,
                    )
            left = max(offset, command_start)
            right = min(end, command_end)
            if right > left:
                frame = pcm16(audio[left:right])
                command_pcm_parts.append(frame)
                if stream_controller is not None:
                    stream_controller.push(frame)
                last_feed = time.perf_counter()
            if realtime:
                time.sleep(
                    max(0, run_started + end / SAMPLE_RATE - time.perf_counter())
                )
        if future is None:
            raise RuntimeError("wake-end event was not reached")
        event_times["command_end_seen"] = time.perf_counter()
        command_pcm = b"".join(command_pcm_parts)
        if not command_pcm:
            raise ValueError("annotation produced an empty command segment")
        b_path = stream_controller.finish() if stream_controller is not None else None
        event_times["stream_finished"] = time.perf_counter()
        infer_started = time.perf_counter()
        if b_path is not None:
            result = self._infer_with_streamed_b(
                annotation.wake_word,
                command_pcm,
                b_path,
                stream_controller.target_cache,
            )
        else:
            import soundfile as sf

            sf.write(
                str(self._command_path),
                np.frombuffer(command_pcm, dtype="<i2"),
                SAMPLE_RATE,
                subtype="PCM_16",
            )
            result = self._infer_full_command(annotation.wake_word)
        infer_finished = time.perf_counter()
        result.update(
            {
                "input_audio": str(annotation.audio),
                "wake_word": annotation.wake_word,
                "mode": self.mode,
                "streamed_dae": b_path is not None,
                "stream_error": stream_controller.error
                if stream_controller is not None
                else None,
                "audio_seconds": duration,
                "wake_seconds": annotation.wake_end - annotation.wake_start,
                "command_seconds": annotation.command_end - annotation.command_start,
                "annotation": {
                    "wake_start": annotation.wake_start,
                    "wake_end": annotation.wake_end,
                    "command_start": annotation.command_start,
                    "command_end": annotation.command_end,
                    "label": annotation.label,
                },
                "online_timing": {
                    "wake_end_to_command_end_seconds": event_times["command_end_seen"]
                    - event_times["wake_end_seen"],
                    "post_command_seconds": infer_finished
                    - event_times["command_end_seen"],
                    "post_last_frame_seconds": infer_finished - last_feed,
                    "stream_finish_seconds": event_times["stream_finished"]
                    - event_times["command_end_seen"],
                    "inference_seconds": infer_finished - infer_started,
                    "wall_seconds": infer_finished - run_started,
                    "realtime": realtime,
                },
            }
        )
        return result

    def close(self) -> None:
        if self._worker is not None:
            self._worker.shutdown(wait=True, cancel_futures=True)
            self._worker = None
        if self.model is not None and hasattr(self.model, "close"):
            self.model.close()
        if (
            self.model is not None
            and hasattr(self.model, "runtime")
            and self.trace_enabled
        ):
            self.model.runtime.trace.write(self._scratch / "trace.json")
        self._scratch_dir.cleanup()

    def __enter__(self) -> "OnlineF210Pipeline":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
