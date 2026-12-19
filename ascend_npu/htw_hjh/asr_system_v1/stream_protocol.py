"""Nonblocking, sample-clocked PCM sessions with isolated inference futures."""

from __future__ import annotations
import base64, math, time, uuid
from concurrent.futures import ThreadPoolExecutor, Future
import numpy as np
from pipeline import _StreamController, _wake_matches, _wake_similarity


class PcmStreamSession:
    def __init__(
        self,
        pipeline,
        wake_word,
        *,
        threshold=0.012,
        wake_silence_ms=350,
        command_silence_ms=700,
        vad="webrtc",
        max_command_seconds=120,
        max_pending_seconds=120,
    ):
        from voice_assistant.core import Segmenter

        self.pipeline = pipeline
        self.model = pipeline.load_model()
        self.wake_word = wake_word
        self.threshold = threshold
        self.wake_silence_ms = wake_silence_ms
        self.command_silence_ms = command_silence_ms
        self.Segmenter = Segmenter
        self.max_command_seconds = max_command_seconds
        self.max_pending_bytes = round(max_pending_seconds * 32000)
        self.speech_detector = None
        if vad == "webrtc":
            try:
                import webrtcvad

                detector = webrtcvad.Vad(2)
                self.speech_detector = lambda pcm: detector.is_speech(pcm, 16000)
            except ImportError:
                pass
        self.vad = "webrtc" if self.speech_detector else "energy"
        self.session_id = uuid.uuid4().hex
        if hasattr(pipeline, "begin_session"):
            pipeline.begin_session(self.session_id)
        self._executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="pcm_control"
        )
        self.closed = False
        self.state = "wake"
        self.started_wall = time.perf_counter()
        self.wake_ctc_text = ""
        self.wake_segmenter = self._segmenter(wake_silence_ms)
        self.command_segmenter = None
        self.future = None
        self.stream = None
        self.wake_future = None
        self.result_future = None
        self._pending = []
        self._pending_size = 0
        self._wake_pcm = None
        self._silence = []
        self._stream_samples = 0
        self._tail = bytearray()
        self._timeline_start = None
        self._received_bytes = 0
        self._processed_samples = 0
        self.frames_seen = 0
        self.event_times = dict(
            wake_endpoint=None,
            command_start=None,
            command_speech_end=None,
            command_endpoint=None,
        )
        self.capture_origin_wall = None
        self._verification = None
        self._candidate = None
        self._candidate_pcm = None
        self._candidate_futures = []
        self._candidate_attempts = 0
        self._candidate_discarded = 0
        self._candidate_cancelled_queued = 0
        self._candidate_discarded_compute = 0

    def _segmenter(self, silence):
        return self.Segmenter(
            self.threshold,
            silence,
            min_ms=180,
            max_seconds=self.max_command_seconds,
            speech_detector=self.speech_detector,
        )

    def _event(self, name, **fields):
        return dict(event=name, time=time.time(), session_id=self.session_id, **fields)

    def _ctc(self, pcm):
        guard = (
            self.model.device_execution("wake_ctc")
            if hasattr(self.model, "device_execution")
            else None
        )
        if guard:
            with guard, self.model.runtime.nano_lock:
                return self.pipeline._ctc_wake(pcm)
        return self.pipeline._ctc_wake(pcm)

    def _feed_one(self, frame, timestamp):
        if self.state in ("result", "processing", "closed", "failed"):
            return []
        if self.state == "verifying":
            self._pending_size += len(frame)
            if self._pending_size > self.max_pending_bytes:
                raise BufferError("wake verification audio buffer exceeded")
            self._pending.append((frame, timestamp))
            return []
        if self.state == "wake":
            utterance = self.wake_segmenter.feed(frame, timestamp)
            if utterance is not None:
                self.event_times["wake_endpoint"] = timestamp + 0.02
                self._wake_pcm = utterance.pcm
                self.state = "verifying"
                runtime = getattr(self.model, "runtime", None)
                if runtime:
                    runtime.trace.ready(
                        "wake_segment_ready",
                        session_id=self.session_id,
                        audio_timestamp=timestamp + 0.02,
                    )
                    self.wake_future = runtime.submit(
                        self.session_id,
                        "wake_ctc_task",
                        lambda: self._ctc(utterance.pcm),
                        priority=0,
                    )
                else:
                    self.wake_future = self._executor.submit(self._ctc, utterance.pcm)
                if getattr(self.pipeline, "speculative_enrollment", False):
                    self._verification = Future()
                    self.future = self.pipeline._submit_enrollment(
                        self._wake_pcm, self.wake_word, verification=self._verification
                    )
            return []
        was_started = bool(self.command_segmenter.frames)
        utterance = self.command_segmenter.feed(frame, timestamp)
        if utterance is not None:
            # Feed precisely the retained utterance, including its 100ms tail.
            # Previously submitted frames are always an exact prefix.
            if self.stream is not None:
                self.stream.mark_endpoint()
                remaining = utterance.pcm[self._stream_samples * 2 :]
                if remaining:
                    self.stream.push(remaining)
                    self._stream_samples += len(remaining) // 2
            self._silence.clear()
            self.event_times["command_speech_end"] = utterance.speech_ended
            self.event_times["command_endpoint"] = timestamp + 0.02
            endpoint_wall = time.perf_counter()
            self.state = "processing"
            if hasattr(self.model, "runtime"):
                self.model.runtime.trace.ready(
                    "command_endpoint_ready",
                    session_id=self.session_id,
                    audio_timestamp=timestamp + 0.02,
                    speech_end=utterance.speech_ended,
                )
            self.result_future = self._executor.submit(
                self._finish_command, utterance, endpoint_wall
            )
            return []
        if not was_started and self.command_segmenter.frames:
            initial = b"".join(self.command_segmenter.frames)
            self.event_times["command_start"] = self.command_segmenter.started
            if self.stream is not None:
                self.stream.push(initial)
                self._stream_samples = len(initial) // 2
        elif was_started and self.stream is not None:
            if self.command_segmenter.silence:
                self._silence.append(frame)
            else:
                pending = b"".join(self._silence) + frame
                self._silence.clear()
                self.stream.push(pending)
                self._stream_samples += len(pending) // 2
        self._maybe_prefetch_command()
        return []

    def _maybe_prefetch_command(self):
        if not getattr(self.pipeline, "endpoint_dae_prefetch", False):
            return
        segment = self.command_segmenter
        if segment.silence == 0:
            if self._candidate is not None:
                if self._candidate.cancel():
                    self._candidate_cancelled_queued += 1
                else:
                    self._candidate_discarded_compute += 1
                self._candidate_discarded += 1
                self._candidate = self._candidate_pcm = None
            return
        start_after_ms = 300 if self.stream is not None else 100
        if (
            segment.silence != start_after_ms
            or segment.voiced < 180
            or self._candidate_attempts - self._candidate_cancelled_queued >= 2
        ):
            return
        retained = segment.retained_frames()
        pcm_bytes = sum(map(len, retained))
        if self.stream is not None and (
            self.stream.stream is not None
            or pcm_bytes >= self.stream.min_stream_seconds * 32000
        ):
            return
        if (
            pcm_bytes > 3 * 32000
            or self.future is None
            or not hasattr(self.future, "dae_ready")
        ):
            return
        import soundfile as sf

        # Only reuse the candidate if the confirmed utterance has the same PCM.
        pcm = b"".join(retained)
        self._candidate_attempts += 1
        name = f"candidate_{self._candidate_attempts}"
        path = self.pipeline._command_path.parent / (name + ".wav")
        sf.write(str(path), np.frombuffer(pcm, dtype="<i2"), 16000, subtype="PCM_16")
        ready = self.future.dae_ready
        self._candidate_pcm = pcm
        self._candidate = self.model.runtime.submit(
            self.session_id,
            "endpoint_command_candidate",
            lambda: self.model.separate_command(
                ready.result(), path, self.wake_word, output_name=name + "_B.wav"
            ),
            depends=(ready,),
            priority=2,
        )
        self._candidate_futures.append(self._candidate)
        self.model.runtime.trace.ready(
            "command_audio_prefix_ready",
            session_id=self.session_id,
            samples=len(pcm) // 2,
            speculative_endpoint=True,
        )

    def poll(self):
        if self.closed:
            return []
        events = []
        if self.state == "verifying" and self.wake_future.done():
            try:
                self.wake_ctc_text = self.wake_future.result()
            except BaseException as exc:
                if self._verification is not None and not self._verification.done():
                    self._verification.set_exception(exc)
                self.state = "failed"
                raise
            matched = _wake_matches(self.wake_word, self.wake_ctc_text)
            similarity = _wake_similarity(self.wake_word, self.wake_ctc_text)
            if hasattr(self.model, "runtime"):
                self.model.runtime.trace.ready(
                    "wake_ctc_done", session_id=self.session_id, matched=matched
                )
            if matched:
                if self._verification is not None:
                    self._verification.set_result(True)
                else:
                    self.future = self.pipeline._submit_enrollment(
                        self._wake_pcm, self.wake_word
                    )
                if self.pipeline.mode == "streaming":
                    self.stream = _StreamController(
                        self.model,
                        self.future,
                        self.wake_word,
                        self.pipeline._scratch / self.session_id / "stream",
                        chunk_seconds=self.pipeline.stream_chunk_seconds,
                        overlap_seconds=self.pipeline.stream_overlap_seconds,
                        first_chunk_seconds=self.pipeline.stream_first_chunk_seconds,
                    )
                self.command_segmenter = self._segmenter(self.command_silence_ms)
                self.state = "command"
                events.append(
                    self._event(
                        "wake_detected",
                        ctc_text=self.wake_ctc_text,
                        wake_word=self.wake_word,
                        wake_similarity=similarity,
                        enrollment_prefetch=True,
                    )
                )
                if hasattr(self.model, "runtime"):
                    self.model.runtime.trace.ready(
                        "wake_verified", session_id=self.session_id
                    )
            else:
                if self._verification is not None:
                    self._verification.set_exception(RuntimeError("wake_rejected"))
                    self._verification = None
                    self.future = None
                self.state = "wake"
                events.append(
                    self._event(
                        "wake_rejected",
                        ctc_text=self.wake_ctc_text,
                        wake_similarity=similarity,
                    )
                )
            pending, self._pending = self._pending, []
            self._pending_size = 0
            for frame, timestamp in pending:
                events.extend(self._feed_one(frame, timestamp))
        if self.state == "processing" and self.result_future.done():
            self.state = "failed"
            result = self.result_future.result()
            self.state = "result"
            events.append(self._event("result", result=result))
        return events

    def push(self, pcm, timestamp=None):
        if self.closed:
            raise RuntimeError("session closed")
        events = self.poll()
        if not pcm:
            return events
        if timestamp is not None and (not math.isfinite(timestamp) or timestamp < 0):
            raise ValueError("invalid audio timestamp")
        if self._timeline_start is None:
            self._timeline_start = 0.0 if timestamp is None else timestamp
            self.capture_origin_wall = time.perf_counter() - self._timeline_start
        expected = self._timeline_start + self._received_bytes / 32000
        if timestamp is not None and abs(timestamp - expected) > 1 / 16000 + 1e-8:
            raise ValueError(
                f"noncontiguous timestamp: expected {expected:.6f}, got {timestamp:.6f}"
            )
        self._received_bytes += len(pcm)
        self.frames_seen = self._received_bytes // 2
        self._tail.extend(pcm)
        while len(self._tail) >= 640:
            frame = bytes(self._tail[:640])
            del self._tail[:640]
            when = self._timeline_start + self._processed_samples / 16000
            self._processed_samples += 320
            events.extend(self._feed_one(frame, when))
        return events + self.poll()

    def _finish_command(self, utterance, endpoint_wall):
        import soundfile as sf

        b_path = self.stream.finish() if self.stream is not None else None
        stream_finished = time.perf_counter()
        sf.write(
            str(self.pipeline._command_path),
            np.frombuffer(utterance.pcm, dtype="<i2"),
            16000,
            subtype="PCM_16",
        )
        candidate_used = False
        if (
            b_path is None
            and self._candidate is not None
            and self._candidate_pcm == utterance.pcm
        ):
            try:
                candidate_path = self._candidate.result()
                result = self.model.infer_plan(
                    self.future,
                    self.pipeline._command_path,
                    candidate_path,
                    num_beams=self.pipeline.beams,
                )
                candidate_used = True
            except Exception:
                self._candidate_discarded += 1
        if candidate_used:
            pass
        elif b_path is not None:
            result = self.pipeline._infer_with_streamed_b(
                self.wake_word, utterance.pcm, b_path, self.stream.target_cache,
                presence_future=(self.stream.first_window_presence.future
                                 if self.stream.first_window_presence is not None else None),
            )
        else:
            # A streaming failure is explicit; full DAE retains the original
            # utterance, including pauses, and the same presence decision.
            if hasattr(self.pipeline, "_infer_full_command"):
                result = self.pipeline._infer_full_command(self.wake_word)
            else:
                self.future.result()
                result = self.model.infer(
                    self.pipeline._wake_path,
                    self.pipeline._command_path,
                    self.wake_word,
                    num_beams=self.pipeline.beams,
                )
        finished = time.perf_counter()
        dae_windows = []
        if self.stream is not None and self.stream.stream is not None:
            dae_windows = [dict(item, seconds=float(item.get("samples", 0)) / 16000.0)
                           for item in self.stream.stream.timings]
            if self.stream.stream.tail_info is not None:
                tail = dict(self.stream.stream.tail_info)
                tail["seconds"] = float(tail.get("samples", 0)) / 16000.0
                tail["kind"] = "tail"
                dae_windows.append(tail)
        dae_input = {
            "enrollment_samples": None,
            "command_samples": len(utterance.pcm) // 2,
            "command_seconds": len(utterance.pcm) / 32000.0,
            "mode": "stream_windows" if dae_windows else "full_command",
            "windows": dae_windows,
        }
        try:
            prepared_value = getattr(self.future, "dae_ready", self.future).result()
            if isinstance(prepared_value, dict):
                waveform = prepared_value.get("waveform")
                if waveform is not None:
                    dae_input["enrollment_samples"] = int(waveform.shape[-1])
                    dae_input["enrollment_seconds"] = int(waveform.shape[-1]) / 16000.0
        except Exception:
            pass
        timing = dict(
            post_command_seconds=finished - endpoint_wall,
            inference_seconds=finished - stream_finished,
            stream_finish_seconds=stream_finished - endpoint_wall,
            wall_seconds=finished - self.started_wall,
        )
        if self.capture_origin_wall is not None:
            timing["source_speech_end_to_result_seconds"] = finished - (
                self.capture_origin_wall + utterance.speech_ended
            )
            timing["source_endpoint_to_result_seconds"] = finished - (
                self.capture_origin_wall + self.event_times["command_endpoint"]
            )
        result.update(
            mode="pcm_stream",
            wake_ctc_text=self.wake_ctc_text,
            streamed_dae=b_path is not None,
            stream_error=self.stream.error if self.stream else None,
            endpoint_dae_prefetch=dict(
                used=candidate_used,
                b_filename=candidate_path.name if candidate_used else None,
                attempts=self._candidate_attempts,
                discarded=self._candidate_discarded,
                cancelled_before_start=self._candidate_cancelled_queued,
                discarded_after_start=self._candidate_discarded_compute,
            ),
            endpoint_detection=dict(self.event_times),
            online_timing=timing,
            dae_input=dae_input,
            session_id=self.session_id,
            vad=self.vad,
            streaming_config=dict(
                first_chunk_seconds=self.pipeline.stream_first_chunk_seconds
                if hasattr(self.pipeline, "stream_first_chunk_seconds")
                else None,
                chunk_seconds=self.pipeline.stream_chunk_seconds,
                overlap_seconds=self.pipeline.stream_overlap_seconds,
            ),
            stream_window_timings=self.stream.stream.timings
            if self.stream and self.stream.stream
            else [],
        )
        return result

    def flush(self, wait=False, timeout=180):
        events = self.poll()
        if self._tail:
            if len(self._tail) % 2:
                raise ValueError("incomplete PCM sample on flush")
            padding = 640 - len(self._tail)
            events.extend(self.push(b"\x00" * padding))
        # Monotonic continuation of the received sample clock.
        events.extend(self.push(b"\x00" * (320 * 2 * 40)))
        if wait:
            deadline = time.perf_counter() + timeout
            while (
                self.state in ("verifying", "processing")
                and time.perf_counter() < deadline
            ):
                time.sleep(0.01)
                events.extend(self.poll())
            # CTC may have just switched to command after the silence arrived;
            # replay above handles that case using original frame timestamps.
            if self.state in ("verifying", "processing"):
                raise TimeoutError("PCM flush timed out")
        return events

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self._verification is not None and not self._verification.done():
            self._verification.set_exception(RuntimeError("session_closed"))
        if hasattr(self.model, "runtime"):
            self.model.runtime.scheduler.cancel_session(
                self.session_id, wait_running=True
            )
        for future in (
            self.wake_future,
            self.result_future,
            self.future,
            *self._candidate_futures,
        ):
            if future is not None:
                try:
                    future.result()
                except Exception:
                    pass
        if self.stream is not None and self.stream.stream is not None:
            self.stream.stream.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self.state = "closed"


def decode_pcm_request(value):
    encoded = value.get("pcm16_base64", value.get("pcm"))
    if not isinstance(encoded, str):
        raise ValueError("audio event requires pcm16_base64")
    return base64.b64decode(encoded, validate=True)


def encode_pcm(pcm):
    return base64.b64encode(pcm).decode("ascii")
