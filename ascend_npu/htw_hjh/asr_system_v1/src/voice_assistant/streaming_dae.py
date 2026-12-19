"""Bounded sliding-window DAE preserving every sample and stable offsets."""

from __future__ import annotations
from contextlib import ExitStack, nullcontext
import os, queue, threading, time
from pathlib import Path
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


class StreamingDAE:
    def __init__(
        self,
        model,
        prepared,
        text,
        scratch,
        chunk=3.0,
        overlap=0.15,
        first_chunk=None,
        max_seconds=120,
        max_pending=64,
    ):
        self.model = model
        self.prepared = prepared
        self.text = text
        self.scratch = Path(scratch)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.chunk = round(chunk * SAMPLE_RATE)
        self.overlap = round(overlap * SAMPLE_RATE)
        if self.chunk < 3200 or not 0 <= self.overlap < self.chunk:
            raise ValueError("DAE chunk must be >= .2s and overlap < chunk")
        self.first_chunk = round(
            (chunk if first_chunk is None else first_chunk) * SAMPLE_RATE
        )
        if (
            not 3200 <= self.first_chunk <= self.chunk
            or self.overlap >= self.first_chunk
        ):
            raise ValueError(
                "first DAE window must be >= .2s, <= regular window, and greater than overlap"
            )
        self._window_samples = self.first_chunk
        self.stride = self.chunk - self.overlap
        self._pcm = bytearray()
        self.next_start = 0
        self.covered_until = 0
        self.pieces = []
        self.error = None
        self.jobs = queue.Queue(maxsize=max_pending)
        self.count = 0
        self.finished = False
        self.max_samples = round(max_seconds * SAMPLE_RATE)
        self._cancel = threading.Event()
        self.timings = []
        self._queued_times = {}
        self._window_info = {}
        self._path = None
        self._endpoint_lock = threading.Lock()
        self._endpoint_callback_done = threading.Event()
        self.endpoint_status = dict(marked=False, callback_state="not_requested")
        self.tail_info = None
        self.profile_directory = os.environ.get("TSASR_DAE_PROFILE_DIR")
        self.profile_paths = []
        self._window_profiles = {}
        self.worker = threading.Thread(target=self._run, name="stream_dae", daemon=True)
        self.worker.start()

    @property
    def buffer(self):
        return np.frombuffer(self._pcm, dtype="<i2").astype(np.float32) / 32768.0

    def _window(self, start, end):
        return (
            np.frombuffer(bytes(self._pcm[2 * start : 2 * end]), dtype="<i2").astype(
                np.float32
            )
            / 32768.0
        )

    def _submit(self, start, end, *, is_tail=False):
        previous_coverage = self.covered_until
        self._queued_times[start] = time.perf_counter()
        self._window_info[start] = dict(
            is_tail=is_tail,
            new_samples=max(0, end - previous_coverage),
            overlap_samples=max(0, min(previous_coverage, end) - start),
        )
        if hasattr(self.model, "runtime"):
            self.model.runtime.trace.ready(
                "command_dae_chunk_ready",
                session_id=self.prepared.get("session_id"),
                start_sample=start,
                end_sample=end,
                **self._window_info[start],
            )
        try:
            self.jobs.put_nowait((start, self._window(start, end)))
        except queue.Full as exc:
            self.error = BufferError("stream DAE queue limit exceeded")
            raise self.error from exc
        self.covered_until = max(self.covered_until, end)

    def push(self, pcm):
        if self.finished:
            raise RuntimeError("cannot push after finish")
        if len(pcm) % 2:
            raise ValueError("PCM must contain complete int16 samples")
        if (len(self._pcm) + len(pcm)) // 2 > self.max_samples:
            raise BufferError("command exceeds maximum DAE duration")
        self._pcm.extend(pcm)
        total = len(self._pcm) // 2
        while self.next_start + self._window_samples <= total:
            end = self.next_start + self._window_samples
            self._submit(self.next_start, end)
            self.next_start = end - self.overlap
            self._window_samples = self.chunk

    def mark_endpoint(self, reason="command_endpoint_ready"):
        """Signal the optimization boundary without waiting for model work.

        The controller may call this before pushing the last retained PCM.
        ``finish`` is an idempotent fallback. The optional session-local
        callback is installed only by the explicit prefetch-freeze candidate;
        it may cancel queued speaker work, never in-flight device operations.
        Callback failure leaves the original DAE/audio path intact and is
        reported instead of converting a scheduling experiment into failure.
        """
        with self._endpoint_lock:
            if self.endpoint_status["marked"]:
                return dict(self.endpoint_status)
            callback = self.prepared.get("command_endpoint_callback")
            self.endpoint_status = dict(
                marked=True, time=time.perf_counter(), reason=reason,
                samples_at_mark=len(self._pcm) // 2,
                callback_state="pending" if callback is not None else "disabled",
            )
        try:
            runtime = getattr(self.model, "runtime", None)
            if runtime is not None:
                runtime.trace.ready(
                    "command_dae_endpoint_marked",
                    session_id=self.prepared.get("session_id"), reason=reason,
                    samples_at_mark=len(self._pcm) // 2,
                )
            if callback is not None:
                started = time.perf_counter()
                try:
                    result = callback(reason=reason)
                except Exception as error:
                    update = dict(callback_state="failed", callback_error=repr(error),
                                  fallback_reason="prefix_freeze_failed_keep_original_path")
                else:
                    update = dict(callback_state="completed", callback_result=result)
                update["callback_wall_seconds"] = time.perf_counter() - started
                with self._endpoint_lock:
                    self.endpoint_status.update(update)
                if runtime is not None:
                    runtime.trace.ready(
                        "command_dae_endpoint_callback_done",
                        session_id=self.prepared.get("session_id"),
                        callback_state=update["callback_state"],
                        fallback_reason=update.get("fallback_reason"),
                    )
        finally:
            # Even a diagnostic trace error must not strand another finisher.
            self._endpoint_callback_done.set()
        with self._endpoint_lock:
            return dict(self.endpoint_status)

    def finish(self):
        if self.finished:
            return self._path
        self.mark_endpoint(reason="stream_finish")
        # A concurrent controller endpoint notification may still be inside
        # the short admission/cancellation callback. Only the background
        # finisher waits for that CPU boundary; the callback never joins a
        # running model or waits for an accelerator operation.
        self._endpoint_callback_done.wait()
        self.finished = True
        total = len(self._pcm) // 2
        # A tail is needed whenever it covers new samples, even if < 200ms.
        if total > self.covered_until:
            self.tail_info = dict(
                start_sample=self.next_start, end_sample=total,
                samples=total - self.next_start,
                new_samples=total - self.covered_until,
                overlap_samples=max(0, self.covered_until - self.next_start),
                ready_time=time.perf_counter(),
                completed_windows_at_ready=len(self.pieces),
            )
            if hasattr(self.model, "runtime"):
                self.model.runtime.trace.ready(
                    "command_dae_tail_ready", session_id=self.prepared.get("session_id"),
                    **{k: v for k, v in self.tail_info.items() if k != "ready_time"},
                )
            self._submit(self.next_start, total, is_tail=True)
        if self.worker.is_alive():
            self.jobs.put(None)
        self.worker.join()
        if self.error is not None or not self.pieces:
            return None
        if self.profile_directory:
            from tsasr_f210.dae_profile import DaeProfile

            profile = DaeProfile(self.prepared.get("session_id"), "stitch", total_samples=total)
            with profile.activate(), profile.span("stitch"):
                self._path = self._stitch()
            self.profile_paths.append(str(profile.write(self.profile_directory)))
        else:
            self._path = self._stitch()
        return self._path

    def cancel(self):
        self._cancel.set()
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        if self.worker.is_alive():
            self.jobs.put(None)
        self.worker.join()

    def _run(self):
        try:
            import torch

            device = getattr(self.model, "device", None)
            if getattr(device, "type", None) == "npu":
                torch.npu.set_device(device)
            elif getattr(device, "type", None) == "cuda":
                torch.cuda.set_device(device)
            while True:
                job = self.jobs.get()
                if job is None or self._cancel.is_set():
                    return
                start, seg = job
                t = time.perf_counter()
                profile = None
                if self.profile_directory:
                    from tsasr_f210.dae_profile import DaeProfile

                    profile = DaeProfile(
                        self.prepared.get("session_id"), "window_" + str(start),
                        start_sample=start, end_sample=start + len(seg),
                        samples=len(seg), worker_backlog_wait_seconds=t - self._queued_times.get(start, t),
                        **self._window_info.get(start, {}),
                    )
                    self._window_profiles[start] = profile

                def separate(seg=seg, profile=profile, submitted=t):
                    if profile is None:
                        return self._separate(seg)
                    profile.metadata["scheduler_wait_seconds"] = time.perf_counter() - submitted
                    with profile.activate(), profile.span("window_task"):
                        return self._separate(seg)

                try:
                    if hasattr(self.model, "runtime"):
                        future = self.model.runtime.submit(
                            self.prepared.get("session_id", "stream"),
                            "command_dae_window_task",
                            separate,
                            priority=1,
                        )
                        wav = future.result()
                    else:
                        wav = separate()
                    if len(wav) < len(seg):
                        raise ValueError(
                            "DAE returned fewer samples than the input window"
                        )
                    wav = np.asarray(wav[: len(seg)], dtype=np.float32)
                    if not np.isfinite(wav).all():
                        raise ValueError("non-finite stream DAE output")
                    self.pieces.append((start, wav))
                    self.timings.append(
                        dict(
                            start_sample=start,
                            samples=len(seg),
                            seconds=time.perf_counter() - t,
                            **self._window_info.get(start, {}),
                        )
                    )
                    if profile is not None:
                        profile.metadata["worker_window_wall_seconds"] = self.timings[-1]["seconds"]
                        profile.metadata["output_samples"] = len(wav)
                        profile.metadata["endpoint_status_at_finish"] = dict(self.endpoint_status)
                        path = str(profile.write(self.profile_directory))
                        self.profile_paths.append(path)
                        self.timings[-1]["profile_path"] = path
                    if hasattr(self.model, "runtime"):
                        self.model.runtime.trace.record(
                            "command_dae_window",
                            t,
                            time.perf_counter(),
                            session_id=self.prepared.get("session_id"),
                            start_sample=start,
                            samples=len(seg),
                            wait_resource=t - self._queued_times.get(start, t),
                        )
                        self.model.runtime.trace.ready(
                            "command_B_stable_prefix_ready",
                            session_id=self.prepared.get("session_id"),
                            end_sample=start + len(wav),
                        )
                    callback = (
                        self.prepared.get("stable_prefix_callback")
                        if isinstance(self.prepared, dict)
                        else None
                    )
                    if callback:
                        callback(start, wav)
                except BaseException as exc:
                    if profile is not None:
                        profile.metadata["error"] = repr(exc)
                        self.profile_paths.append(str(profile.write(self.profile_directory)))
                    self.error = exc
                    return
        except BaseException as exc:
            self.error = exc

    def _separate(self, seg):
        import torch
        from tsasr_f210.model import normalize_dae_waveform
        from tsasr_f210.dae_profile import current_profile, profile_span

        model = self.model
        self.count += 1
        original_size = len(seg)
        # Short tails are padded only for minimum FFT/model support, then cropped.
        with profile_span("normalize_and_input_h2d"):
            value = seg if original_size >= 3200 else np.pad(seg, (0, 3200 - original_size))
            command = normalize_dae_waveform(value).unsqueeze(0).to(model.device)
        with profile_span("condition_prepare"):
            condition, _, _ = model._condition(self.prepared["waveform"], self.text)
            if self.prepared.get("cue") is not None and model.reuse_dae_cue:
                condition["cached_cue"] = self.prepared["cue"]
        guard = (
            model.device_execution("stream_dae")
            if hasattr(model, "device_execution")
            else nullcontext()
        )
        model_lock = (
            model.runtime.dae_lock if hasattr(model, "runtime") else nullcontext()
        )
        profile = current_profile()
        if profile is not None:
            profile.metadata.update(model_input_samples=len(value),
                                    input_padding_samples=len(value) - original_size,
                                    reused_cue="cached_cue" in condition)
        with ExitStack() as contexts:
            with profile_span("execution_slot_wait"):
                contexts.enter_context(guard)
            with profile_span("model_lock_wait"):
                contexts.enter_context(model_lock)
            contexts.enter_context(torch.inference_mode())
            contexts.enter_context(torch.autocast(
                model.device.type, dtype=torch.float16, enabled=model.device.type == "npu"
            ))
            contexts.enter_context(profile.model_hooks(model) if profile is not None else nullcontext())
            with profile_span("dae_forward"):
                estimate, _ = model.dae(command, self.prepared["waveform"], condition)
            with profile_span("output_to_host"):
                return estimate[0].detach().float().cpu().numpy()[:original_size]

    def _stitch(self):
        total = len(self._pcm) // 2
        out = np.zeros(total, dtype=np.float32)
        covered = 0
        for start, wav in sorted(self.pieces, key=lambda x: x[0]):
            if start > covered:
                raise ValueError(f"uncovered stream samples {covered}:{start}")
            skip = max(0, covered - start)
            end = min(total, start + len(wav))
            if end > covered:
                out[covered:end] = wav[skip : skip + end - covered]
                covered = end
        if covered != total:
            raise ValueError(f"uncovered stream tail {covered}:{total}")
        path = self.scratch / "stream_command_B.wav"
        sf.write(path, out, SAMPLE_RATE, subtype="PCM_16")
        return path
