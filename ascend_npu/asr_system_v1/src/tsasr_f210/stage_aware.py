"""Opt-in Nano CPU preparation before the existing accelerator path.

Only prompt, audio loading, Fbank and CPU batch construction move earlier.
Encoder, adaptor, embedding insertion and HF generation remain in their
installed implementations. No model lock or NPU slot is held during prepare.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any

_active_replay = ContextVar("f210_nano_cpu_replay", default=None)


class PreparedNanoError(RuntimeError):
    pass


def _signature(path):
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def _frontend_signature(frontend):
    return tuple((name, repr(getattr(frontend, name, None))) for name in (
        "fs", "window", "n_mels", "frame_length", "frame_shift", "lfr_m", "lfr_n",
        "dither", "snip_edges", "upsacle_samples", "cmvn_file"))


def _assert_cpu(value):
    import torch
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise PreparedNanoError("Nano data_load_speech unexpectedly returned non-CPU data")
    elif isinstance(value, dict):
        for item in value.values():
            _assert_cpu(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_cpu(item)


def _cancelled(cancel_event):
    return cancel_event is not None and cancel_event.is_set()


def _trace(model, stage, session_id, resource):
    trace = getattr(getattr(model, "runtime", None), "trace", None)
    return trace.span(stage, session_id=session_id, resource=resource) if trace else nullcontext()


@dataclass
class PreparedNanoCPU:
    session_id: str
    path: str
    model_owner: int
    tokenizer_owner: int
    frontend_owner: int
    frontend_signature: tuple
    file_signature: tuple
    data: list
    contents: Any
    cpu_batch: dict | None
    library_metadata: dict
    runtime_kwargs: dict
    metadata: dict
    timings: dict
    _state: str = field(default="ready", repr=False)
    _state_lock: Any = field(default_factory=threading.Lock, repr=False)

    @property
    def consumed(self):
        with self._state_lock:
            return self._state == "consumed"

    def discard(self, reason="cancelled"):
        with self._state_lock:
            if self._state == "ready":
                self._state = "discarded"
                self.cpu_batch = None
                self.metadata["discard_reason"] = reason

    def _claim(self):
        with self._state_lock:
            if self._state != "ready":
                raise PreparedNanoError(f"Nano CPU packet is {self._state}; single use required")
            self._state = "consumed"
            batch, self.cpu_batch = self.cpu_batch, None
            return batch

    def summary(self):
        with self._state_lock:
            state = self._state
        return dict(session_id=self.session_id, path=self.path, state=state,
                    metadata=dict(self.metadata), timings=dict(self.timings))


def prepare_nano_cpu(model, path, session_id, *, cancel_event=None):
    """Call the real CPU half of inference_prepare exactly once.

    This function neither seeds RNG nor changes dither. Diagnostic callers
    can use their existing serialized fixed-CPU-RNG benchmark context.
    """
    import torch
    if not session_id:
        raise ValueError("a nonempty session_id is required")
    if _cancelled(cancel_event):
        raise CancelledError("Nano CPU preparation cancelled before start")
    start, cpu_start = time.perf_counter(), time.thread_time()
    file_signature = _signature(path)
    nano = model.nano_wrapper.model
    wrapper_kwargs = model.nano_wrapper.kwargs
    tokenizer, frontend = wrapper_kwargs["tokenizer"], wrapper_kwargs["frontend"]
    runtime = dict(wrapper_kwargs)
    runtime.pop("frontend", None)
    runtime.pop("tokenizer", None)
    runtime.update(device=str(model.device), language=None, use_itn=False)
    library_metadata = {}
    with torch.inference_mode(), _trace(model, "nano_cpu_prepare", session_id, "cpu"):
        prompt = nano.get_prompt([], None, True)
        data = [nano.generate_chatml(prompt, file_signature[0])]
        contents = nano.data_template(data[0])
        if _cancelled(cancel_event):
            raise CancelledError("Nano CPU preparation cancelled before audio loading")
        batch = nano.data_load_speech(contents, tokenizer, frontend,
                                     meta_data=library_metadata, **runtime)
        _assert_cpu(batch)
        if _signature(path) != file_signature:
            raise PreparedNanoError("B audio changed during Nano CPU preparation")
        if _cancelled(cancel_event):
            raise CancelledError("Nano CPU preparation cancelled at audio boundary")
        speech, lengths = batch.get("speech"), batch.get("speech_lengths")
        metadata = dict(frontend_speech_shape=list(speech.shape) if hasattr(speech, "shape") else None,
                        frontend_actual_lengths=lengths.tolist() if hasattr(lengths, "tolist") else None,
                        cpu_only_verified=True, frontend_dither=getattr(frontend, "dither", None),
                        preparation_reused=False)
    prepared = PreparedNanoCPU(
        session_id=str(session_id), path=file_signature[0], model_owner=id(nano),
        tokenizer_owner=id(tokenizer), frontend_owner=id(frontend),
        frontend_signature=_frontend_signature(frontend), file_signature=file_signature,
        data=data, contents=contents, cpu_batch=batch, library_metadata=library_metadata,
        runtime_kwargs=runtime, metadata=metadata,
        timings=dict(wall_seconds=time.perf_counter() - start,
                     thread_cpu_seconds=time.thread_time() - cpu_start,
                     ready_time=time.perf_counter()))
    trace = getattr(getattr(model, "runtime", None), "trace", None)
    if trace:
        trace.ready("nano_cpu_prepared_ready", session_id=session_id)
    return prepared


@contextmanager
def _replay_cpu(nano, prepared, batch):
    """Thread-local replay on this model instance; other CPU callers fall through.

    A concurrent CPU prepare may look up these instance methods. ContextVar
    routing prevents it from consuming the current request's saved data.
    The caller serializes accelerator use with its existing nano_lock.
    """
    saved = []
    calls = dict(template=0, load=0)
    original_template, original_load = nano.data_template, nano.data_load_speech

    def template(*args, **kwargs):
        if _active_replay.get() is not prepared:
            return original_template(*args, **kwargs)
        calls["template"] += 1
        if calls["template"] != 1:
            raise PreparedNanoError("inference_prepare called data_template more than once")
        return prepared.contents

    def load(*args, **kwargs):
        if _active_replay.get() is not prepared:
            return original_load(*args, **kwargs)
        calls["load"] += 1
        if calls["load"] != 1:
            raise PreparedNanoError("inference_prepare called data_load_speech more than once")
        metadata = kwargs.get("meta_data")
        if metadata is not None:
            metadata.update(prepared.library_metadata)
        return batch

    token = _active_replay.set(prepared)
    try:
        for name, replacement in (("data_template", template), ("data_load_speech", load)):
            saved.append((name, name in nano.__dict__, nano.__dict__.get(name)))
            setattr(nano, name, replacement)
        yield calls
        if calls != dict(template=1, load=1):
            raise PreparedNanoError("installed inference_prepare no longer uses the expected CPU boundary")
    finally:
        for name, existed, value in reversed(saved):
            if existed:
                setattr(nano, name, value)
            else:
                delattr(nano, name)
        _active_replay.reset(token)


def resume_nano_inference_prepare(model, prepared, session_id, *, path=None, cancel_event=None):
    """Return the original inference_prepare five-tuple, reusing its CPU input.

    This deliberately does not copy encoder, adaptor, embedding assignment or
    HF search code. CPU tensors transfer ownership once to the original path.
    """
    import torch
    if not isinstance(prepared, PreparedNanoCPU):
        raise TypeError("expected PreparedNanoCPU")
    if str(session_id) != prepared.session_id:
        raise PreparedNanoError("Nano CPU packet belongs to another session")
    nano = model.nano_wrapper.model
    tokenizer = model.nano_wrapper.kwargs["tokenizer"]
    frontend = model.nano_wrapper.kwargs["frontend"]
    if (id(nano), id(tokenizer), id(frontend)) != (
        prepared.model_owner, prepared.tokenizer_owner, prepared.frontend_owner
    ):
        raise PreparedNanoError("Nano model/tokenizer/frontend changed after preparation")
    if _frontend_signature(frontend) != prepared.frontend_signature:
        raise PreparedNanoError("Nano frontend configuration changed after preparation")
    if _signature(path or prepared.path) != prepared.file_signature:
        raise PreparedNanoError("Nano CPU packet B audio changed or path mismatched")
    if _cancelled(cancel_event):
        prepared.discard("cancelled before accelerator resume")
        raise CancelledError("Nano accelerator resume cancelled before start")
    lock = getattr(getattr(model, "runtime", None), "nano_lock", None)
    context = lock if lock is not None else nullcontext()
    with context, torch.inference_mode():
        if _cancelled(cancel_event):
            prepared.discard("cancelled waiting for Nano lock")
            raise CancelledError("Nano accelerator resume cancelled at lock boundary")
        batch = prepared._claim()
        start, cpu_start = time.perf_counter(), time.thread_time()
        with _trace(model, "nano_inference_resume", session_id, "npu"), _replay_cpu(nano, prepared, batch):
            result = nano.inference_prepare(
                prepared.data, key=[Path(prepared.path).stem], tokenizer=tokenizer,
                frontend=frontend, **prepared.runtime_kwargs)
        if not isinstance(result, (list, tuple)) or len(result) != 5:
            raise PreparedNanoError("unexpected inference_prepare return contract")
        prepared.metadata["preparation_reused"] = True
        prepared.timings.update(resume_wall_seconds=time.perf_counter() - start,
                                resume_thread_cpu_seconds=time.thread_time() - cpu_start,
                                resume_finish_time=time.perf_counter())
        return result
