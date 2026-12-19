"""Opt-in resource boundaries around the installed Nano implementations.

No FunASR preparation or HF search is copied.  Install/bind this context outside
``_transcribe`` (and its optional NanoProfile context). CPU preparation/replay
therefore finishes before the first encoder lease is acquired. The lease stays
held through the original adaptor and embedding insertion. HF generation gets
one uninterrupted lease, preserving shared prefill and beam/cache handling.

These are host submission boundaries, not measurements of device completion.
This module deliberately introduces no global device synchronization.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import functools
import threading
from typing import Any

_bindings = ContextVar("f210_nano_stage_bindings", default=())
_install_lock = threading.Lock()
_CONTROLLER = "_f210_nano_stage_controller"


def _current(nano):
    return next((binding for binding in reversed(_bindings.get())
                 if binding.nano is nano), None)


@dataclass
class _Binding:
    nano: Any
    session_id: str
    lease_factory: Any
    cancel_event: Any = None
    observer: Any = None
    encoder_priority: int = 5
    decode_priority: int = 0
    _prepare_depth: int = 0
    _encoder_stack: Any = None
    stages: list = field(default_factory=list)

    def check_cancelled(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CancelledError(f"Nano session {self.session_id} cancelled at stage boundary")

    def notify(self, stage, event):
        self.stages.append((stage, event))
        if self.observer is not None:
            self.observer(stage, event, session_id=self.session_id)

    @contextmanager
    def lease(self, stage, priority):
        self.check_cancelled()
        self.notify(stage, "ready")
        with self.lease_factory(stage, resource="compute", priority=priority):
            # Cancellation while queued must not enter an original forward.
            self.check_cancelled()
            self.notify(stage, "start")
            try:
                yield
            finally:
                self.notify(stage, "finish")

    def prepare(self, original, *args, **kwargs):
        self.check_cancelled()
        self._prepare_depth += 1
        try:
            result = original(*args, **kwargs)
        finally:
            self._prepare_depth -= 1
            if self._prepare_depth == 0 and self._encoder_stack is not None:
                stack, self._encoder_stack = self._encoder_stack, None
                stack.close()
        # Finish encoder/adaptor as one unit before honoring cancellation.
        self.check_cancelled()
        return result

    def encode(self, original, *args, **kwargs):
        if self._prepare_depth:
            if self._encoder_stack is None:
                stack = ExitStack()
                try:
                    stack.enter_context(self.lease("nano_encoder", self.encoder_priority))
                except BaseException:
                    stack.close()
                    raise
                self._encoder_stack = stack
            return original(*args, **kwargs)
        # Also make a direct encode call safe without leaking a lease.
        with self.lease("nano_encoder", self.encoder_priority):
            result = original(*args, **kwargs)
        self.check_cancelled()
        return result

    def generate(self, original, *args, **kwargs):
        with self.lease("nano_decode", self.decode_priority):
            result = original(*args, **kwargs)
        self.check_cancelled()
        return result


def _install(nano):
    """Install instance-specific inert dispatchers once, atomically.

    ContextVar dispatch lets another thread prepare on this same instance
    without taking a lease or observing the first session's cancellation.
    Callers still retain the existing Nano model lock for accelerator safety.
    """
    with _install_lock:
        existing = getattr(nano, _CONTROLLER, None)
        if existing is not None:
            return existing
        llm = nano.llm
        targets = ((nano, "inference_prepare", "prepare"),
                   (nano, "encode", "encode"), (llm, "generate", "generate"))
        replacements = []
        for owner, name, dispatch in targets:
            original = getattr(owner, name)
            if not callable(original):
                raise TypeError(f"Nano stage boundary {name} must be callable")

            def make_wrapper(original, dispatch):
                @functools.wraps(original)
                def wrapped(*args, **kwargs):
                    binding = _current(nano)
                    if binding is None:
                        return original(*args, **kwargs)
                    return getattr(binding, dispatch)(original, *args, **kwargs)
                return wrapped

            replacements.append((owner, name, make_wrapper(original, dispatch)))
        saved = []
        try:
            for owner, name, wrapper in replacements:
                saved.append((owner, name, name in owner.__dict__, owner.__dict__.get(name)))
                setattr(owner, name, wrapper)
            controller = dict(boundaries=("inference_prepare", "encode", "generate"))
            setattr(nano, _CONTROLLER, controller)
            return controller
        except BaseException:
            for owner, name, existed, value in reversed(saved):
                if existed:
                    setattr(owner, name, value)
                else:
                    delattr(owner, name)
            raise


@contextmanager
def bind_nano_stages(model, session_id, lease_factory, cancel_event=None, *,
                     observer=None, encoder_priority=5, decode_priority=0):
    """Bind stage leases to one synchronous request on this model instance.

    ``lease_factory(stage, resource='compute', priority=int)`` must return a
    context manager. Cancellation is checked before/after waiting for a lease,
    after complete preparation, and after HF generate returns. Running NPU
    operations are never interrupted. Existing HF stopping criteria continue
    to handle cancellation at token boundaries inside generation.

    The installed prepare must call ``self.encode`` before its adaptor. The
    supported F210 path does; alternate external-audio-embedding bypass paths
    are outside this adapter's contract. No slot is held for CPU Fbank, but
    FunASR's initial ``to_device`` precedes the heavy-compute lease.
    """
    if not session_id or not callable(lease_factory):
        raise ValueError("nonempty session_id and callable lease_factory required")
    nano = model.nano_wrapper.model
    if _current(nano) is not None:
        raise RuntimeError("nested Nano stage bindings on the same instance are unsupported")
    _install(nano)
    binding = _Binding(nano, str(session_id), lease_factory, cancel_event, observer,
                       int(encoder_priority), int(decode_priority))
    binding.check_cancelled()
    token = _bindings.set((*_bindings.get(), binding))
    try:
        yield binding
    finally:
        try:
            if binding._encoder_stack is not None:
                stack, binding._encoder_stack = binding._encoder_stack, None
                stack.close()
        finally:
            _bindings.reset(token)
