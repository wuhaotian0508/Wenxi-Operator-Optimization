"""Opt-in host profiling for DAE windows without changing device ordering.

The scope installs temporary wrappers under the owning DAE lock. Only the
current profiling thread records them. No extra tensor copies, device sync,
or alternate spectral/model equations are introduced.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import threading
import time
import uuid

_active = ContextVar("f210_dae_profile", default=None)
_nothing = nullcontext()


def current_profile():
    return _active.get()


def profile_span(name):
    profile = _active.get()
    return profile.span(name) if profile is not None else _nothing


def describe(value):
    """Shape-only inspection: never read a tensor value or keep it alive."""
    if hasattr(value, "shape"):
        return dict(shape=list(value.shape), dtype=str(value.dtype),
                    device=str(getattr(value, "device", "cpu")))
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value]
    return None


class DaeProfile:
    def __init__(self, session_id, label, **metadata):
        self.profile_id = uuid.uuid4().hex
        self.session_id = session_id
        self.label = label
        self.origin = time.perf_counter()
        self.metadata = metadata
        self.spans = []
        self.stack = []
        self.bucket_selections = []
        self.acl_calls = []
        self._undo = []

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    @contextmanager
    def span(self, name):
        start = time.perf_counter()
        record = dict(name=name, start_seconds=start - self.origin,
                      parent=self.stack[-1]["name"] if self.stack else None,
                      thread=threading.current_thread().name, child_wall_seconds=0.0,
                      device_execution_seconds=None, sync_wait_seconds=None)
        thread_start, process_start = time.thread_time(), time.process_time()
        self.stack.append(record)
        try:
            yield record
        finally:
            duration = time.perf_counter() - start
            record.update(wall_seconds=duration,
                          thread_cpu_seconds=time.thread_time() - thread_start,
                          process_cpu_seconds=time.process_time() - process_start)
            record["exclusive_wall_seconds"] = max(0.0, duration - record.pop("child_wall_seconds"))
            self.stack.pop()
            if self.stack:
                self.stack[-1]["child_wall_seconds"] += duration
            self.spans.append(record)

    def _patch(self, owner, name, replacement):
        existed = name in owner.__dict__
        old = owner.__dict__.get(name)
        setattr(owner, name, replacement)
        self._undo.append((owner, name, existed, old))

    def _wrap(self, owner, name, stage):
        original = getattr(owner, name)

        @wraps(original)
        def call(*args, **kwargs):
            if current_profile() is not self:
                return original(*args, **kwargs)
            with self.span(stage) as span:
                result = original(*args, **kwargs)
            span["input_shapes"] = describe(args)
            span["output_shapes"] = describe(result)
            return result

        self._patch(owner, name, call)

    @contextmanager
    def model_hooks(self, model):
        """Call only while holding the model's existing reentrancy lock."""
        dae = model.dae
        try:
            for name, stage in [
                ("forward_stft", "stft_with_input_d2h"),
                ("forward_band_split", "band_split_and_h2d"),
                ("forward_subband_feature", "bottleneck"),
                ("forward_asr_encoder", "cue_lookup_or_kce"),
                ("forward_mask", "mask_and_output_d2h"),
                ("forward_istft", "istft_and_output_h2d"),
            ]:
                if hasattr(dae, name):
                    self._wrap(dae, name, stage)
            if hasattr(dae, "separator"):
                self._wrap(dae.separator, "forward", "separator")
            pool = getattr(model, "_om_lstm_pool", None)
            if pool is not None:
                original_select = pool.select

                def select(role, batch, steps):
                    result = original_select(role, batch, steps)
                    if current_profile() is self:
                        spec, _ = result
                        capacity_batch, capacity_steps = int(spec["batch"]), int(spec["steps"])
                        chunked = batch > capacity_batch or steps > capacity_steps
                        self.bucket_selections.append(dict(
                            role=role, requested_batch=int(batch), requested_steps=int(steps),
                            capacity_batch=capacity_batch, capacity_steps=capacity_steps,
                            chunked=chunked,
                            unused_capacity_fraction=(None if chunked else
                                1 - batch * steps / (capacity_batch * capacity_steps)),
                        ))
                    return result

                self._patch(pool, "select", select)
                seen = set()
                for role, entries in pool.buckets.items():
                    for spec, kernel in entries:
                        if id(kernel) in seen:
                            continue
                        seen.add(id(kernel))
                        self._wrap_kernel(kernel, role, spec)
            yield self
        finally:
            for owner, name, existed, old in reversed(self._undo):
                if existed:
                    setattr(owner, name, old)
                else:
                    delattr(owner, name)
            self._undo.clear()

    def _wrap_kernel(self, kernel, role, spec):
        for name in ("run_tensors", "run_outputs"):
            if not hasattr(kernel, name):
                continue
            original = getattr(kernel, name)

            @wraps(original)
            def call(*args, _original=original, _name=name, **kwargs):
                if current_profile() is not self:
                    return _original(*args, **kwargs)
                rows = getattr(kernel, "profile", [])
                previous = rows[-1] if rows else None
                with self.span("lstm_acl_boundary") as span:
                    result = _original(*args, **kwargs)
                rows = getattr(kernel, "profile", [])
                self.acl_calls.append(dict(
                    role=role, method=_name, bucket_batch=int(spec["batch"]),
                    bucket_steps=int(spec["steps"]), wall_seconds=span["wall_seconds"],
                    input_shapes=describe(args[0]) if args else None,
                    acl_boundaries=(dict(rows[-1]) if rows and rows[-1] is not previous else None),
                ))
                return result

            self._patch(kernel, name, call)

    def export(self):
        groups = {}
        for span in self.spans:
            group = groups.setdefault(span["name"], dict(calls=0, wall_seconds=0.0,
                exclusive_wall_seconds=0.0, thread_cpu_seconds=0.0, process_cpu_seconds=0.0))
            group["calls"] += 1
            for key in ("wall_seconds", "exclusive_wall_seconds", "thread_cpu_seconds", "process_cpu_seconds"):
                group[key] += span[key]
        return dict(profile_id=self.profile_id, session_id=self.session_id, label=self.label,
                    metadata=self.metadata, stages=groups, spans=self.spans,
                    bucket_selections=self.bucket_selections, acl_calls=self.acl_calls,
                    limitations=[
                        "Host wall includes asynchronous dispatch and existing synchronization; not pure device time.",
                        "process CPU includes other threads and overlapping process CPU spans are not additive.",
                        "Bucket unused capacity describes tensor padding, not measured wasted kernel time.",
                        "ACL boundaries require existing TSASR_TRACE_ACL=1; no extra sync is inserted.",
                    ])

    def write(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (str(self.session_id) + "_" + self.label + "_" + self.profile_id + ".json")
        path.write_text(json.dumps(self.export(), ensure_ascii=False, indent=2) + "\n")
        return path


def profile_from_environment(session_id, label, **metadata):
    directory = os.environ.get("TSASR_DAE_PROFILE_DIR")
    return (DaeProfile(session_id, label, **metadata), directory) if directory else (None, None)
