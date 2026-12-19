"""Session-owned Presence CPU inputs with optional exact spectral replay.

The original _presence_scores, waveform normalization, WavLM, speaker
networks, pooling and calibrator remain authoritative. Replay matches exact
CPU PCM batches; an unmatched batch follows its original frontend.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import threading
import time

import numpy as np

_active = ContextVar("f210_presence_prepared", default=None)
_branch = ContextVar("f210_presence_branch", default=None)
_spectral_batch = ContextVar("f210_presence_spectral_batch", default=None)
_direct_redim = ContextVar("f210_presence_direct_redim", default=None)


class PreparedPresenceError(RuntimeError):
    pass


def _signature(path):
    path = Path(path).expanduser().resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def _batch_key(branch, pieces):
    batch = np.ascontiguousarray(np.stack(pieces), dtype="<f4")
    return branch, tuple(batch.shape), hashlib.sha256(batch.tobytes()).hexdigest()


@contextmanager
def spectral_batch_context(branch, pieces):
    """Set from the ACTUAL missing CPU pieces, before their H2D copy."""
    if _active.get() is None or not pieces:
        yield
        return
    token = _spectral_batch.set(_batch_key(branch, pieces))
    try:
        yield
    finally:
        _spectral_batch.reset(token)


def _record_spectral_use(prepared, branch, key, features, waveform_shape,
                         waveform_device, feature_device, *, route="frontend"):
    prepared.metadata["spectral_hits"] += 1
    if not prepared.metadata["audit_enabled"]:
        return
    event = dict(branch=branch, waveform_shape=list(waveform_shape), device=str(waveform_device),
        feature_device=str(feature_device), waveform_bytes=int(np.prod(waveform_shape))*4,
        feature_bytes=features.numel()*features.element_size(), pcm_sha256=key[2],
        status="hit", reason="exact_cpu_pcm_batch", route=route)
    for item in prepared.metadata["prepared_spectral_batches"]:
        if item["branch"] == branch and item["pcm_sha256"] == key[2] and tuple(item["batch_shape"]) == key[1]:
            item["use_count"] += 1
            event["offsets"] = list(item["offsets"])
            break
    if str(waveform_device) != "cpu":
        prepared.metadata["waveform_h2d_bytes_present_at_frontend"] += event["waveform_bytes"]
    if str(feature_device) != "cpu":
        prepared.metadata["feature_h2d_bytes_requested"] += event["feature_bytes"]
    prepared.metadata["spectral_replay_log"].append(event)


def try_encode_prepared_spectral(model, branch, pieces, *, session_id):
    """Opt-in cache fallback adapter; never uploads PCM before a spectral hit.

    Only inspected original encoders qualify. A rejected contract returns
    (False, None) BEFORE neural work, so the caller retains its original path.
    Errors after neural work begins propagate; they never trigger a second run.
    """
    if os.environ.get("TSASR_PRESENCE_DIRECT_SPECTRAL") != "1":
        return False, None
    prepared, key = _active.get(), _spectral_batch.get()
    if prepared is None or prepared.model_owner != id(model) or prepared.session_id != str(session_id):
        return False, None
    def fallback(reason):
        reasons = prepared.metadata["direct_spectral_fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1
        return False, None
    features = prepared.spectral_features.get(key) if key is not None and key[0] == branch else None
    if features is None or features.shape[0] != len(pieces):
        return fallback("no_exact_prepared_batch")
    import torch
    if features.device.type != "cpu" or features.dtype != torch.float32:
        return fallback("unsupported_feature_contract")
    if branch == "campplus":
        from persona.campplus import CampPlusEncoder
        if type(model.campplus) is not CampPlusEncoder or len(pieces) > 64:
            return fallback("unsupported_cam_encoder_or_microbatch")
        # Both original paths form the same equal-frame batch, call the same
        # .model (including its phase lease), restore order, then F.normalize.
        with model.runtime.camp_lock, torch.autocast(model.device.type, enabled=False):
            result = model.campplus.forward_features(list(features.unbind(0)))
        _record_spectral_use(prepared, branch, key, features, key[1], "cpu", model.device,
                             route="direct_original_forward_features")
    elif branch == "redimnet":
        from .om_redim import OmRedimEncoder
        from .npu_spectral import HostFrontend
        encoder = model.redimnet
        frames = {24000: 149, 32000: 199}.get(len(pieces[0]))
        if (type(encoder) is not OmRedimEncoder or type(encoder.frontend) is not HostFrontend
                or frames not in encoder.graphs or features.shape[-1] != frames):
            return fallback("unsupported_redim_encoder_or_shape")
        # Run ORIGINAL OmRedimEncoder.forward and original graph iteration.
        # Only the frontend replay destination changes from PCM.device (CPU)
        # to model.device; no duplicated graph loop or network equations.
        cpu_waveform = torch.from_numpy(np.stack(pieces))
        token = _direct_redim.set((prepared, key, model.device))
        try:
            result = model._redim_encode(cpu_waveform)
        finally:
            _direct_redim.reset(token)
    else:
        return fallback("unsupported_branch")
    prepared.metadata["direct_spectral_batches"] += 1
    prepared.metadata["direct_spectral_windows"] += len(pieces)
    if model.device.type != "cpu":
        prepared.metadata["direct_pcm_h2d_bytes_bypassed"] += sum(piece.nbytes for piece in pieces)
    return True, result


@dataclass
class PreparedPresenceCPU:
    session_id: str
    model_owner: int
    paths: tuple
    signatures: tuple
    waveforms: dict
    windows: dict
    starts: dict
    spectral_features: dict
    metadata: dict
    timings: dict
    _state: str = field(default="ready", repr=False)
    _lock: object = field(default_factory=threading.Lock, repr=False)

    def discard(self, reason="cancelled"):
        with self._lock:
            if self._state == "ready":
                self._state = "discarded"
                self.waveforms.clear()
                self.windows.clear()
                self.spectral_features.clear()
                self.metadata["discard_reason"] = reason

    def claim(self):
        with self._lock:
            if self._state != "ready":
                raise PreparedPresenceError(f"Presence packet is {self._state}; single use required")
            self._state = "consumed"

    def summary(self):
        with self._lock:
            metadata = dict(self.metadata)
            if metadata.get("audit_enabled"):
                batches = [dict(item) for item in metadata["prepared_spectral_batches"]]
                metadata["prepared_spectral_batches"] = batches
                metadata["spectral_replay_log"] = [dict(item) for item in metadata["spectral_replay_log"]]
                metadata["spectral_plan"] = [dict(item) for item in metadata["spectral_plan"]]
                metadata["unused_prepared_batches"] = sum(not item["use_count"] for item in batches)
                metadata["unused_prepared_windows"] = sum(item["batch_shape"][0] for item in batches if not item["use_count"])
                metadata["unused_status"] = "final" if self._state in {"consumed", "discarded"} else "not_consumed_yet"
            return dict(session_id=self.session_id, state=self._state,
                        metadata=metadata, timings=dict(self.timings))


def _trace(model, name, session_id, resource):
    trace = getattr(getattr(model, "runtime", None), "trace", None)
    return trace.span(name, session_id=session_id, resource=resource) if trace else nullcontext()


def _cpu_spectral_frontends(model):
    """Only the inspected F210 frontends qualify; never move networks to CPU."""
    from persona.campplus import CampPlusEncoder
    from .npu_spectral import HostFrontend
    frontends = {}
    if isinstance(model.campplus, CampPlusEncoder):
        # adapt_presence_models changes the instance callback, not this static
        # original. Its .cpu().float() input is exactly reproduced below.
        frontends["campplus"] = CampPlusEncoder.features_batch
    redim = getattr(model.redimnet, "frontend", None)
    if isinstance(redim, HostFrontend):
        frontends["redimnet"] = redim.frontend
    return frontends


def prepare_presence_cpu(model, a, raw, b, session_id, *, target_cache=None,
                         prepare_spectral=False, cancel_event=None, audit=None):
    import torch
    from concurrent.futures import CancelledError
    from persona import audio
    from .presence_cache import window_starts
    if not session_id:
        raise ValueError("Presence preparation requires session_id")
    audit = bool(audit) if audit is not None else os.environ.get("TSASR_PRESENCE_PACKET_AUDIT") == "1"
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("Presence preparation cancelled")
    start, cpu_start = time.perf_counter(), time.thread_time()
    paths = tuple(Path(path) for path in (a, raw, b))
    signatures = tuple(_signature(path) for path in paths)
    with torch.inference_mode(), _trace(model, "presence_cpu_prepare", session_id, "cpu"):
        waveforms = {}
        for path, signature in zip(paths, signatures):
            if signature[0] not in waveforms:
                value = audio.load_audio(path, 16000)
                if value.device.type != "cpu" or value.ndim != 1 or value.dtype != torch.float32:
                    raise PreparedPresenceError("original Presence loader did not return CPU float32 mono")
                waveforms[signature[0]] = value
        target = waveforms[signatures[2][0]].numpy()
        windows = {samples: audio.windows(target, samples, .5) for samples in (16000, 24000, 32000)}
        starts = {samples: window_starts(len(target), samples) for samples in windows}
        spectral, prepared_batches, spectral_plan = {}, [], []
        if prepare_spectral:
            frontends = _cpu_spectral_frontends(model)
            for branch, samples in [("campplus", 16000), ("campplus", 24000), ("campplus", 32000), ("redimnet", 32000)]:
                pieces = windows[samples]
                missing = (target_cache.missing_indices(branch, pieces, starts[samples])
                           if target_cache is not None else list(range(len(pieces))))
                plan = dict(branch=branch, samples=samples, window_count=len(pieces), missing_count=len(missing))
                if audit:
                    spectral_plan.append(plan)
                if not missing or branch not in frontends:
                    plan["status"] = "all_embeddings_available_or_adopted" if not missing else "unsupported_frontend"
                    continue
                selected = [pieces[index] for index in missing]
                # Mirror CampPlus.forward_waveforms's actual microbatch bound.
                # Larger groups use the original path until exact subset keys
                # are supplied; do not silently change the GEMM batch shape.
                if branch == "campplus" and len(selected) > 64:
                    plan["status"] = "original_microbatch_shape_required"
                    continue
                key = _batch_key(branch, selected)
                batch = torch.from_numpy(np.stack(selected)).cpu().float()
                spectral_started, spectral_cpu = time.perf_counter(), time.thread_time()
                features = frontends[branch](batch)
                if features.device.type != "cpu" or features.dtype != torch.float32:
                    raise PreparedPresenceError("spectral preparation must stay CPU float32")
                spectral[key] = features
                item = dict(branch=branch, samples=samples, offsets=[starts[samples][index] for index in missing],
                            pcm_sha256=key[2], batch_shape=list(batch.shape), feature_shape=list(features.shape))
                if audit:
                    item.update(use_count=0, waveform_bytes=batch.numel()*batch.element_size(),
                        feature_bytes=features.numel()*features.element_size(),
                        prepare_wall_seconds=time.perf_counter()-spectral_started,
                        prepare_thread_cpu_seconds=time.thread_time()-spectral_cpu)
                    plan["status"] = "prepared"
                    plan["pcm_sha256"] = key[2]
                prepared_batches.append(item)
        if tuple(_signature(path) for path in paths) != signatures:
            raise PreparedPresenceError("Presence audio changed while preparing")
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Presence preparation cancelled at CPU boundary")
    packet = PreparedPresenceCPU(str(session_id), id(model), paths, signatures, waveforms, windows, starts, spectral,
        dict(loaded_files=len(waveforms), B_samples=len(target), window_counts={str(key):len(value) for key,value in windows.items()},
             cpu_spectral_requested=bool(prepare_spectral), prepared_spectral_batches=prepared_batches,
             replay_loads=0, replay_windows=0, spectral_hits=0, spectral_misses=0,
             audit_enabled=audit, spectral_plan=spectral_plan, spectral_replay_log=[],
             waveform_h2d_bytes_present_at_frontend=0, feature_h2d_bytes_requested=0,
             direct_spectral_enabled=os.environ.get("TSASR_PRESENCE_DIRECT_SPECTRAL") == "1",
             direct_spectral_batches=0, direct_spectral_windows=0, direct_pcm_h2d_bytes_bypassed=0,
             direct_spectral_fallback_reasons={},
             transfer_byte_semantics="Logical tensor bytes at replay boundary, not measured physical transfers or device execution time",
             wavlm_chunking=False),
        dict(wall_seconds=time.perf_counter()-start, thread_cpu_seconds=time.thread_time()-cpu_start))
    return packet


def resume_presence_scores(model, prepared, session_id, *, cancel_event=None):
    """Call original _presence_scores; caller owns Presence lock/references.

    CPU-waveform clones reproduce independent file loads, including any
    original later normalization. No WavLM/Persona equations are copied.
    """
    import torch
    from concurrent.futures import CancelledError
    from persona import audio
    if not isinstance(prepared, PreparedPresenceCPU):
        raise TypeError("expected PreparedPresenceCPU")
    if prepared.session_id != str(session_id) or prepared.model_owner != id(model):
        raise PreparedPresenceError("Presence packet belongs to a different model/session")
    if tuple(_signature(path) for path in prepared.paths) != prepared.signatures:
        raise PreparedPresenceError("Presence audio changed since preparation")
    if hasattr(model, "_presence_mode") and model._presence_mode() != "serial":
        raise PreparedPresenceError("CPU replay currently requires serial Presence branches")
    lock = getattr(getattr(model, "runtime", None), "presence_lock", None)
    if lock is not None and hasattr(lock, "_is_owned") and not lock._is_owned():
        raise PreparedPresenceError("caller must hold the existing Presence model lock")
    if cancel_event is not None and cancel_event.is_set():
        prepared.discard("cancelled before Presence")
        raise CancelledError("Presence cancelled")
    prepared.claim()
    saved = []
    def patch(owner, name, replacement):
        saved.append((owner, name, name in owner.__dict__, owner.__dict__.get(name)))
        setattr(owner, name, replacement)
    original_load, original_numpy, original_windows = audio.load_audio, audio.load_audio_numpy, audio.windows
    def load(path, sample_rate=16000):
        if _active.get() is prepared and sample_rate == 16000:
            value = prepared.waveforms.get(str(Path(path).expanduser().resolve()))
            if value is not None:
                prepared.metadata["replay_loads"] += 1
                return value.clone()
        return original_load(path, sample_rate)
    def load_numpy(path, sample_rate=16000):
        if _active.get() is prepared and sample_rate == 16000:
            value = prepared.waveforms.get(str(Path(path).expanduser().resolve()))
            if value is not None:
                prepared.metadata["replay_loads"] += 1
                return value.numpy().copy()
        return original_numpy(path, sample_rate)
    def window(waveform, samples, hop_ratio=.5):
        target = prepared.waveforms[prepared.signatures[2][0]].numpy()
        if (_active.get() is prepared and samples in prepared.windows and hop_ratio == .5
                and np.array_equal(waveform, target)):
            pieces = [piece.copy() for piece in prepared.windows[samples]]
            prepared.metadata["replay_windows"] += 1
            if _branch.get() is not None:
                _spectral_batch.set(_batch_key(_branch.get(), pieces))
            return pieces
        return original_windows(waveform, samples, hop_ratio)
    def branch_scope(original, branch):
        def call(*args, **kwargs):
            if _active.get() is not prepared:
                return original(*args, **kwargs)
            branch_token, spectral_token = _branch.set(branch), _spectral_batch.set(None)
            try:
                return original(*args, **kwargs)
            finally:
                _spectral_batch.reset(spectral_token)
                _branch.reset(branch_token)
        return call
    def spectral_replay(original, branch):
        def call(waveform, *args, **kwargs):
            if _active.get() is prepared:
                key = _spectral_batch.get()
                features = prepared.spectral_features.get(key) if key is not None and key[0] == branch else None
                audit = prepared.metadata["audit_enabled"]
                if features is not None and features.shape[0] == waveform.shape[0]:
                    direct = _direct_redim.get()
                    destination = direct[2] if direct is not None and direct[0] is prepared and direct[1] == key else waveform.device
                    _record_spectral_use(prepared, branch, key, features, waveform.shape, waveform.device, destination,
                        route="direct_original_redim_forward" if direct is not None else "frontend")
                    return features.to(destination)
                prepared.metadata["spectral_misses"] += 1
                if audit:
                    event = dict(branch=branch, waveform_shape=list(waveform.shape), device=str(waveform.device),
                        waveform_bytes=waveform.numel()*waveform.element_size(),
                        pcm_sha256=key[2] if key is not None else None, status="miss")
                    prepared.metadata["spectral_replay_log"].append(event)
                    same_branch = [candidate for candidate in prepared.spectral_features if candidate[0] == branch]
                    event["reason"] = ("missing_cpu_batch_context" if key is None else
                        "feature_batch_shape_changed" if features is not None else
                        "pcm_changed_with_same_batch_shape" if any(candidate[1] == key[1] for candidate in same_branch) else
                        "missing_batch_shape_changed" if same_branch else "no_prepared_branch")
            return original(waveform, *args, **kwargs)
        return call
    token = _active.set(prepared)
    start = time.perf_counter()
    try:
        patch(audio, "load_audio", load)
        patch(audio, "load_audio_numpy", load_numpy)
        patch(audio, "windows", window)
        for name, branch in (("_campplus_scores", "campplus"), ("_redimnet_2s_score", "redimnet")):
            if hasattr(model, name):
                patch(model, name, branch_scope(getattr(model, name), branch))
        if prepared.spectral_features:
            if hasattr(model.campplus, "features_batch"):
                patch(model.campplus, "features_batch", spectral_replay(model.campplus.features_batch, "campplus"))
            frontend = getattr(model.redimnet, "frontend", None)
            if frontend is not None:
                patch(frontend, "forward", spectral_replay(frontend.forward, "redimnet"))
        # This coordinator replays CPU inputs then calls the original neural
        # branches. Their separate phase leases own NPU timing and resources.
        with torch.inference_mode(), _trace(model, "presence_prepared_resume", session_id, "coordinator"):
            result = model._presence_scores(*prepared.paths)
        prepared.timings["resume_wall_seconds"] = time.perf_counter() - start
        return result
    finally:
        for owner, name, existed, old in reversed(saved):
            if existed:
                setattr(owner, name, old)
            else:
                delattr(owner, name)
        _active.reset(token)
