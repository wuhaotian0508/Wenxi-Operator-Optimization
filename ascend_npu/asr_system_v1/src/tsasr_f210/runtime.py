"""Per-request futures; speculative text remains private until acceptance."""

from __future__ import annotations
from concurrent.futures import Future, CancelledError
from pathlib import Path
from contextlib import contextmanager, nullcontext
import threading, time, uuid, statistics, resource, os
from .scheduler import ResourceScheduler, Task, Trace


class EnrollmentPlan:
    def __init__(self, session_id, trace):
        self.session_id = session_id
        self.trace = trace
        self.events = {
            name: Future()
            for name in (
                "enroll_waveform_ready",
                "enroll_norm_ready",
                "cue_ready",
                "enroll_A_ready",
                "cam_reference_ready",
                "redim_reference_ready",
                "persona_reference_ready",
            )
        }
        self.dae_ready = Future()
        self.complete = Future()

    def publish(self, name, value):
        future = self.events[name]
        if not future.done():
            future.set_result(value)
            self.trace.ready(name, session_id=self.session_id)

    def fail(self, error):
        for future in [*self.events.values(), self.dae_ready, self.complete]:
            if not future.done():
                future.set_exception(error)


class InferenceRuntime:
    def __init__(
        self, model, policy="presence_first", max_npu_concurrency=1, trace=False
    ):
        if policy == "serial":
            policy = "presence_first"
        if policy not in ("presence_first", "eager_speculative", "resource_aware", "nano_first", "stage_aware", "stage_v2"):
            raise ValueError("invalid scheduler policy")
        self.model = model
        self.policy = policy
        self.requested_npu_concurrency = max_npu_concurrency
        if policy == "stage_aware":
            max_npu_concurrency = 1
        self.max_npu_concurrency = max_npu_concurrency
        self.trace = Trace(trace)
        self.slots = threading.BoundedSemaphore(max_npu_concurrency)
        self.local = threading.local()
        self.dae_lock = threading.RLock()
        self.presence_lock = threading.RLock()
        self.nano_lock = threading.RLock()
        self.infer_lock = threading.RLock()
        self.camp_lock = threading.RLock()
        self.redim_lock = threading.RLock()
        self.scheduler = ResourceScheduler(
            npu_workers=max_npu_concurrency,
            cpu_workers=2,
            trace=self.trace,
            device_context=self.device_context,
        )
        self.phase_budget = None
        self.background = []
        if not hasattr(model, "_policy_observations"):
            model._policy_observations = []

    @contextmanager
    def device_context(self):
        import torch

        device = self.model.device
        if device.type == "npu":
            torch.npu.set_device(device)
        elif device.type == "cuda":
            torch.cuda.set_device(device)
        with torch.inference_mode():
            yield

    @contextmanager
    def execution(self, stage):
        depth = getattr(self.local, "depth", 0)
        if depth:
            yield
            return
        start = time.perf_counter()
        self.slots.acquire()
        self.local.depth = depth + 1
        try:
            with self.device_context(), self.trace.span(
                stage, resource="npu", resource_wait=time.perf_counter() - start
            ):
                yield
        finally:
            self.local.depth = depth
            self.slots.release()

    def submit(self, session_id, stage, fn, depends=(), resource="npu", priority=10):
        return self.scheduler.submit(
            Task(
                session_id=session_id,
                stage=stage,
                function=fn,
                depends_on=tuple(depends),
                resource=resource,
                priority=priority,
            )
        )

    def finish(
        self,
        a,
        raw,
        b,
        ids,
        missing,
        refs,
        beams,
        extract,
        total_started,
        session_id=None,
        references_future=None,
        target_cache=None,
        presence_future=None,
    ):
        m = self.model
        session_id = session_id or uuid.uuid4().hex
        cancel = threading.Event()
        timing = {}
        decision = {}
        nano_quality = {}
        stage_v2 = self.policy == "stage_v2"
        serial_tail = stage_v2 and os.environ.get("TSASR_SERIAL_PRESENCE_NANO") == "1"
        wait_prefetch_for_nano = os.environ.get("TSASR_NANO_WAIT_PREFETCH", "1") == "1"
        phase_started = time.perf_counter()
        self.trace.ready("command_B_final_ready", session_id=session_id)
        b_final_resources = dict(
            scheduler=self.scheduler.resource_snapshot(session_id),
            previous_phase=self.phase_budget.snapshot() if self.phase_budget else None,
            background=[dict(task_id=getattr(f,'task_id','external_future'),
                             running=f.running(),done=f.done(),cancelled=f.cancelled())
                        for f in self.background],
        )
        self.trace.ready("b_final_resource_snapshot", session_id=session_id,
                         resources=b_final_resources)
        cached_presence = None
        if presence_future is not None:
            try:
                cached_presence = presence_future.result()
            except Exception as error:
                self.trace.ready("first_window_presence_fallback", session_id=session_id,
                                 error=repr(error))
        presence_cpu_future = None
        adoption_dependencies = ()
        if stage_v2:
            from .phase_budget import PhaseBudget
            def completion_fence(stage, resource):
                if m.device.type == "npu":
                    import torch
                    torch.npu.current_stream(m.device).synchronize()
            self.phase_budget = PhaseBudget(
                compute=int(os.environ.get("TSASR_PHASE_COMPUTE_BUDGET", "2")),
                om=int(os.environ.get("TSASR_PHASE_OM_BUDGET", "1")),
                transfer=1, trace=self.trace, session_id=session_id,
                completion_fence=completion_fence, cancel_event=cancel,
            )
            if target_cache is not None and hasattr(target_cache, "adopt_pending_for_presence"):
                adoption = target_cache.adopt_pending_for_presence()
                adoption_dependencies = tuple(adoption.dependencies)
        if target_cache is not None and hasattr(target_cache, "finalize"):
            target_cache.finalize()

        def presence():
            start = time.perf_counter()
            try:
                if cached_presence is not None:
                    if cached_presence["probability"] < m.threshold:
                        cancel.set()
                    self.trace.ready("presence_decision_ready", session_id=session_id,
                                     accepted=not cancel.is_set(), scope="first_window")
                    return cached_presence
                prepared = (
                    references_future.result()
                    if references_future is not None
                    else None
                )
                active_a = Path(prepared["path"]) if prepared is not None else a
                active_refs = (
                    prepared.get("references") if prepared is not None else refs
                )
                if target_cache is not None:
                    active_refs = dict(active_refs or {}, target_cache=target_cache)
                execution = self.device_context() if stage_v2 else self.execution("presence")
                with execution, self.presence_lock:
                    m._reference_local.references = active_refs
                    try:
                        if stage_v2:
                            from .presence_prepare import resume_presence_scores
                            from .presence_stage_execution import bind_presence_stages
                            with bind_presence_stages(m, session_id, self.phase_budget.lease):
                                scores = resume_presence_scores(m, presence_cpu_future.result(), session_id)
                        else:
                            scores = m._presence_scores(active_a, raw, b)
                        probability, features = m._presence(*scores)
                        decision.update(
                            probability=probability,
                            features=features,
                            schedule=m._last_presence_schedule,
                        )
                        if probability < m.threshold:
                            cancel.set()
                        self.trace.ready(
                            "presence_decision_ready",
                            session_id=session_id,
                            accepted=not cancel.is_set(),
                        )
                        return decision
                    finally:
                        m._reference_local.references = None
            finally:
                timing["presence_wall_seconds"] = time.perf_counter() - start

        cpu_future = None

        def cpu_prepare():
            from .stage_aware import prepare_nano_cpu
            packet = prepare_nano_cpu(m, b, session_id, cancel_event=cancel)
            timing["nano_cpu_prepare_seconds"] = packet.timings["wall_seconds"]
            self.trace.ready("nano_cpu_ready", session_id=session_id)
            if cancel.is_set():
                packet.discard("presence_rejected")
            return packet

        def presence_cpu_prepare():
            from .presence_prepare import prepare_presence_cpu
            prepared = references_future.result() if references_future is not None else None
            active_a = Path(prepared["path"]) if prepared is not None else a
            packet = prepare_presence_cpu(m, active_a, raw, b, session_id, target_cache=target_cache,
                prepare_spectral=os.environ.get("TSASR_PRESENCE_PREPARE_SPECTRAL", "1") == "1")
            timing["presence_cpu_prepare_seconds"] = packet.timings["wall_seconds"]
            return packet

        def nano():
            if cancel.is_set():
                return ""
            start = time.perf_counter()
            try:
                execution = self.device_context() if stage_v2 else self.execution("nano_asr")
                with execution, self.nano_lock:
                    if cancel.is_set():
                        return ""
                    from contextlib import nullcontext
                    if stage_v2:
                        from .nano_stage_execution import bind_nano_stages
                        def observe(stage, event, **fields):
                            self.trace.ready(stage + "_" + event, **fields)
                        binding = bind_nano_stages(m, session_id, self.phase_budget.lease, cancel,
                                                   observer=observe)
                    else:
                        binding = nullcontext()
                    with binding:
                        text = m._transcribe(
                            b, num_beams=beams,
                            **({"cancel_event": cancel} if speculative else {}),
                            **(dict(prepared_cpu=cpu_future.result(), session_id=session_id)
                               if cpu_future is not None else {}),
                        )
                    capture = getattr(getattr(m, "_benchmark_nano_local", None), "record", None)
                    if capture is not None and capture.get("session_id") == session_id:
                        nano_quality.update(capture)
                    self.trace.ready("nano_result_ready", session_id=session_id)
                    return text
            finally:
                timing["decode_seconds"] = time.perf_counter() - start

        # Resource-aware keeps presence first on a single device slot. Eager
        # always publishes both ready tasks; physical overlap is configurable.
        speculative = self.policy in {"eager_speculative", "stage_v2"} and not serial_tail
        policy_reason = "explicit policy"
        if self.policy == "resource_aware":
            history = [r for r in m._policy_observations
                       if r.get("policy", "presence_first") in
                       {"presence_first", "eager_speculative", "resource_aware"}]
            serial = [
                r["seconds"] for r in history if not r["speculative"] and r["accepted"]
            ]
            eager = [
                r["seconds"] for r in history if r["speculative"] and r["accepted"]
            ]
            serial_neg = [
                r["seconds"]
                for r in history
                if not r["speculative"] and not r["accepted"]
            ]
            eager_neg = [
                r["seconds"] for r in history if r["speculative"] and not r["accepted"]
            ]
            enough = len(serial) >= 3 and len(eager) >= 3
            negative_safe = not eager_neg or (
                bool(serial_neg)
                and statistics.median(eager_neg) <= statistics.median(serial_neg) * 1.05
            )
            speculative = (
                self.max_npu_concurrency > 1
                and enough
                and negative_safe
                and statistics.median(eager) < statistics.median(serial) * 0.98
            )
            policy_reason = (
                "measured positive benefit and negative guard passed"
                if speculative
                else "insufficient evidence or contention/negative guard"
            )

        if self.policy in {"stage_aware", "stage_v2"} and not serial_tail:
            cpu_future = self.submit(session_id, "nano_cpu_prepare_task", cpu_prepare,
                                     resource="cpu", priority=0)
            policy_reason = "CPU audio preparation overlaps presence; heavy NPU stages serialized"
        if stage_v2 and cached_presence is None:
            presence_cpu_future = self.submit(session_id, "presence_cpu_prepare_task", presence_cpu_prepare,
                depends=(references_future,) if references_future is not None else (), resource="cpu", priority=0)
            policy_reason = ("Presence completes before Nano CPU preparation and inference" if serial_tail else
                             "Independent CPU preparation and Encoder/Decode/Presence stage budgets; upstream workers retained")
        nf = None
        if self.policy == "nano_first":
            nf = self.submit(session_id, "nano_asr_task", nano, priority=0)
        presence_deps = tuple(d for d in (references_future, nf, presence_cpu_future) if d is not None) + adoption_dependencies
        pf = self.submit(session_id, "presence_task", presence,
                         depends=presence_deps, priority=0, resource="cpu" if stage_v2 else "npu")
        if speculative:
            # Speaker embeddings are Presence inputs, never Nano acoustic inputs.
            # Legacy coupling is retained only for controlled rollback/A-B.
            nano_dependencies = ((cpu_future,) + (adoption_dependencies if wait_prefetch_for_nano else ())) if stage_v2 else ()
            nf = self.submit(session_id, "nano_asr_task", nano, priority=10,
                resource="cpu" if stage_v2 else "npu",
                depends=nano_dependencies)
        elif cpu_future is not None:
            nf = self.submit(session_id, "nano_asr_task", nano,
                             depends=(cpu_future, pf), priority=0)
        try:
            d = pf.result()
        except BaseException:
            cancel.set()
            if nf:
                nf.cancel()
            if cpu_future is not None:
                cpu_future.cancel()
                self.background.append(cpu_future)
            raise
        accepted = d["probability"] >= m.threshold
        transcript = ""
        if accepted:
            if serial_tail:
                cpu_future = self.submit(session_id, "nano_cpu_prepare_task", cpu_prepare,
                                         resource="cpu", priority=0)
                nf = self.submit(session_id, "nano_asr_task", nano, depends=(cpu_future,),
                                 resource="cpu", priority=10)
            elif nf is None:
                nf = self.submit(session_id, "nano_asr_task", nano)
            transcript = nf.result()
        elif nf is not None:
            cancel.set()
            nf.cancel()
            self.background.append(nf)
        if not accepted and cpu_future is not None:
            cpu_future.cancel()
            def discard_prepared(f):
                if not f.cancelled() and f.exception() is None:
                    f.result().discard("presence_rejected")
            cpu_future.add_done_callback(discard_prepared)
            self.background.append(cpu_future)
        timing.setdefault("decode_seconds", 0.0)
        memory = {
            "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024
        }
        if m.device.type in ("npu", "cuda"):
            import torch

            backend = getattr(torch, m.device.type)
            memory.update(
                device_allocated_mb=backend.memory_allocated(m.device) / 1048576,
                device_reserved_mb=backend.memory_reserved(m.device) / 1048576,
                device_peak_allocated_mb=backend.max_memory_allocated(m.device)
                / 1048576,
            )
        pool = getattr(m, "_om_lstm_pool", None)
        if pool is not None:
            memory["lstm_bucket_calls"] = {
                str(k): v for k, v in getattr(pool, "calls", {}).items()
            }
            kernels = [
                kernel
                for entries in getattr(pool, "buckets", {}).values()
                for _, kernel in entries
            ]
            profile = [
                row for kernel in kernels for row in getattr(kernel, "profile", [])
            ]
            if profile:
                memory["lstm_acl_cumulative_seconds"] = {
                    k: sum(row[k] for row in profile) for k in profile[0]
                }
        self.trace.ready(
            "final_result_ready", session_id=session_id, accepted=accepted, **memory
        )
        m._policy_observations.append(
            dict(
                speculative=speculative,
                policy=self.policy,
                accepted=accepted,
                seconds=time.perf_counter() - phase_started,
            )
        )
        m._policy_observations[:] = m._policy_observations[-100:]
        preparation_profiles = {}
        for name, future in (("nano", cpu_future), ("presence", presence_cpu_future)):
            if future is not None and future.done() and not future.cancelled() and future.exception() is None:
                packet = future.result()
                if hasattr(packet, "summary"):
                    preparation_profiles[name] = packet.summary()
        return dict(
            output=transcript if accepted else "NULL",
            accepted=accepted,
            transcript=transcript if accepted else "",
            presence_probability=d["probability"],
            presence_threshold=m.threshold,
            presence_features=dict(zip(m.calibrator["features"], d["features"])),
            keyword_phone_ids=ids,
            missing_keyword_phones=missing,
            nano_num_beams=beams,
            nano_optimizations=dict(
                getattr(m, "nano_optimizations", {}), beam_backend=m.nano_beam_backend,
                beam_indices=os.environ.get("TSASR_NANO_BEAM_INDICES", "0") == "1",
            ),
            presence_parallel=m._presence_mode(),
            presence_schedule=d["schedule"],
            presence_scope=d.get("scope", "full_command"),
            presence_input_samples=d.get("input_samples"),
            scheduler_policy=self.policy,
            max_npu_concurrency=self.max_npu_concurrency,
            speculative_asr=speculative,
            speculative_cpu_prepare=cpu_future is not None and not serial_tail,
            policy_reason=policy_reason,
            session_id=session_id,
            nano_prefetch_barrier_enabled=stage_v2 and wait_prefetch_for_nano,
            nano_waits_for_speaker_prefetch=stage_v2 and wait_prefetch_for_nano and bool(adoption_dependencies),
            b_final_resources=b_final_resources,
            resource_metrics=memory,
            phase_resources=self.phase_budget.snapshot() if stage_v2 else None,
            preparation_profiles=preparation_profiles,
            benchmark_nano_quality=dict(nano_quality) if accepted else {},
            stage_timings=dict(
                extract=extract,
                **timing,
                total_seconds=time.perf_counter() - total_started,
            ),
        )

    def drain(self):
        for future in self.background:
            try:
                future.result()
            except (CancelledError, Exception):
                pass
        self.background.clear()

    def close(self):
        self.drain()
        self.scheduler.shutdown()
