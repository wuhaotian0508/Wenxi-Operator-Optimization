"""Dependency-driven, bounded resource scheduling and Chrome trace output.

No accelerator imports: a device context is supplied by the owning model.
A ready task never blocks a worker waiting for another Future.
"""

from __future__ import annotations
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import heapq, itertools, json, threading, time, uuid
from pathlib import Path
from typing import Callable


class Trace:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.origin = time.perf_counter()
        self.events = []
        self.task_records = []
        self.lock = threading.Lock()

    def record(self, name, start, end, **args):
        if not self.enabled:
            return
        event = dict(
            name=name,
            cat=args.get("resource", "pipeline"),
            ph="X",
            pid=1,
            tid=threading.current_thread().name,
            ts=(start - self.origin) * 1e6,
            dur=(end - start) * 1e6,
            args=args,
        )
        with self.lock:
            self.events.append(event)

    def ready(self, name, **args):
        now = time.perf_counter()
        self.record(name, now, now, **args)

    @contextmanager
    def span(self, name, **args):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, start, time.perf_counter(), **args)

    def snapshot(self):
        with self.lock:
            return list(self.events)

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "traceEvents": self.snapshot(),
                    "tasks": list(self.task_records),
                    "displayTimeUnit": "ms",
                },
                ensure_ascii=False,
            )
            + "\n"
        )


@dataclass
class Task:
    session_id: str
    stage: str
    function: Callable
    depends_on: tuple = ()
    resource: str = "npu"
    priority: int = 10
    deadline_hint: float | None = None
    safe_cancel: bool = True
    fallback: Callable | None = None
    trace_id: str = ""
    inputs: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ready_time: float | None = None
    queue_time: float | None = None
    start_time: float | None = None
    finish_time: float | None = None
    cancel_state: str = "pending"
    fallback_reason: str | None = None


class ResourceScheduler:
    def __init__(
        self,
        *,
        npu_workers=1,
        cpu_workers=2,
        trace=None,
        device_context=None,
        max_pending=256,
    ):
        if npu_workers not in (1, 2):
            raise ValueError("max_npu_concurrency must be 1 or 2")
        self.trace = trace or Trace()
        self.device_context = device_context or nullcontext
        self.cv = threading.Condition()
        self.queues = {"npu": [], "cpu": [], "io": []}
        self.pending = set()
        self.closed = False
        self.counter = itertools.count()
        self.max_pending = max_pending
        self.threads = []
        self.tasks = {}
        for resource, count in [("npu", npu_workers), ("cpu", cpu_workers), ("io", 1)]:
            for i in range(count):
                thread = threading.Thread(
                    target=self._worker,
                    args=(resource,),
                    name=f"f210_{resource}_{i}",
                    daemon=True,
                )
                thread.start()
                self.threads.append(thread)

    def submit(self, task: Task):
        result = Future()
        result.task_id = task.task_id
        submitted = time.perf_counter()
        with self.cv:
            if self.closed:
                raise RuntimeError("scheduler is closed")
            if len(self.pending) >= self.max_pending:
                raise BufferError("scheduler queue is full")
            self.pending.add(result)
            self.tasks[result] = task
        result.add_done_callback(self._forget)
        remaining = set(task.depends_on)
        lock = threading.Lock()
        enqueued = False

        def ready(_=None):
            nonlocal enqueued
            with lock:
                if enqueued or result.done():
                    return
                remaining.difference_update(d for d in tuple(remaining) if d.done())
                if remaining:
                    return
                enqueued = True
                for dep in task.depends_on:
                    if dep.cancelled():
                        result.cancel()
                        return
                    if dep.exception() is not None:
                        result.set_exception(dep.exception())
                        return
                now = time.perf_counter()
                task.ready_time = task.queue_time = now
                self.trace.ready(task.stage + "_ready", session_id=task.session_id,
                                 task_id=task.task_id, resource=task.resource)
                self.trace.record(
                    task.stage + ".dependency_wait",
                    submitted,
                    now,
                    session_id=task.session_id,
                    resource=task.resource,
                )
                with self.cv:
                    heapq.heappush(
                        self.queues[task.resource],
                        (task.priority, next(self.counter), now, task, result),
                    )
                    self.cv.notify_all()

        for dep in task.depends_on:
            dep.add_done_callback(ready)
        ready()
        return result

    def _forget(self, future):
        with self.cv:
            self.pending.discard(future)
            task = self.tasks.pop(future, None)
            if task is not None and future.cancelled():
                task.cancel_state = "cancelled_before_start"
                task.finish_time = time.perf_counter()
                self._record_task(task, 0)
            self.cv.notify_all()

    def resource_snapshot(self, session_id=None):
        """Host admission state only; never synchronize or inspect device tensors."""
        now = time.perf_counter()
        with self.cv:
            rows = []
            for future, task in self.tasks.items():
                if future.done():
                    continue
                state = ('running' if future.running() else
                         'queued' if task.queue_time is not None else 'dependency_wait')
                rows.append(dict(session_id=task.session_id, task_id=task.task_id,
                    stage=task.stage, resource=task.resource, priority=task.priority,
                    state=state, current_session=task.session_id == session_id,
                    ready_time=task.ready_time, start_time=task.start_time,
                    unfinished_dependencies=[getattr(d, 'task_id', 'external_future')
                                             for d in task.depends_on if not d.done()]))
        return dict(captured_at=now, tasks=rows,
                    note='Host task state, not physical NPU occupancy')

    def _record_task(self, task, cpu_seconds):
        if not self.trace.enabled:
            return
        record = dict(
            session_id=task.session_id,
            task_id=task.task_id,
            stage=task.stage,
            dependencies=[
                getattr(d, "task_id", "external_future") for d in task.depends_on
            ],
            resource_type=task.resource,
            priority=task.priority,
            ready_time=task.ready_time,
            queue_time=task.queue_time,
            start_time=task.start_time,
            finish_time=task.finish_time,
            cpu_seconds=cpu_seconds,
            cancel_state=task.cancel_state,
            fallback_reason=task.fallback_reason,
            inputs={k: type(v).__name__ for k, v in task.inputs.items()},
            outputs=task.outputs,
        )
        with self.trace.lock:
            self.trace.task_records.append(record)
            self.trace.task_records[:] = self.trace.task_records[-4096:]

    def _worker(self, resource):
        while True:
            with self.cv:
                self.cv.wait_for(
                    lambda: self.queues[resource] or (self.closed and not self.pending)
                )
                if not self.queues[resource]:
                    return
                _, _, queued, task, future = heapq.heappop(self.queues[resource])
            if not future.set_running_or_notify_cancel():
                continue
            start = time.perf_counter()
            task.start_time = start
            task.cancel_state = "running"
            cpu_started = time.thread_time()
            self.trace.record(
                task.stage + ".resource_wait",
                queued,
                start,
                session_id=task.session_id,
                resource=resource,
            )
            try:
                context = self.device_context() if resource == "npu" else nullcontext()
                with context:
                    value = task.function()
                task.outputs = {"type": type(value).__name__}
                task.cancel_state = "completed"
                future.set_result(value)
            except BaseException as exc:
                task.cancel_state = "failed"
                task.fallback_reason = type(exc).__name__
                future.set_exception(exc)
            finally:
                task.finish_time = time.perf_counter()
                self._record_task(task, time.thread_time() - cpu_started)
                self.trace.record(
                    task.stage,
                    start,
                    time.perf_counter(),
                    session_id=task.session_id,
                    resource=resource,
                    trace_id=task.trace_id,
                )

    def cancel_session(self, session_id, *, wait_running=False):
        with self.cv:
            items = [
                (f, t) for f, t in self.tasks.items() if t.session_id == session_id
            ]
        cancelled = sum(f.cancel() for f, t in items if t.safe_cancel)
        if wait_running:
            # A cancelled aggregate Future does not imply a running DAE/ACL
            # producer has stopped writing its session artifacts.
            for future, _ in items:
                try:
                    future.result()
                except Exception:
                    pass
        return cancelled

    def shutdown(self, wait=True):
        with self.cv:
            self.closed = True
            items = list(self.pending)
            self.cv.notify_all()
        for future in items:
            future.cancel()
        if wait:
            for thread in self.threads:
                thread.join()
