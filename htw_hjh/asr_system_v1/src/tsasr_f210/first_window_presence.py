"""Run one Presence gate on the first separated command window."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import os
import time

import numpy as np
import soundfile as sf
import torch


class FirstWindowPresence:
    def __init__(self, model, enrollment_future, scratch, session_id, raw_prefix):
        self.model = model
        self.enrollment_future = enrollment_future
        self.scratch = Path(scratch)
        self.session_id = session_id
        self.raw_prefix = raw_prefix
        self.future = None

    def on_piece(self, start, waveform):
        if start != 0 or self.future is not None:
            return
        samples = len(waveform)
        raw_pcm = self.raw_prefix(samples)
        if len(raw_pcm) != samples * 2:
            raise ValueError("First-window raw and separated audio lengths differ")
        raw_path = self.scratch / "presence_first_raw.wav"
        b_path = self.scratch / "presence_first_B.wav"
        sf.write(raw_path, np.frombuffer(raw_pcm, dtype="<i2"), 16000, subtype="PCM_16")
        sf.write(b_path, waveform, 16000, subtype="PCM_16")

        def score():
            m = self.model
            prepared = self.enrollment_future.result()
            references = prepared["references"]
            a_path = Path(prepared["path"])
            started = time.perf_counter()
            with m.runtime.device_context(), m.runtime.presence_lock, torch.inference_mode():
                trace = m.runtime.trace
                tasks = (
                    ("persona", lambda: m._persona_probability(raw_path, b_path, a_path)),
                    ("campplus", lambda: m._campplus_scores(a_path, b_path)),
                    ("redimnet", lambda: m._redimnet_2s_score(a_path, b_path)),
                )
                parallel = os.environ.get("TSASR_FIRST_WINDOW_PRESENCE_PARALLEL", "0") == "1"
                streams = {}
                if parallel and m.device.type == "npu":
                    # Enrollment futures synchronize their reference tensors
                    # before completing. Models and references outlive workers.
                    streams = {name: torch.npu.Stream(device=m.device) for name, _ in tasks}

                def invoke(name, function):
                    with m.runtime.device_context(), torch.inference_mode():
                        m._reference_local.references = references
                        stage_start = time.perf_counter()
                        context = torch.npu.stream(streams[name]) if streams else nullcontext()
                        try:
                            with trace.span("first_window_presence_" + name,
                                            session_id=self.session_id, resource="npu",
                                            start_sample=0, samples=samples), context:
                                value = function()
                                if streams:
                                    streams[name].synchronize()
                            return value, dict(seconds=time.perf_counter() - stage_start)
                        finally:
                            m._reference_local.references = None

                if parallel:
                    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="first_presence") as pool:
                        futures = {name: pool.submit(invoke, name, function) for name, function in tasks}
                        completed = {name: future.result() for name, future in futures.items()}
                else:
                    completed = {name: invoke(name, function) for name, function in tasks}
                values = {name: result[0] for name, result in completed.items()}
                schedule = dict(mode="first_window_parallel" if parallel else "first_window_serial",
                                tasks={name: result[1] for name, result in completed.items()})
                probability, features = m._presence(
                    values["redimnet"], values["campplus"], values["persona"])
                schedule["seconds"] = time.perf_counter() - started
                trace.ready("first_window_presence_decision_ready",
                            session_id=self.session_id, accepted=probability >= m.threshold,
                            probability=probability, samples=samples)
                return dict(probability=probability, features=features, schedule=schedule,
                            scope="first_window", input_samples=samples)

        self.future = self.model.runtime.submit(
            self.session_id, "first_window_presence_task", score,
            depends=(self.enrollment_future,), resource="cpu", priority=0)
