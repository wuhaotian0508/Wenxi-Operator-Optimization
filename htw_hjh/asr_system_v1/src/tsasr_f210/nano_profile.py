"""Opt-in observation of the actual F210 Nano path, without changing search.

Host spans have inclusive and exclusive durations. Accelerator stream events
are diagnostic only: their elapsed intervals are NOT pure kernel durations.
No per-token synchronize, tensor inspection copy, or output-score retention.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import resource
import threading
import time
import uuid

_active = ContextVar("f210_nano_profile", default=None)
_nothing = nullcontext()


def current_profile():
    return _active.get()


def profile_span(name):
    profile = _active.get()
    return profile.span(name) if profile is not None else _nothing


def tensor_shape(value):
    return list(value.shape) if hasattr(value, "shape") else None


def cache_snapshot(cache):
    layers = []
    for layer in getattr(cache, "layers", ()):
        entry = {}
        for name in ("keys", "values"):
            value = getattr(layer, name, None)
            if value is not None:
                entry[name] = dict(shape=tensor_shape(value), dtype=str(value.dtype),
                                   logical_bytes=value.numel() * value.element_size())
        layers.append(entry)
    return dict(type=type(cache).__name__, layers=layers,
                logical_bytes=sum(v["logical_bytes"] for x in layers for v in x.values()))


class NanoProfile:
    def __init__(self, label="nano", *, device_events=False, capture_tensors=False):
        self.profile_id = uuid.uuid4().hex
        self.label = label
        self.device_events = device_events
        self.capture_tensors = capture_tensors
        self.tensors = {}
        self.origin = time.perf_counter()
        self.spans = []
        self.stack = []
        self.steps = []
        self.metadata = {}
        self._undo = []
        self._event_pairs = []
        self._caches = set()
        self._step_start = None
        self._generation_start = None
        self._forwards = []
        self.device_event_error = None

    @contextmanager
    def span(self, name, *, device=False):
        start = time.perf_counter()
        record = dict(name=name, start_seconds=start - self.origin,
                      thread=threading.current_thread().name,
                      parent=self.stack[-1]["name"] if self.stack else None,
                      children_wall_seconds=0.0, device_execution_seconds=None,
                      sync_wait_seconds=None, queue_wait_seconds=0.0)
        thread_start = time.thread_time()
        process_start = time.process_time()
        pair = None
        if device and self.device_events:
            try:
                import torch
                begin = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                begin.record()
                pair = (begin, end)
            except Exception as error:
                self.device_event_error = repr(error)
        self.stack.append(record)
        try:
            yield record
        finally:
            if pair is not None:
                try:
                    pair[1].record()
                    self._event_pairs.append((record, *pair))
                except Exception as error:
                    # Diagnostic timing must not mask an inference exception,
                    # skip cleanup, or prevent the host span being recorded.
                    self.device_event_error = repr(error)
            duration = time.perf_counter() - start
            record.update(wall_seconds=duration,
                          thread_cpu_seconds=time.thread_time() - thread_start,
                          process_cpu_seconds=time.process_time() - process_start)
            record["exclusive_wall_seconds"] = max(0.0, duration - record.pop("children_wall_seconds"))
            self.stack.pop()
            if self.stack:
                self.stack[-1]["children_wall_seconds"] += duration
            self.spans.append(record)

    def patch(self, owner, name, replacement):
        """Restore instance overrides exactly, including on exceptions."""
        existed = name in owner.__dict__
        old = owner.__dict__.get(name)
        setattr(owner, name, replacement)
        self._undo.append((owner, name, existed, old))

    def wrap(self, owner, name, stage, *, after=None, device=False):
        original = getattr(owner, name)

        @wraps(original)
        def call(*args, **kwargs):
            # Some observed functions are module globals. Concurrent users of
            # the same library must not enter this request's span stack.
            if _active.get() is not self:
                return original(*args, **kwargs)
            with self.span(stage, device=device) as span:
                result = original(*args, **kwargs)
            if after:
                after(args, kwargs, result, span)
            return result

        self.patch(owner, name, call)

    def _loaded(self, args, kwargs, output, span):
        self.metadata["frontend_speech_shape"] = tensor_shape(output.get("speech"))
        lengths = output.get("speech_lengths")
        if hasattr(lengths, "tolist") and str(lengths.device) == "cpu":
            self.metadata["frontend_actual_lengths"] = lengths.tolist()
        fake = output.get("fake_token_len")
        if hasattr(fake, "tolist") and str(fake.device) == "cpu":
            self.metadata["acoustic_prefix_lengths"] = fake.tolist()

    def _encoded(self, args, kwargs, output, span):
        self.metadata["encoder_input_shape"] = tensor_shape(args[0] if args else kwargs.get("speech"))
        self.metadata["encoder_output_shape"] = tensor_shape(output[0])

    def _adapted(self, args, kwargs, output, span):
        self.metadata["adaptor_output_shape"] = tensor_shape(output[0])

    def _forward(self, original):
        @wraps(original)
        def call(*args, **kwargs):
            if _active.get() is not self:
                return original(*args, **kwargs)
            name = "qwen_prefill" if not self._forwards else "qwen_decode_forward"
            with self.span(name, device=True) as record:
                output = original(*args, **kwargs)
            if self.capture_tensors and not self._forwards:
                # Quality-only capture pass. Clone just the final prompt row,
                # not every vocabulary logit for every input position/token.
                self.tensors["prefill_last_logits"] = output.logits[:, -1].detach().clone()
            record["inputs_embeds_shape"] = tensor_shape(kwargs.get("inputs_embeds"))
            record["input_ids_shape"] = tensor_shape(kwargs.get("input_ids"))
            cache = getattr(output, "past_key_values", None)
            if cache is not None:
                snapshot = cache_snapshot(cache)
                if not self._forwards:
                    self.metadata["kv_after_prefill_before_shared_expansion"] = snapshot
                self.metadata["kv_latest"] = snapshot
                record["kv_logical_bytes"] = snapshot["logical_bytes"]
                if id(cache) not in self._caches:
                    self._caches.add(id(cache))
                    self.wrap(cache, "reorder_cache", "kv_reorder")
            self._forwards.append(record)
            return output
        return call

    def _step_done(self, args, kwargs, result, span):
        now = time.perf_counter()
        if self._step_start is None:
            return
        self.steps.append(dict(step=len(self.steps) + 1,
                               start_seconds=self._step_start - self.origin,
                               finish_seconds=now - self.origin,
                               wall_seconds=now - self._step_start,
                               forward_wall_seconds=self._forwards[-1]["wall_seconds"] if self._forwards else None,
                               finished=not bool(result)))
        self._step_start = now

    def start_generation(self, embeds, beams):
        if self.capture_tensors:
            self.tensors["prompt_embeds"] = embeds.detach().clone()
        self.metadata.update(prompt_embeds_shape=tensor_shape(embeds),
                             prompt_length=int(embeds.shape[1]), beam_count=beams,
                             max_new_tokens=64)
        self._generation_start = self._step_start = time.perf_counter()

    def capture_inputs(self, batch, source_ids):
        if not self.capture_tensors:
            return
        self.tensors["source_ids"] = source_ids.detach().clone()
        for name in ("attention_mask", "fake_token_len", "fbank_beg"):
            value = batch.get(name)
            if hasattr(value, "detach"):
                self.tensors[name] = value.detach().clone()

    def export_fixture(self, path):
        """Export outside latency samples; this deliberately copies to CPU."""
        if not self.capture_tensors:
            raise ValueError("fixture capture is disabled")
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fixture = {name: value.detach().cpu().clone() for name, value in self.tensors.items()}
        fixture.update(raw_token_ids=self.metadata.get("raw_token_ids"),
                       metadata=dict(self.metadata), capture_mode="quality_only_excluded_from_latency")
        torch.save(fixture, path)
        self.tensors.clear()
        return fixture

    def finish_generation(self, generated, tokenizer):
        # Done after the timed generation. This diagnostic copy is visible as
        # a separate span and does not repeat a copy at every token.
        with self.span("profile_capture_raw_tokens"):
            ids = generated.detach().cpu().tolist()
        self.metadata["raw_token_ids"] = ids
        eos = tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (tuple, list)) else [eos])
        sequence = ids[0]
        positions = [i for i, token in enumerate(sequence) if token in eos_ids]
        self.metadata.update(selected_sequence_tokens=len(sequence),
                             selected_non_eos_tokens=sum(token not in eos_ids for token in sequence),
                             eos_positions=positions, decoding_iterations=len(self.steps),
                             max_new_tokens_reached=len(self.steps) >= 64,
                             final_iteration_finished=self.steps[-1]["finished"] if self.steps else None)

    @contextmanager
    def bind(self, nano, tokenizer):
        token = _active.set(self)
        try:
            self.wrap(nano, "data_load_speech", "audio_prepare", after=self._loaded)
            self.wrap(nano.audio_encoder, "forward", "acoustic_encoder", after=self._encoded, device=True)
            self.wrap(nano.audio_adaptor, "forward", "adaptor", after=self._adapted, device=True)
            # Observe the real library functions called by data_load_speech.
            import sys
            module = sys.modules[nano.__class__.__module__]
            for name, stage in [("load_audio_text_image_video", "audio_load"), ("extract_fbank", "fbank")]:
                if hasattr(module, name):
                    self.wrap(module, name, stage)
            llm = nano.llm
            self.patch(llm, "forward", self._forward(llm.forward))
            for name in ("_get_top_k_continuations", "_get_running_beams_for_next_iteration",
                         "_update_finished_beams", "_check_early_stop_heuristic",
                         "_gather_beams", "_update_model_kwargs_for_generation",
                         "prepare_inputs_for_generation"):
                if hasattr(llm, name):
                    self.wrap(llm, name, "beam_" + name.lstrip("_"))
            original_stop = llm._beam_search_has_unfinished_sequences

            def stop(*args, **kwargs):
                if _active.get() is not self:
                    return original_stop(*args, **kwargs)
                # HF immediately applies `not` to this scalar. Convert once
                # here instead, so the existing synchronization is measured,
                # without adding a second scalar-to-host operation.
                with self.span("beam_stop_check") as span:
                    result = bool(original_stop(*args, **kwargs))
                self._step_done(args, kwargs, result, span)
                return result

            self.patch(llm, "_beam_search_has_unfinished_sequences", stop)
            yield self
        finally:
            for owner, name, existed, old in reversed(self._undo):
                if existed:
                    setattr(owner, name, old)
                else:
                    delattr(owner, name)
            self._undo.clear()
            _active.reset(token)

    def resolve_device_events(self):
        if not self._event_pairs:
            return
        try:
            import torch
            start = time.perf_counter()
            torch.npu.synchronize()
            self.metadata["diagnostic_final_global_sync_seconds"] = time.perf_counter() - start
            for record, begin, end in self._event_pairs:
                # Event intervals include stream idle gaps/competition. Never
                # label them as the sum of NPU kernel execution durations.
                record["device_stream_elapsed_seconds"] = begin.elapsed_time(end) / 1000
        except Exception as error:
            self.device_event_error = repr(error)
        self._event_pairs.clear()

    def export(self):
        grouped = {}
        for span in self.spans:
            group = grouped.setdefault(span["name"], dict(calls=0, wall_seconds=0.0,
                exclusive_wall_seconds=0.0, thread_cpu_seconds=0.0, process_cpu_seconds=0.0))
            group["calls"] += 1
            for key in ("wall_seconds", "exclusive_wall_seconds", "thread_cpu_seconds", "process_cpu_seconds"):
                group[key] += span[key]
        ttft = None
        if self.steps and self._generation_start is not None:
            ttft = self.steps[0]["finish_seconds"] - (self._generation_start - self.origin)
        decode_steps = [step["wall_seconds"] for step in self.steps[1:]]
        def percentile(values, q):
            if not values:
                return None
            ordered = sorted(values)
            index = (len(ordered) - 1) * q
            lower = int(index)
            upper = min(lower + 1, len(ordered) - 1)
            return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)
        generation = grouped.get("generate", {}).get("wall_seconds", 0.0)
        total = grouped.get("nano_total", {}).get("wall_seconds", 0.0)
        return dict(profile_id=self.profile_id, label=self.label, mode="device_events" if self.device_events else "host_observation",
                    metadata=self.metadata, stages=grouped, spans=self.spans, token_steps=self.steps,
                    token_metrics=dict(ttft_candidate_seconds=ttft,
                        decode_after_first_step_seconds=sum(decode_steps),
                        tpot_mean_seconds=sum(decode_steps) / len(decode_steps) if decode_steps else None,
                        tpot_p50_seconds=percentile(decode_steps, .5), tpot_p95_seconds=percentile(decode_steps, .95),
                        iterations_per_second=len(self.steps) / generation if generation else None,
                        selected_tokens_per_generation_second=self.metadata.get("selected_sequence_tokens", 0) / generation if generation else None),
                    total_wall_seconds=total, device_event_error=self.device_event_error,
                    resources=dict(process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                                   process_thread_count=len(os.listdir('/proc/self/task'))),
                    limitations=["process CPU spans include concurrent threads and are not additive",
                                 "wall minus CPU is not device time; pure kernel/sync fields remain null",
                                 "TTFT is first beam candidate ready, not committed client text",
                                 "token steps are search iterations; selected EOS path can be shorter"])

    def write(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (self.label + "_" + self.profile_id + ".json")
        path.write_text(json.dumps(self.export(), ensure_ascii=False, indent=2) + "\n")
        return path
