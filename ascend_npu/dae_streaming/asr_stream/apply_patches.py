#!/usr/bin/env python3
"""Apply the streaming-DAE hooks to the private assistant copy.

Idempotent: each replacement asserts its anchor is present exactly once.
Run from the asr_stream root (contains src/ and run_assistant.py).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def patch(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if new in text:
        print("already patched:", path)
        return
    if text.count(old) != 1:
        raise SystemExit(f"anchor not unique in {path}: {old[:60]!r}")
    path.write_text(text.replace(old, new))
    print("patched:", path)


backend = ROOT / "src/voice_assistant/backend.py"
patch(
    backend,
    "        self.enrollment_future = self.enrollment_worker.submit(prepare)\n",
    "        self.enrollment_future = self.enrollment_worker.submit(prepare)\n"
    "        self._stream_wake_pcm = pcm\n"
    "        self._stream_wake_word = wake_word\n"
    "        self._stream = None\n"
    "        self._stream_buf = []\n"
    "        self._stream_a = None\n"
    "        self._stream_refs = None\n",
)

patch(
    backend,
    "    def transcribe(self, pcm, wake=False, enrollment=None, wake_word=None):\n",
    "    def _maybe_start_stream(self):\n"
    "        if self.full is None or getattr(self, '_stream', None) is not None:\n"
    "            return\n"
    "        if self.enrollment_future is not None and not self.enrollment_future.done():\n"
    "            return\n"
    "        prepared = getattr(self.full, '_prepared_enrollment', None)\n"
    "        if prepared is None:\n"
    "            return\n"
    "        from voice_assistant.streaming_dae import StreamingDAE\n"
    "        self._stream_a = prepared.get('path')\n"
    "        self._stream_refs = prepared.get('references')\n"
    "        self._stream = StreamingDAE(self.full, prepared, self._stream_wake_word,\n"
    "                                    Path(self.scratch.name) / 'stream')\n"
    "        if self._stream_a is None:\n"
    "            self._stream = None\n"
    "            return\n"
    "        for chunk in getattr(self, '_stream_buf', []):\n"
    "            self._stream.push(chunk)\n"
    "        self._stream_buf = []\n"
    "\n"
    "    def push_stream(self, pcm):\n"
    "        if self.full is None:\n"
    "            return\n"
    "        self._stream_buf.append(pcm)\n"
    "        self._maybe_start_stream()\n"
    "        if getattr(self, '_stream', None) is not None and self._stream_buf:\n"
    "            for chunk in self._stream_buf:\n"
    "                self._stream.push(chunk)\n"
    "            self._stream_buf = []\n"
    "\n"
    "    def take_streamed_b(self):\n"
    "        self._maybe_start_stream()\n"
    "        stream = getattr(self, '_stream', None)\n"
    "        self._stream = None\n"
    "        if stream is None:\n"
    "            return None\n"
    "        try:\n"
    "            return stream.finish()\n"
    "        except BaseException:\n"
    "            return None\n"
    "\n"
    "    def transcribe(self, pcm, wake=False, enrollment=None, wake_word=None, b_path=None):\n",
)

patch(
    backend,
    "                result = self.full.infer(wake_path, command_path, wake_word)\n",
    "                if b_path is not None and getattr(self, '_stream_a', None) is not None:\n"
    "                    original = self.full._extract\n"
    "                    a_path, refs, streamed = Path(self._stream_a), self._stream_refs, Path(b_path)\n"
    "\n"
    "                    def use_streamed(wake_audio, command_audio, text):\n"
    "                        self.full._active_enrollment_references = refs\n"
    "                        return a_path, streamed, [], []\n"
    "\n"
    "                    self.full._extract = use_streamed\n"
    "                    try:\n"
    "                        result = self.full.infer(wake_path, command_path, wake_word)\n"
    "                    finally:\n"
    "                        self.full._extract = original\n"
    "                else:\n"
    "                    result = self.full.infer(wake_path, command_path, wake_word)\n",
)

core = ROOT / "src/voice_assistant/core.py"
patch(
    core,
    "            text = self.backend.transcribe(utterance.pcm, wake=False,\n"
    "                                           enrollment=self.wake_audio, wake_word=self.wake_word)\n",
    "            take = getattr(self.backend, 'take_streamed_b', None)\n"
    "            text = self.backend.transcribe(utterance.pcm, wake=False,\n"
    "                                           enrollment=self.wake_audio, wake_word=self.wake_word,\n"
    "                                           b_path=take() if take is not None else None)\n",
)

runner = ROOT / "run_assistant.py"
patch(
    runner,
    "            utterance = segmenter.feed(pcm, timestamp)\n",
    "            utterance = segmenter.feed(pcm, timestamp)\n"
    "            if assistant.state == 'command' and utterance is None:\n"
    "                push = getattr(backend, 'push_stream', None)\n"
    "                if push is not None:\n"
    "                    push(pcm)\n",
)
print("done")
