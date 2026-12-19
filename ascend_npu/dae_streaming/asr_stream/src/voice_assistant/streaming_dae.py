"""Chunked (streaming) command DAE for the resident assistant.

The command audio arrives in 20 ms frames while the user speaks.  Every
``stride`` seconds a window of ``chunk`` seconds is separated by the DAE in a
background thread; when the utterance ends the last window is processed and the
pieces are stitched (overlap removed).  The stitched B replaces the command
separation inside ``F210TSASR.infer``.

This is an approximation of the full-utterance path: the bidirectional LSTM
cannot see the future beyond each window, so the stitched waveform differs
slightly from the whole-utterance B.  On the board it changes the transcript on
a small fraction of samples and leaves the presence decision unchanged in the
tested set.
"""
from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


class StreamingDAE:
    def __init__(self, model, prepared, text: str, scratch: Path,
                 chunk: float = 3.0, overlap: float = 0.15):
        self.model = model
        self.prepared = prepared
        self.text = text
        self.scratch = Path(scratch)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.chunk = int(chunk * SAMPLE_RATE)
        self.overlap = int(overlap * SAMPLE_RATE)
        self.stride = self.chunk - self.overlap
        self.buffer = np.zeros(0, dtype=np.float32)
        self.next_start = 0
        self.pieces: list[tuple[int, np.ndarray]] = []
        self.error: BaseException | None = None
        self.jobs: queue.Queue = queue.Queue()
        self.worker = threading.Thread(target=self._run, name="stream_dae", daemon=True)
        self.worker.start()
        self.count = 0

    # ---- called from the capture loop -------------------------------------
    def push(self, pcm: bytes) -> None:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        self.buffer = np.concatenate([self.buffer, x]) if self.buffer.size else x
        while self.next_start + self.chunk <= self.buffer.size:
            seg = self.buffer[self.next_start:self.next_start + self.chunk].copy()
            self.jobs.put((self.next_start, seg))
            self.next_start += self.stride

    def finish(self) -> Path | None:
        if self.next_start < self.buffer.size:
            seg = self.buffer[self.next_start:].copy()
            if seg.size >= 0.2 * SAMPLE_RATE:
                self.jobs.put((self.next_start, seg))
            self.next_start += self.stride
        self.jobs.put(None)
        self.worker.join()
        if self.error is not None or not self.pieces:
            return None
        return self._stitch()

    # ---- worker -----------------------------------------------------------
    def _run(self) -> None:
        import torch
        while True:
            job = self.jobs.get()
            if job is None:
                return
            start, seg = job
            try:
                wav = self._separate(seg)
                self.pieces.append((start, wav))
            except BaseException as error:  # noqa: BLE001 - surfaced by finish()
                self.error = error
                return

    def _separate(self, seg: np.ndarray) -> np.ndarray:
        import torch
        from tsasr_f210.model import _load_dae_audio

        self.count += 1
        path = self.scratch / f"stream_{self.count:03d}.wav"
        sf.write(str(path), seg, SAMPLE_RATE, subtype="PCM_16")
        model = self.model
        command = _load_dae_audio(path).unsqueeze(0).to(model.device)
        condition, _, _ = model._condition(self.prepared["waveform"], self.text)
        with torch.inference_mode(), torch.autocast(model.device.type, dtype=torch.float16,
                                                    enabled=model.device.type == "npu"):
            estimate, _ = model.dae(command, self.prepared["waveform"], condition)
        return estimate[0].detach().float().cpu().numpy()

    # ---- stitching --------------------------------------------------------
    def _stitch(self) -> Path:
        total = self.buffer.size
        out = np.zeros(total + 1, dtype=np.float32)
        first = True
        for start, wav in sorted(self.pieces, key=lambda item: item[0]):
            if first:
                piece = wav
                first = False
            else:
                piece = wav[self.overlap:]
                start = start + self.overlap
            n = min(len(piece), total - start)
            if n <= 0:
                continue
            out[start:start + n] = piece[:n]
        path = self.scratch / "stream_command_B.wav"
        sf.write(str(path), out[:total], SAMPLE_RATE, subtype="PCM_16")
        return path
