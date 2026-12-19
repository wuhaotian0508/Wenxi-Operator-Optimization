"""Audio I/O shared by the two inference programs."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


def load_audio(path: str | Path, sample_rate: int = 16000) -> torch.Tensor:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(np.asarray(audio).mean(axis=1)).float().nan_to_num()
    if int(rate) != sample_rate:
        waveform = torchaudio.functional.resample(waveform, int(rate), sample_rate)
    if waveform.numel() == 0:
        raise ValueError(f"empty audio: {path}")
    return waveform.contiguous()


def load_audio_numpy(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    return load_audio(path, sample_rate).numpy()


def fixed_length(waveform: np.ndarray, samples: int) -> np.ndarray:
    if len(waveform) < samples:
        waveform = np.pad(waveform, (0, samples - len(waveform)))
    return np.asarray(waveform[:samples], dtype=np.float32)


def windows(waveform: np.ndarray, samples: int, hop_ratio: float = .5) -> list[np.ndarray]:
    if len(waveform) <= samples:
        return [fixed_length(waveform, samples)]
    hop = max(1, round(samples * hop_ratio))
    starts = list(range(0, len(waveform) - samples + 1, hop))
    final = len(waveform) - samples
    if starts[-1] != final:
        starts.append(final)
    return [fixed_length(waveform[start:start + samples], samples) for start in starts]
