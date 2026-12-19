"""推理和基准测试共用的音频预处理。

所有调用方均从这里得到连续内存的单声道 ``float32``、16 kHz 波形。最大时长用于限制
计算量和内存；RMS 归一化目标为 0.1，峰值限制为 0.95，防止后续特征提取出现削波。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


SAMPLE_RATE = 16000


def load_audio(path: Path, max_seconds: float, normalize: bool = True) -> np.ndarray:
    """读取一个文件，混为单声道、重采样、截断，并按需归一化。"""

    waveform, sample_rate = sf.read(str(path), dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        output_size = round(len(waveform) * SAMPLE_RATE / sample_rate)
        waveform = np.interp(
            np.linspace(0, len(waveform) - 1, output_size),
            np.arange(len(waveform)),
            waveform,
        )
    waveform = np.ascontiguousarray(
        waveform[: round(max_seconds * SAMPLE_RATE)], dtype=np.float32
    )
    if waveform.size == 0:
        raise ValueError(f"empty audio: {path}")
    if normalize:
        rms = float(np.sqrt(np.mean(waveform**2))) + 1e-10
        waveform *= 0.1 / rms
        peak = float(np.max(np.abs(waveform)))
        if peak > 0.95:
            waveform *= 0.95 / peak
    return waveform
