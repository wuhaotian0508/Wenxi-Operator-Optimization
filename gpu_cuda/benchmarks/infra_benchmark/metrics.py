"""延迟、分位数、实时率（RTF）和吞吐量汇总工具。

输入延迟统一以毫秒表示，音频时长以秒表示；RTF 为总推理时间除以总音频时长，越小越好。
"""

from __future__ import annotations

import statistics
from typing import Any

import numpy as np


def percentile(values: list[float], q: float) -> float:
    """Return percentile ``q`` for a non-empty numeric sequence."""

    if not values:
        raise ValueError("cannot calculate a percentile of an empty sequence")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize(per_audio_ms: list[list[float]], durations_s: list[float]) -> dict[str, Any]:
    """Aggregate repeated per-audio milliseconds and duration-weighted RTF."""

    if not per_audio_ms or len(per_audio_ms) != len(durations_s):
        raise ValueError("timings and durations must be non-empty and have equal length")
    sample_means = [statistics.mean(values) for values in per_audio_ms]
    all_values = [value for values in per_audio_ms for value in values]
    total_mean_s = sum(sample_means) / 1000
    total_audio_s = sum(durations_s)
    return {
        "audio_count": len(per_audio_ms),
        "repeats_per_audio": len(per_audio_ms[0]),
        "mean_per_audio_ms": round(statistics.mean(sample_means), 3),
        "p50_ms": round(percentile(all_values, 50), 3),
        "p95_ms": round(percentile(all_values, 95), 3),
        "duration_weighted_rtf": round(total_mean_s / total_audio_s, 6),
        "audio_seconds_per_second": round(total_audio_s / total_mean_s, 3),
    }
