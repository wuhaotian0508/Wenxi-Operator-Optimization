"""``benchmark.py`` 使用的数据集解析和预加载样本结构。

这里的 ``Sample`` 仅用于性能测试：音频会在正式计时前读入内存，确保报告测量的是模型
推理而非磁盘 I/O。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .audio import SAMPLE_RATE, load_audio


@dataclass(frozen=True)
class Sample:
    """One benchmark row with paths, labels, and preprocessed waveforms.

    ``mix`` is the command mixture, ``wake`` is enrollment audio, ``keyword``
    conditions KCE, and ``reference`` is used only for report inspection.
    """

    row: int
    mix_path: Path
    wake_path: Path
    keyword: str
    reference: str
    mix: np.ndarray
    wake: np.ndarray

    @property
    def duration_s(self) -> float:
        return len(self.mix) / SAMPLE_RATE


def parse_ranges(values: list[str], row_count: int) -> list[int]:
    """Expand ordered ``START:COUNT`` ranges and remove duplicate row ids."""

    selected: list[int] = []
    seen: set[int] = set()
    for value in values:
        try:
            start_text, count_text = value.split(":", 1)
            start, count = int(start_text), int(count_text)
        except ValueError as error:
            raise ValueError(f"invalid range {value!r}; expected START:COUNT") from error
        if start < 0 or count < 1:
            raise ValueError(f"invalid range {value!r}; START >= 0 and COUNT >= 1")
        for row in range(start, min(start + count, row_count)):
            if row not in seen:
                selected.append(row)
                seen.add(row)
    return selected


def load_samples(
    dataset_root: Path,
    ranges: list[str],
    excluded_rows: set[int],
    max_samples: int,
    max_audio_seconds: float,
) -> list[Sample]:
    """Select manifest rows and preload bounded, normalized audio arrays."""

    manifest = dataset_root / "pos.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {manifest}")
    rows: list[dict[str, Any]] = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    indices = [
        row for row in parse_ranges(ranges, len(rows)) if row not in excluded_rows
    ]
    if max_samples > 0:
        indices = indices[:max_samples]

    samples: list[Sample] = []
    for row_index in indices:
        row = rows[row_index]
        mix_path = dataset_root / row["\u8bc6\u522b\u97f3\u9891"]
        wake_path = dataset_root / row["\u5524\u9192\u97f3\u9891"]
        samples.append(
            Sample(
                row=row_index,
                mix_path=mix_path,
                wake_path=wake_path,
                keyword=str(row["\u5524\u9192\u6587\u672c"]).strip(),
                reference=str(row.get("\u8bc6\u522b\u6587\u672c", "")),
                mix=load_audio(mix_path, max_audio_seconds),
                wake=load_audio(wake_path, max_audio_seconds),
            )
        )
    if not samples:
        raise RuntimeError("no samples selected")
    return samples
