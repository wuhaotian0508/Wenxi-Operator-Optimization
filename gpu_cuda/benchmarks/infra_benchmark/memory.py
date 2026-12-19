"""进程 RSS 与整张 GPU 显存采样。

``nvidia-smi`` 读取的是物理 GPU 上所有进程的已用显存；PyTorch 分配器峰值由入口脚本
单独统计，两种数值不能混为同一口径。
"""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def gpu_used_mib(physical_gpu: int) -> int:
    """Read total used MiB on one physical GPU via ``nvidia-smi``."""

    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(physical_gpu),
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return int(output.strip())


def process_rss_mib(field: str = "VmRSS") -> float:
    """Read current RSS or high-water RSS from this process's proc status."""

    status = Path(f"/proc/{os.getpid()}/status").read_text(encoding="utf-8")
    for line in status.splitlines():
        if line.startswith(f"{field}:"):
            return round(int(line.split()[1]) / 1024, 1)
    raise RuntimeError(f"{field} is unavailable in /proc status")


@dataclass(frozen=True)
class MemorySnapshot:
    """A simultaneous-enough device memory and process RSS observation."""

    gpu_used_mib: int
    cpu_rss_mib: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "gpu_used_mib": self.gpu_used_mib,
            "cpu_rss_mib": self.cpu_rss_mib,
        }


def snapshot(physical_gpu: int) -> MemorySnapshot:
    return MemorySnapshot(gpu_used_mib(physical_gpu), process_rss_mib())


class MemoryMonitor:
    """Sample memory in a daemon thread and report peaks over a baseline."""

    def __init__(self, physical_gpu: int, interval_s: float = 0.1) -> None:
        self.physical_gpu = physical_gpu
        self.interval_s = interval_s
        self.samples: list[MemorySnapshot] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        try:
            self.samples.append(snapshot(self.physical_gpu))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self) -> "MemoryMonitor":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    def report(self, baseline: MemorySnapshot) -> dict[str, Any]:
        if not self.samples:
            return {"sampling_error": "no memory samples collected"}
        gpu_peak = max(item.gpu_used_mib for item in self.samples)
        return {
            "samples": len(self.samples),
            "gpu_used_mib_peak": gpu_peak,
            "gpu_increment_mib_peak": max(0, gpu_peak - baseline.gpu_used_mib),
            "cpu_rss_mib_peak": max(item.cpu_rss_mib for item in self.samples),
            "cpu_rss_mib_high_watermark": process_rss_mib("VmHWM"),
        }
