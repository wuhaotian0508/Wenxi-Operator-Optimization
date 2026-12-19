#!/usr/bin/env python3
"""Compare serial and batched CLAP/ReDimNet candidate scoring."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
import torch

from infra_benchmark.rejection import ClapIPAValidator, ReDimNetSpeakerVerifier


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--keyword-ipa",
        default="ni3 hao3 ke1 mu4",
        help="fixed phone input; source batching does not depend on per-row G2P",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/rejection-source-batching.json",
    )
    args = parser.parse_args()
    if args.samples < 1 or args.warmups < 0 or args.repeats < 1:
        parser.error("samples/repeats must be positive and warmups must be non-negative")
    return args


def read_audio(path: Path) -> np.ndarray:
    waveform, sample_rate = sf.read(path, dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != 16000:
        raise ValueError(f"expected 16 kHz audio, got {sample_rate}: {path}")
    return np.ascontiguousarray(waveform)


def load_rows(
    dataset_root: Path, limit: int, keyword_ipa: str
) -> list[dict[str, Any]]:
    rows = []
    for split in ("pos", "neg"):
        manifest = dataset_root / f"{split}.jsonl"
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows.append(
                {
                    "id": row.get("id"),
                    "keyword_ipa": keyword_ipa,
                    "wake": read_audio(dataset_root / str(row["唤醒音频"])),
                    "cmd": read_audio(dataset_root / str(row["识别音频"])),
                }
            )
            if len(rows) == limit:
                return rows
    return rows


def candidate_pair(waveform: np.ndarray) -> list[np.ndarray]:
    """Create two equal-length deterministic candidates for model-level A/B."""

    return [waveform, np.roll(waveform, 1)]


def timed(device: torch.device, call: Callable[[], list[float]]) -> tuple[float, list[float]]:
    torch.cuda.synchronize(device)
    started = time.perf_counter_ns()
    output = call()
    torch.cuda.synchronize(device)
    return (time.perf_counter_ns() - started) / 1_000_000, output


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires CUDA")
    torch.cuda.set_device(device)
    rows = load_rows(args.dataset_root, args.samples, args.keyword_ipa)
    clap = ClapIPAValidator(
        ROOT / "model/clap_ipa",
        ROOT / "src/clap_ipa",
        device,
        speech_checkpoint=ROOT / "model/clap_ipa/speech_step_003000.pt",
    )
    redimnet = ReDimNetSpeakerVerifier(
        ROOT / "src",
        ROOT / "model/redimnet/b6-vb2+vox2+cnc2_v0-lm.pt",
        device,
        0.48,
    )

    first = rows[0]
    for _ in range(args.warmups):
        wake = candidate_pair(first["wake"])
        cmd = candidate_pair(first["cmd"])
        for batched in (False, True):
            clap.score_sources(wake, first["keyword_ipa"], batch_sources=batched)
            redimnet.score_sources(wake[0], cmd, batch_sources=batched)
    torch.cuda.synchronize(device)
    timings = {"serial": {"clap": [], "redimnet": []}, "batched": {"clap": [], "redimnet": []}}
    memory_deltas = {
        "serial": {"clap": [], "redimnet": []},
        "batched": {"clap": [], "redimnet": []},
    }
    score_diffs = {"clap": [], "redimnet": []}
    selection_matches = {"clap": 0, "redimnet": 0}
    comparisons = 0
    for row_index, row in enumerate(rows):
        wake = candidate_pair(row["wake"])
        cmd = candidate_pair(row["cmd"])
        for repeat in range(args.repeats):
            outputs: dict[str, dict[str, list[float]]] = {}
            order = (False, True) if (row_index + repeat) % 2 == 0 else (True, False)
            for batched in order:
                label = "batched" if batched else "serial"
                torch.cuda.reset_peak_memory_stats(device)
                allocated = torch.cuda.memory_allocated(device)
                clap_ms, clap_scores = timed(
                    device,
                    lambda batched=batched: clap.score_sources(
                        wake, row["keyword_ipa"], batch_sources=batched
                    ),
                )
                memory_deltas[label]["clap"].append(
                    (torch.cuda.max_memory_allocated(device) - allocated) / 1024**2
                )
                torch.cuda.reset_peak_memory_stats(device)
                allocated = torch.cuda.memory_allocated(device)
                redimnet_ms, redimnet_scores = timed(
                    device,
                    lambda batched=batched: redimnet.score_sources(
                        wake[0], cmd, batch_sources=batched
                    ),
                )
                memory_deltas[label]["redimnet"].append(
                    (torch.cuda.max_memory_allocated(device) - allocated) / 1024**2
                )
                timings[label]["clap"].append(clap_ms)
                timings[label]["redimnet"].append(redimnet_ms)
                outputs[label] = {"clap": clap_scores, "redimnet": redimnet_scores}
            for stage in ("clap", "redimnet"):
                serial = np.asarray(outputs["serial"][stage])
                batched = np.asarray(outputs["batched"][stage])
                score_diffs[stage].append(float(np.max(np.abs(serial - batched))))
                selection_matches[stage] += int(np.argmax(serial) == np.argmax(batched))
            comparisons += 1

    summary: dict[str, Any] = {
        "samples": len(rows),
        "repeats": args.repeats,
        "comparisons": comparisons,
        "timing_ms": {},
        "activation_peak_increment_mib": {},
        "numerics": {},
        "resident_allocated_mib": torch.cuda.memory_allocated(device) / 1024**2,
    }
    for stage in ("clap", "redimnet"):
        serial_p50 = statistics.median(timings["serial"][stage])
        batched_p50 = statistics.median(timings["batched"][stage])
        summary["timing_ms"][stage] = {
            "serial_p50": serial_p50,
            "batched_p50": batched_p50,
            "speedup": serial_p50 / batched_p50,
        }
        summary["activation_peak_increment_mib"][stage] = {
            label: max(memory_deltas[label][stage]) for label in ("serial", "batched")
        }
        summary["numerics"][stage] = {
            "max_abs_score_diff": max(score_diffs[stage]),
            "selection_matches": selection_matches[stage],
            "selection_match_rate": selection_matches[stage] / comparisons,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
