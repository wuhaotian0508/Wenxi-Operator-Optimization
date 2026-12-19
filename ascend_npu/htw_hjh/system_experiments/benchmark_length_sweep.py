#!/usr/bin/env python3
"""Small controlled length sweep against an already resident PCM service.

Every case ends through live VAD; no stop/flush or annotated endpoint is sent.
Repeat a trimmed intact utterance with 200 ms gaps to vary length without
changing speaker, enrollment, speaking rate, or the model quality settings.
"""
from __future__ import annotations

import argparse
import json
import shutil
import uuid
from pathlib import Path

import numpy as np

from benchmark_pcm_service import Events, ROOT, WORK, load_audio, run_case


def build_cases(repeats, vad):
    wake = load_audio(str(WORK / "examples/wake.wav"))
    command = load_audio(str(WORK / "examples/command.wav"))
    voiced = [i for i in range(0, len(command), 320)
              if np.sqrt(np.mean(command[i:i + 320] ** 2)) >= 0.012]
    if not voiced:
        raise ValueError("command has no voiced frames")
    phrase = command[max(0, voiced[0] - 640):min(len(command), voiced[-1] + 960)]
    for n in repeats:
        if n < 1:
            raise ValueError("repeat count must be positive")
        parts = [part for i in range(n)
                 for part in ([np.zeros(3200), phrase] if i else [phrase])]
        target = np.concatenate(parts)
        onset = 0.25 + len(wake) / 16000 + 1.0
        yield dict(
            name=f"phrase_x{n}", repeats=n,
            reference="打开客厅的空调" * n, wake_word="你好科慕", vad=vad,
            target_source_seconds=len(target) / 16000,
            command_end=onset + len(target) / 16000,
            audio=np.concatenate([np.zeros(4000), wake, np.zeros(16000),
                                  target, np.zeros(24000)]),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--service-directory", type=Path,
                    default=ROOT / "output/early_first_window")
    ap.add_argument("--output-directory", type=Path,
                    default=ROOT / "output/length_sweep")
    ap.add_argument("--repeats", default="1,2,4")
    ap.add_argument("--vad", choices=["energy", "webrtc"], default="energy")
    ap.add_argument("--scheduler-policy", default="eager_speculative", choices=["presence_first","nano_first","eager_speculative","resource_aware","stage_aware","stage_v2"])
    ap.add_argument("--max-npu-concurrency", type=int, default=2, choices=[1,2])
    ap.add_argument("--freeze-prefix-at-endpoint", action="store_true")
    ap.add_argument("--lstm-manifest", default=None)
    ap.add_argument("--mode", default="streaming", choices=["streaming","full"])
    ap.add_argument("--first-window-seconds", type=float, default=1.0)
    ap.add_argument("--endpoint-dae-prefetch", action="store_true")
    args = ap.parse_args()
    cases = list(build_cases([int(n) for n in args.repeats.split(",")], args.vad))
    directory = args.output_directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    state = json.loads((args.service_directory / "service.json").read_text())
    events = Events(state["events"], state["pid"])
    ready, _ = events.wait("READY", 30)
    config = dict(event="configure", request_id=uuid.uuid4().hex,
                  mode=args.mode, scheduler_policy=args.scheduler_policy,
                  max_npu_concurrency=args.max_npu_concurrency,
                  freeze_prefix_at_endpoint=args.freeze_prefix_at_endpoint, reuse_dae_cue=True,
                  presence_precompute=True, speculative_enrollment=True,
                  endpoint_dae_prefetch=args.endpoint_dae_prefetch,
                  stream_first_chunk_seconds=args.first_window_seconds)
    if args.lstm_manifest:
        config["lstm_manifest"] = args.lstm_manifest
    results = []
    with open(state["fifo"], "w", buffering=1) as sink:
        sink.write(json.dumps(config) + "\n")
        sink.flush()
        configured, _ = events.wait("configured", 180, request_id=config["request_id"])
        for case in cases:
            result = run_case(events, sink, case)
            value = result.get("result")
            if value:
                ep = value["endpoint_detection"]
                result["target_vad_span_seconds"] = ep["command_speech_end"] - ep["command_start"]
                result["endpoint_silence_seconds"] = ep["command_endpoint"] - ep["command_speech_end"]
                result["text_matches_reference"] = value["output"] == case["reference"]
                result["endpoint_source"] = "live_vad_no_stop_or_flush"
                # All input has arrived and source end was not used as a trigger.
                result["premature_endpoint"] = ep["command_endpoint"] < case["command_end"] - 0.1
            if value:
                for parent in (Path("/tmp"), Path("/dev/shm/tsasr-f210")):
                    for scratch in parent.glob("asr_online_*/" + result["session_id"]):
                        if scratch.is_dir():
                            shutil.copytree(scratch, directory / "audio" / case["name"], dirs_exist_ok=True)
            results.append(result)
            (directory / "results.json").write_text(json.dumps(
                dict(service=state, configuration=config, configured=configured,
                     ready=ready, methodology="controlled repeated utterance, one run per length",
                     results=results), ensure_ascii=False, indent=2) + "\n")
            print(json.dumps(dict(
                name=case["name"], source_seconds=case["target_source_seconds"],
                vad_span=result.get("target_vad_span_seconds"),
                endpoint_delay=result.get("detected_endpoint_to_result_seconds"),
                last_voice_delay=result.get("detected_last_voice_to_result_seconds"),
                output=value.get("output") if value else None,
                errors=result["errors"],
            ), ensure_ascii=False), flush=True)
            barrier = uuid.uuid4().hex
            sink.write(json.dumps(dict(event="status", request_id=barrier)) + "\n")
            sink.flush()
            events.wait("status", 30, request_id=barrier)
            trace = args.service_directory / "service.trace.json"
            if trace.exists():
                (directory / (case["name"] + ".trace.json")).write_text(trace.read_text())
            if not value or result["errors"] or result.get("premature_endpoint"):
                raise RuntimeError("invalid length case; inspect recorded result before continuing")


if __name__ == "__main__":
    main()
