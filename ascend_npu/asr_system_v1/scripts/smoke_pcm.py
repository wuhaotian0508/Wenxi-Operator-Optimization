#!/usr/bin/env python3
"""Validate the v1 launch path with the fixed real-clock PCM suite."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import uuid

import numpy as np
import soundfile as sf
from pcm_replay import Events, run_case

ROOT = Path(__file__).resolve().parents[1]


def load_case(suite, fixture):
    for asset in fixture["assets"].values():
        path = ROOT / asset["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != asset["file_sha256"]:
            raise ValueError("Fixed PCM changed: " + str(path))
    wake, wr = sf.read(ROOT / fixture["wake_mix"], dtype="int16")
    raw, rr = sf.read(ROOT / fixture["raw"], dtype="int16")
    if wr != 16000 or rr != 16000 or wake.ndim != 1 or raw.ndim != 1:
        raise ValueError("Expected 16 kHz mono PCM")
    pcm = np.concatenate([np.zeros(4000, dtype="int16"), wake,
                          np.zeros(16000, dtype="int16"), raw, np.zeros(24000, dtype="int16")])
    scaled = pcm.astype("float64") / 32767
    audio = np.nextafter(scaled, np.where(scaled < 0, -np.inf, np.inf))
    if not np.array_equal((np.clip(audio, -1, 1) * 32767).astype("<i2"), pcm):
        raise ValueError("PCM transport round trip changed")
    return dict(fixture=fixture, name=fixture["name"], audio=audio, vad="energy",
                wake_word=suite["wake_word"], command_end=1.25 + (len(wake) + len(raw)) / 16000)


def compare(row, scratch, *, parallel_tail):
    fixture, result = row["fixture"], row["result"]
    if not row["wake_verified"] or row["errors"] or result is None:
        raise AssertionError("Request did not complete: " + str(row["errors"]))
    if result["speculative_asr"] != parallel_tail:
        raise AssertionError("The service used a different tail schedule")
    session, = Path(scratch).glob("asr_online_*/" + row["session_id"])
    prefetch = result["endpoint_dae_prefetch"]
    b_name = ("stream/stream_command_B.wav" if result["streamed_dae"]
              else prefetch["b_filename"] if prefetch["used"] else "command_B_listen.wav")
    names = {"a": "enroll_A_listen.wav", "b": b_name}
    pcm = {}
    for label, name in names.items():
        arr, rate = sf.read(session / name, dtype="int16")
        pcm[label] = dict(samples=len(arr), rate=rate,
                          sha256=hashlib.sha256(arr.astype("<i2").tobytes()).hexdigest())
    tokens = result.get("benchmark_nano_quality", {}).get("raw_token_ids")
    if (result["output"] != fixture["expected_output"] or result["accepted"] != fixture["expected_accept"]
            or pcm != fixture["expected_pcm"]
            or (result["nano_num_beams"] == 4 and tokens != fixture["expected_raw_token_ids"])
            or (result["accepted"] and not tokens)):
        raise AssertionError("Waveform, tokens or decision differ from the validated system")
    c0 = result["nano_optimizations"]["fsmn_c0"]["statistics"]
    return dict(case=row["name"], session_id=row["session_id"], output=result["output"], pcm=pcm,
                raw_token_ids=tokens, c0=c0, beams=result["nano_num_beams"],
                matches_beam4_tokens=tokens == fixture["expected_raw_token_ids"],
                endpoint_to_result_seconds=row["detected_endpoint_to_result_seconds"],
                target_end_to_result_seconds=row["source_command_end_to_result_seconds"],
                presence_scope=result.get("presence_scope", "full_command"),
                presence_input_samples=result.get("presence_input_samples"),
                presence_schedule=result["presence_schedule"],
                presence_probability=result["presence_probability"],
                endpoint_dae_prefetch=result["endpoint_dae_prefetch"],
                endpoint_detection=result["endpoint_detection"],
                timing_valid=row["capture_max_lateness_seconds"] <= .1 and row["max_transport_backlog_frames"] <= 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=("short", "middle", "long", "negative"),
                        default=["short", "middle", "long", "negative"])
    parser.add_argument("--repeat", type=int, default=1, help="Measured rounds after one warmup")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--serial-tail", action="store_true", help="Use the default Presence-first serial tail")
    schedule.add_argument("--parallel-tail", action="store_true", help="Allow Presence and Nano to overlap")
    parser.add_argument("--early-dae", action=argparse.BooleanOptionalAction,
                        help="Override the launch preset for short-command DAE prefetch")
    parser.add_argument("--first-window-presence", action=argparse.BooleanOptionalAction,
                        help="Override first-separated-window Presence")
    parser.add_argument("--beams", type=int, choices=(1, 4), help="Override preset beam count")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    out = args.output.resolve()
    out.mkdir(parents=True)
    suite = json.loads((ROOT / "benchmarks/component_baseline_v1/manifest.json").read_text())
    cases = [load_case(suite, fixture) for fixture in suite["cases"] if fixture["name"] in args.cases]
    command = [str(ROOT / "run_system_optimized.sh"), "--device", "npu:0", "--no-warmup",
               "--trace-output", str(out / "service.trace.json")]
    if args.beams is not None:
        command.extend(["--beams", str(args.beams)])
    if args.early_dae is not None:
        command.append("--endpoint-dae-prefetch" if args.early_dae else "--no-endpoint-dae-prefetch")
    report = dict(status="starting", command=command, warmup=None, rows=[], invalid=[],
                  tail_schedule="parallel" if args.parallel_tail else "serial")
    def save():
        path = out / "results.tmp"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        path.replace(out / "results.json")
    save()
    with open("/tmp/f210_npu_benchmark.lock", "a+") as lock, tempfile.TemporaryDirectory(prefix="v1pcm_", dir="/tmp") as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fifo = out / "input.fifo"
        os.mkfifo(fifo, 0o600)
        fd = os.open(fifo, os.O_RDWR)
        env = {k:v for k,v in os.environ.items() if not k.startswith("TSASR_") and k not in
               ("ASCEND_CUSTOM_OPP_PATH", "ASCEND_LAUNCH_BLOCKING", "PYTHONPATH")}
        env.update(TMPDIR=scratch, TSASR_SCRATCH_DIR=scratch, PYTHONUNBUFFERED="1")
        if args.parallel_tail:
            env["TSASR_SERIAL_PRESENCE_NANO"] = "0"
        if args.first_window_presence is not None:
            env["TSASR_FIRST_WINDOW_PRESENCE"] = "1" if args.first_window_presence else "0"
        with (out / "events.jsonl").open("w") as stdout, (out / "model.log").open("w") as stderr:
            service = subprocess.Popen(command, cwd=ROOT, env=env, stdin=fd, stdout=stdout,
                                       stderr=stderr, start_new_session=True)
        os.close(fd)
        try:
            events = Events(out / "events.jsonl", service.pid)
            report.update(ready=events.wait("READY", 480)[0], status="running", pid=service.pid)
            save()
            with fifo.open("w", buffering=1) as sink:
                def replay(case):
                    rid = uuid.uuid4().hex
                    sink.write(json.dumps(dict(event="diagnostic", kind="smoke", request_id=rid)) + "\n")
                    events.wait("diagnostic_result", 120, request_id=rid)
                    row = run_case(events, sink, case, result_timeout=330)
                    try:
                        return compare(row, scratch, parallel_tail=args.parallel_tail)
                    except BaseException:
                        report["failed_attempt"] = row
                        raise
                warmup = replay(cases[0])
                if warmup["c0"]["calls_total"] != 70 or warmup["c0"]["fallback_calls_total"]:
                    raise AssertionError("Expected exact C0 dispatch")
                report["warmup"] = warmup
                save()
                print("WARMUP", warmup["case"], warmup["endpoint_to_result_seconds"], flush=True)
                prev = warmup["c0"]["calls_total"]
                for attempt in range(1, args.repeat + 1):
                    for case in cases:
                        for _ in range(3):
                            row = replay(case)
                            row["round"] = attempt
                            row["c0_calls"] = row["c0"]["calls_total"] - prev
                            prev = row["c0"]["calls_total"]
                            if row["c0_calls"] not in ({0, 70} if case["name"] == "negative" else {70}) or row["c0"]["fallback_calls_total"]:
                                raise AssertionError("Unexpected C0 execution counts")
                            report["rows" if row["timing_valid"] else "invalid"].append(row)
                            save()
                            print("VALID" if row["timing_valid"] else "RETRY", row["case"],
                                  round(row["endpoint_to_result_seconds"], 3), row["output"], flush=True)
                            if row["timing_valid"]:
                                break
                        else:
                            raise AssertionError("PCM clock or transport repeatedly exceeded limits")
                sink.write('{"event":"shutdown"}\n')
            if service.wait(timeout=45):
                raise RuntimeError("Service did not exit cleanly")
            report["status"] = "complete"
        except BaseException as error:
            report.update(status="failed", error=repr(error))
            raise
        finally:
            save()
            if service.poll() is None:
                os.killpg(service.pid, signal.SIGTERM)
                service.wait(timeout=20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
