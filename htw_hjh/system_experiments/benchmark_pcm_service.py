#!/usr/bin/env python3
"""Duplex READY-aware PCM benchmark with independent 20ms capture clock.

The deployed JSONL service stays resident behind a FIFO after the test.
Capture and transport have separate bounded queues: backpressure is measured,
never converted into a slower simulated microphone clock.
"""

from __future__ import annotations
import argparse, base64, io, json, math, os, queue, subprocess, threading, time, zipfile, uuid
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent


def load_audio(source):
    audio, rate = sf.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != 16000:
        from scipy.signal import resample_poly

        divisor = math.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor)
    return audio


def launch(directory, policy, concurrency, mode, *, nano_optimized=False, warmup=True):
    directory.mkdir(parents=True, exist_ok=True)
    state = directory / "service.json"
    if state.exists():
        previous = json.loads(state.read_text())
        try:
            os.kill(previous["pid"], 0)
        except ProcessLookupError:
            pass
        else:
            return previous
    fifo = directory / "input.fifo"
    if not fifo.exists():
        os.mkfifo(fifo, 0o600)
    fd = os.open(fifo, os.O_RDWR)
    command = [
        str(ROOT / "stream_server.sh"),
        "--device",
        "npu:0",
        "--mode",
        mode,
        "--nano-prepack",
        "--nano-beam-backend",
        "shared",
        "--scheduler-policy",
        policy,
        "--max-npu-concurrency",
        str(concurrency),
        "--trace-output",
        str(directory / "service.trace.json"),
    ]
    if nano_optimized:
        command.extend(["--nano-encoder-prepack", "--nano-pack-projections",
                        "--nano-joint-rope", "--nano-grouped-attention"])
    if not warmup:
        command.append("--no-warmup")
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PYTHONUNBUFFERED="1",
    )
    try:
        with (directory / "events.jsonl").open("w") as output, (
            directory / "model.log"
        ).open("w") as error:
            child = subprocess.Popen(
                command,
                stdin=fd,
                stdout=output,
                stderr=error,
                env=env,
                start_new_session=True,
                cwd=ROOT,
            )
    finally:
        os.close(fd)
    data = dict(
        pid=child.pid,
        command=command,
        fifo=str(fifo),
        events=str(directory / "events.jsonl"),
        started_wall=time.time(),
    )
    state.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    return data


class Events:
    def __init__(self, path, pid):
        self.file = Path(path).open()
        self.pid = pid
        self.partial = ""

    def read(self, timeout=0):
        deadline = time.perf_counter() + timeout
        while True:
            line = self.file.readline()
            if line:
                self.partial += line
                if not self.partial.endswith("\n"):
                    continue
                complete, self.partial = self.partial, ""
                start = complete.find("{")
                if start < 0:
                    continue
                try:
                    return json.loads(complete[start:]), time.perf_counter()
                except json.JSONDecodeError:
                    continue
            try:
                os.kill(self.pid, 0)
            except ProcessLookupError:
                raise RuntimeError("stream service exited; inspect model.log")
            if time.perf_counter() >= deadline:
                return None
            time.sleep(0.005)

    def wait(self, name, timeout, request_id=None):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            value = self.read(min(0.1, deadline - time.perf_counter()))
            if (
                value
                and request_id is not None
                and value[0].get("request_id") != request_id
            ):
                continue
            if value and value[0].get("event") == "error":
                raise RuntimeError(value[0]["error"])
            if value and value[0].get("event") == name:
                return value
        raise TimeoutError(f"timed out waiting for {name}")


def run_case(events, sink, case):
    def send(value):
        sink.write(json.dumps(value, ensure_ascii=False) + "\n")
        sink.flush()

    # Wait for started: old response lines cannot be mistaken for this request.
    request_id = uuid.uuid4().hex
    send(
        dict(
            event="start",
            request_id=request_id,
            wake_word=case["wake_word"],
            vad=case["vad"],
        )
    )
    started, _ = events.wait("started", 60, request_id=request_id)
    session_id = started["session_id"]
    audio = case["audio"]
    transport = queue.Queue(maxsize=1000)
    sent = []
    capture = []
    errors = []
    max_backlog = [0]
    origin = time.perf_counter()
    stop = threading.Event()
    status_requested = False

    def writer():
        try:
            while True:
                item = transport.get()
                if item is None:
                    break
                offset, pcm, captured = item
                send(
                    dict(
                        event="audio",
                        session_id=session_id,
                        timestamp=offset / 16000,
                        pcm16_base64=base64.b64encode(pcm).decode("ascii"),
                    )
                )
                sent.append(time.perf_counter() - captured)
        except BaseException as exc:
            errors.append(str(exc))
        finally:
            stop.set()

    def microphone():
        try:
            for offset in range(0, len(audio), 320):
                end = min(offset + 320, len(audio))
                deadline = origin + end / 16000
                time.sleep(max(0, deadline - time.perf_counter()))
                now = time.perf_counter()
                capture.append(max(0, now - deadline))
                value = audio[offset:end]
                # Keep the source duration explicit; only the final frame may be padded.
                if len(value) < 320:
                    value = np.pad(value, (0, 320 - len(value)))
                pcm = (np.clip(value, -1, 1) * 32767).astype("<i2").tobytes()
                transport.put_nowait((offset, pcm, now))
                max_backlog[0] = max(max_backlog[0], transport.qsize())
        except BaseException as exc:
            errors.append(str(exc))
        finally:
            transport.put(None)

    tx = threading.Thread(target=writer, name="pcm_transport", daemon=True)
    rx = threading.Thread(target=microphone, name="microphone_clock", daemon=True)
    tx.start()
    rx.start()
    observed = []
    result = None
    received = None
    deadline = origin + len(audio) / 16000 + 150
    while time.perf_counter() < deadline:
        value = events.read(0.02)
        if value:
            event, when = value
            if (
                event.get("session_id") != session_id
                and event.get("request_id") != request_id
            ):
                continue
            observed.append(event)
            if event.get("event") == "error":
                errors.append(event.get("error"))
                break
            if event.get("event") == "status" and event.get("state") in (
                "wake",
                "command",
                "failed",
                "idle",
            ):
                break
            if event.get("event") == "result":
                result = event["result"]
                received = when
                break
        if (
            stop.is_set()
            and not any(e.get("event") == "wake_detected" for e in observed)
            and time.perf_counter() > origin + len(audio) / 16000 + 3
            and not status_requested
        ):
            send(dict(event="status", request_id=request_id))
            status_requested = True
    rx.join()
    tx.join(timeout=30)
    if tx.is_alive():
        raise TimeoutError("PCM transport stalled")
    data = {k: v for k, v in case.items() if k != "audio"}
    data.update(
        events=observed,
        session_id=session_id,
        request_id=request_id,
        result=result,
        errors=errors,
        source_seconds=len(audio) / 16000,
        capture_max_lateness_seconds=max(capture, default=0),
        capture_p95_lateness_seconds=float(np.percentile(capture, 95))
        if capture
        else None,
        max_transport_backlog_frames=max_backlog[0],
        max_transport_lag_seconds=max(sent, default=0),
        source_command_end_to_result_seconds=received - (origin + case["command_end"])
        if result
        else None,
        wake_verified=any(e.get("event") == "wake_detected" for e in observed),
        actual_vad=started.get("vad"),
    )
    if result:
        ep = result["endpoint_detection"]
        data["detected_last_voice_to_result_seconds"] = received - (
            origin + ep["command_speech_end"]
        )
        data["detected_endpoint_to_result_seconds"] = received - (
            origin + ep["command_endpoint"]
        )
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--directory", type=Path, default=ROOT / "output/live_stream")
    ap.add_argument("--start-service", action="store_true")
    ap.add_argument("--parallel-profile", action="store_true")
    ap.add_argument("--stream-first-chunk-seconds", type=float, default=None)
    ap.add_argument("--scheduler-policy", default="presence_first")
    ap.add_argument("--max-npu-concurrency", type=int, default=1)
    ap.add_argument("--mode", choices=["full", "streaming"], default="streaming")
    ap.add_argument("--presence-precompute", action="store_true")
    ap.add_argument("--speculative-enrollment", action="store_true")
    ap.add_argument("--endpoint-dae-prefetch", action="store_true")
    ap.add_argument("--output-name", default="benchmark.json")
    ap.add_argument("--reuse-dae-cue", action="store_true")
    ap.add_argument("--lstm-manifest", type=Path)
    ap.add_argument("--long-demo", action="store_true")
    ap.add_argument("--demo-repeats", type=int, default=2)
    ap.add_argument("--dataset-ids", default="0,2,8")
    ap.add_argument("--vad", choices=["webrtc", "energy"], default="webrtc")
    args = ap.parse_args()
    if args.parallel_profile:
        args.scheduler_policy = "eager_speculative"
        args.max_npu_concurrency = 2
        args.mode = "streaming"
        if args.stream_first_chunk_seconds is None:
            args.stream_first_chunk_seconds = 1.0
        args.speculative_enrollment = True
        args.endpoint_dae_prefetch = False
        args.presence_precompute = True
        args.reuse_dae_cue = True
    directory = args.directory.resolve()
    state = (
        launch(directory, args.scheduler_policy, args.max_npu_concurrency, args.mode)
        if args.start_service
        else json.loads((directory / "service.json").read_text())
    )
    events = Events(state["events"], state["pid"])
    ready, _ = events.wait("READY", 1200)
    print("READY", json.dumps(ready, ensure_ascii=False), flush=True)
    wake = load_audio(str(WORK / "examples/wake.wav"))
    command = load_audio(str(WORK / "examples/command.wav"))
    cases = []

    def case(name, a, b, word, label):
        joined = np.concatenate(
            [np.zeros(4000), a, np.zeros(16000), b, np.zeros(24000)]
        )
        return dict(
            name=name,
            audio=joined,
            wake_word=word,
            reference=label,
            command_end=0.25 + len(a) / 16000 + 1 + len(b) / 16000,
            vad=args.vad,
        )

    for i in range(args.demo_repeats):
        cases.append(case(f"demo_{i}", wake, command, "你好科慕", "打开客厅的空调"))
    if args.long_demo:
        voiced = [
            offset
            for offset in range(0, len(command), 320)
            if np.sqrt(np.mean(command[offset : offset + 320] ** 2)) >= 0.012
        ]
        if not voiced:
            raise ValueError("demo command has no voiced frames")
        trimmed = command[max(0, voiced[0] - 640) : min(len(command), voiced[-1] + 960)]
        # Trim the original file's long trailing silence, otherwise VAD ends
        # after phrase one and a superficially fast long-command result is invalid.
        cases.append(
            case(
                "demo_long_continuous",
                wake,
                np.concatenate([trimmed, np.zeros(3200), trimmed]),
                "你好科慕",
                "打开客厅的空调打开客厅的空调",
            )
        )
    ids = set(map(int, args.dataset_ids.split(","))) if args.dataset_ids else set()
    with zipfile.ZipFile(ROOT / "datasetA.zip") as z:
        for row in map(json.loads, z.read("datasetA/pos.jsonl").decode().splitlines()):
            if int(row["id"]) in ids:
                cases.append(
                    case(
                        "datasetA_pos_" + str(row["id"]),
                        load_audio(io.BytesIO(z.read("datasetA/" + row["唤醒音频"]))),
                        load_audio(io.BytesIO(z.read("datasetA/" + row["识别音频"]))),
                        row["唤醒文本"],
                        row["识别文本"],
                    )
                )
    results = []
    with open(state["fifo"], "w", buffering=1) as sink:
        config = dict(
            event="configure",
            request_id=uuid.uuid4().hex,
            mode=args.mode,
            scheduler_policy=args.scheduler_policy,
            max_npu_concurrency=args.max_npu_concurrency,
            reuse_dae_cue=args.reuse_dae_cue,
            presence_precompute=args.presence_precompute,
            speculative_enrollment=args.speculative_enrollment,
            endpoint_dae_prefetch=args.endpoint_dae_prefetch,
        )
        if args.stream_first_chunk_seconds is not None:
            config["stream_first_chunk_seconds"] = args.stream_first_chunk_seconds
        if args.lstm_manifest:
            config["lstm_manifest"] = str(args.lstm_manifest.resolve())
        sink.write(json.dumps(config) + "\n")
        sink.flush()
        events.wait("configured", 180, request_id=config["request_id"])
        for item in cases:
            result = run_case(events, sink, item)
            results.append(result)
            (directory / args.output_name).write_text(
                json.dumps(
                    dict(
                        service=state,
                        ready=ready,
                        configuration=config,
                        results=results,
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            brief = {k: v for k, v in result.items() if k not in ("events", "result")}
            brief["output"] = result["result"]["output"] if result["result"] else None
            print("CASE", json.dumps(brief, ensure_ascii=False), flush=True)
    with open(state["fifo"], "w", buffering=1) as sink:
        barrier = uuid.uuid4().hex
        sink.write(json.dumps(dict(event="status", request_id=barrier)) + "\n")
        sink.flush()
        events.wait("status", 30, request_id=barrier)
    trace = directory / "service.trace.json"
    if trace.exists():
        (directory / (Path(args.output_name).stem + ".trace.json")).write_text(
            trace.read_text()
        )
    print("Service remains resident at PID", state["pid"], flush=True)


if __name__ == "__main__":
    main()
