#!/usr/bin/env python3
"""Connect the board microphone and OLED to the official v1 PCM server."""
import argparse
import base64
import fcntl
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pcm_replay import Events, run_case
from smoke_pcm import load_case
from voice_assistant.capture import AlsaCapture, resolve_audio_device
from voice_assistant.display import OledDisplay, ConsoleDisplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-device", default="usb")
    parser.add_argument("--display", choices=("oled", "console"), default="oled")
    parser.add_argument("--wake-word", default="你好科慕")
    parser.add_argument("--check-fixed", action="store_true")
    parser.add_argument("--result-seconds", type=float, default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = ROOT / "output/live"
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "service.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (output / "service.pid").write_text(str(os.getpid()) + "\n")
    display = OledDisplay() if args.display == "oled" else ConsoleDisplay()
    capture = service = None

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def show(text):
        display.show(text)
        print(json.dumps(dict(event="display", text=text), ensure_ascii=False), flush=True)

    try:
        show("模型加载中")
        with (output / "events.jsonl").open("w") as stdout, (output / "model.log").open("w") as stderr:
            service = subprocess.Popen(
                [str(ROOT / "run_system_optimized.sh"), "--device", "npu:0",
                 "--trace-output", str(output / "service.trace.json")],
                stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, text=True,
                bufsize=1, start_new_session=True,
            )
        events = Events(output / "events.jsonl", service.pid)

        def send(value):
            service.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
            service.stdin.flush()

        events.wait("READY", 600)
        print("MODEL READY", flush=True)
        if args.check_fixed:
            suite = json.loads((ROOT / "benchmarks/component_baseline_v1/manifest.json").read_text())
            for name in ("short", "negative"):
                fixture = next(c for c in suite["cases"] if c["name"] == name)
                show("自检 " + name)
                send(dict(event="diagnostic", kind="smoke", request_id=name))
                events.wait("diagnostic_result", 120, request_id=name)
                row = run_case(events, service.stdin, load_case(suite, fixture), result_timeout=330)
                result = row["result"]
                if row["errors"] or result is None:
                    raise RuntimeError("Fixed PCM failed: " + str(row["errors"]))
                if (result["output"] != fixture["expected_output"]
                        or result["accepted"] != fixture["expected_accept"]
                        or (result["nano_num_beams"] == 4 and
                            result.get("benchmark_nano_quality", {}).get("raw_token_ids") != fixture["expected_raw_token_ids"])
                        or (result["accepted"] and not result.get("benchmark_nano_quality", {}).get("raw_token_ids"))
                        or result["speculative_asr"]):
                    raise AssertionError("Live entry quality or schedule differs")
                print(json.dumps(dict(event="fixed_check_passed", case=name,
                                      seconds=row["detected_endpoint_to_result_seconds"],
                                      output=result["output"]), ensure_ascii=False), flush=True)
                show(result["output"])
                time.sleep(.5)

        def connect():
            while True:
                device = resolve_audio_device(args.audio_device)
                if device:
                    stream = AlsaCapture(device)
                    try:
                        stream.get(timeout=4)
                        return stream, device
                    except BaseException:
                        stream.close()
                        raise
                show("请连接 USB 麦克风")
                time.sleep(1)

        def start_session():
            send(dict(event="start", wake_word=args.wake_word, vad="webrtc"))
            started, _ = events.wait("started", 60)
            while True:
                try:
                    capture.frames.get_nowait()
                except queue.Empty:
                    break
            show("请说 " + args.wake_word)
            return started["session_id"]

        capture, device = connect()
        print(json.dumps(dict(event="microphone_connected", device=device,
                              source_rate=48000, model_rate=16000)), flush=True)
        session = start_session()
        samples = 0
        reset_at = None
        last_status = last_meter = time.monotonic()
        peak = 0.
        while True:
            now = time.monotonic()
            if hasattr(display, "tick"):
                display.tick(now)
            while value := events.read():
                event, _ = value
                if event.get("event") == "error":
                    raise RuntimeError(event["error"])
                if event.get("session_id") not in (None, session):
                    continue
                kind = event.get("event")
                if kind == "wake_detected":
                    show("已唤醒，请说指令")
                elif kind == "status" and event.get("state") == "processing" and reset_at is None:
                    if getattr(display, "pending", "") != "识别中":
                        show("识别中")
                elif kind == "result":
                    result = event["result"]
                    show(result["output"])
                    (output / "last_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
                    reset_at = time.monotonic() + args.result_seconds

            if reset_at is not None and now >= reset_at:
                session = start_session()
                samples = 0
                reset_at = None
            try:
                pcm, _ = capture.get(timeout=.03)
            except queue.Empty:
                continue
            except RuntimeError:
                capture.close()
                show("麦克风重连中")
                capture, device = connect()
                session = start_session()
                samples = 0
                reset_at = None
                continue
            import numpy as np
            level = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
            peak = max(peak, float(np.sqrt(np.mean(level * level))))
            if reset_at is None:
                send(dict(event="audio", session_id=session, timestamp=samples / 16000,
                          pcm16_base64=base64.b64encode(pcm).decode("ascii")))
                samples += len(pcm) // 2
                if now - last_status >= .5:
                    send(dict(event="status"))
                    last_status = now
            if now - last_meter >= 2:
                (output / "status.json").write_text(json.dumps(dict(
                    pid=os.getpid(), time=time.time(), microphone=device,
                    peak_rms=peak, queued_frames=capture.frames.qsize(),
                    session_id=session, displaying=getattr(display, "pending", ""),
                ), ensure_ascii=False, indent=2))
                peak = 0.
                last_meter = now
    finally:
        if capture is not None:
            capture.close()
        if service is not None:
            if service.poll() is None:
                service.terminate()
                try:
                    service.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(service.pid, signal.SIGKILL)
                    service.wait()
            service.stdin.close()
        display.close()
        (output / "service.pid").unlink(missing_ok=True)
        lock.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
