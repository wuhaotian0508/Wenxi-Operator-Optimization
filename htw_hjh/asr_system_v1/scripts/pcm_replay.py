"""Independent real-clock capture and PCM JSONL transport."""
import base64, json, os, queue, threading, time, uuid
from pathlib import Path
import numpy as np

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


def run_case(events, sink, case, *, result_timeout=150):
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
    deadline = origin + len(audio) / 16000 + result_timeout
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

