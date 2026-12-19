#!/usr/bin/env python3
"""Long-lived JSONL server for real PCM streaming input."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import threading
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from pipeline import OnlineF210Pipeline  # noqa: E402
from stream_protocol import PcmStreamSession, decode_pcm_request  # noqa: E402
from nano_options import add_nano_options, apply_nano_options  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", default=str(WORKSPACE / "model"))
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--mode", choices=("streaming", "full"), default="streaming")
    ap.add_argument("--beams", type=int, choices=(1, 4), default=4)
    ap.add_argument(
        "--scheduler-policy",
        choices=("serial", "presence_first", "eager_speculative", "resource_aware", "nano_first", "stage_aware", "stage_v2"),
        default="stage_v2",
    )
    ap.add_argument("--max-npu-concurrency", type=int, choices=(1, 2), default=2)
    ap.add_argument("--speculative-asr", action="store_true")
    ap.add_argument(
        "--parallel-profile",
        action="store_true",
        help="integrated DAG profile: verified cue, streamed DAE, prefix cache, gated eager ASR",
    )
    ap.add_argument("--trace-output", default=None)
    ap.add_argument("--stream-chunk-seconds", type=float, default=3.0)
    ap.add_argument("--stream-first-chunk-seconds", type=float, default=None)
    ap.add_argument("--stream-overlap-seconds", type=float, default=0.15)
    ap.add_argument("--reuse-dae-cue", action="store_true")
    ap.add_argument("--speculative-enrollment", action="store_true")
    ap.add_argument("--endpoint-dae-prefetch", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument(
        "--presence-precompute",
        action="store_true",
        help="experimental stable-prefix speaker window cache",
    )
    ap.add_argument("--asr-mode", choices=("nano", "ctc", "cascade"), default="nano")
    ap.add_argument("--nano-prepack", action="store_true")
    add_nano_options(ap)
    ap.add_argument("--nano-encoder-om", default=None)
    ap.add_argument("--nano-beam-backend", choices=("hf", "shared"), default="hf")
    ap.add_argument("--wake-word", default="你好科慕")
    ap.add_argument("--vad", choices=("webrtc", "energy"), default="webrtc")
    ap.add_argument("--warmup-wake", default=str(WORKSPACE / "examples/wake.wav"))
    ap.add_argument("--warmup-command", default=str(WORKSPACE / "examples/command.wav"))
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument(
        "--lstm-manifest",
        default=str(ROOT / "runtime_assets/fast_pipeline/dae/manifest.json"),
    )
    ap.add_argument(
        "--redim-manifest", default=str(ROOT / "runtime_assets/redim/manifest.json")
    )
    args = ap.parse_args(argv)
    apply_nano_options(args)
    if args.parallel_profile:
        args.scheduler_policy = "eager_speculative"
        args.max_npu_concurrency = 2
        args.mode = "streaming"
        if args.stream_first_chunk_seconds is None:
            args.stream_first_chunk_seconds = 1.0
        args.beams = 4
        args.speculative_enrollment = True
        args.endpoint_dae_prefetch = False
        args.presence_precompute = True
        args.reuse_dae_cue = True
        os.environ["TSASR_NANO_PREPACK"] = "1"
        os.environ["TSASR_NANO_BEAM_BACKEND"] = "shared"
        args.nano_beam_backend = "shared"
        args.nano_prepack = True
    if args.speculative_asr:
        args.scheduler_policy = "eager_speculative"
    os.environ["TSASR_REUSE_DAE_CUE"] = "1" if args.reuse_dae_cue else "0"
    os.environ["TSASR_ASR_MODE"] = args.asr_mode
    if args.nano_prepack:
        os.environ["TSASR_NANO_PREPACK"] = "1"
    if args.nano_encoder_om:
        os.environ["TSASR_NANO_ENCODER_OM"] = args.nano_encoder_om
    os.environ["TSASR_NANO_BEAM_BACKEND"] = args.nano_beam_backend
    pipeline = OnlineF210Pipeline(
        scheduler_policy=args.scheduler_policy,
        max_npu_concurrency=args.max_npu_concurrency,
        trace_enabled=bool(args.trace_output),
        presence_precompute=args.presence_precompute,
        speculative_enrollment=args.speculative_enrollment,
        endpoint_dae_prefetch=args.endpoint_dae_prefetch,
        stream_chunk_seconds=args.stream_chunk_seconds,
        stream_first_chunk_seconds=args.stream_first_chunk_seconds,
        stream_overlap_seconds=args.stream_overlap_seconds,
        model_root=Path(args.model_root),
        device=args.device,
        mode=args.mode,
        lstm_manifest=Path(args.lstm_manifest),
        redim_manifest=Path(args.redim_manifest),
        beams=args.beams,
    )
    session: PcmStreamSession | None = None
    try:
        # Native libraries may write to fd 1, bypassing redirect_stdout.
        # Keep startup progress out of the machine-readable JSONL channel.
        saved_stdout = os.dup(1)
        try:
            os.dup2(2, 1)
            with contextlib.redirect_stdout(sys.stderr):
                pipeline.load_model()
                warmup = (
                    None
                    if args.no_warmup
                    else pipeline.warmup(
                        Path(args.warmup_wake), Path(args.warmup_command)
                    )
                )
        finally:
            sys.stdout.flush()
            os.dup2(saved_stdout, 1)
            os.close(saved_stdout)
        print(
            json.dumps(
                {
                    "event": "READY",
                    "protocol": "pcm16_jsonl",
                    "sample_rate": 16000,
                    "frame_ms": 20,
                    "warmup": warmup,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

        def emit(item):
            print(json.dumps(item, ensure_ascii=False), flush=True)
            if item.get("event") == "result" and args.trace_output:
                pipeline.model.runtime.trace.write(args.trace_output)

        incoming = queue.Queue(maxsize=512)

        def receive():
            try:
                for line in sys.stdin:
                    if len(line) > 2_000_000:
                        incoming.put(ValueError("PCM JSONL request exceeds 2 MB"))
                    else:
                        incoming.put(line)
            finally:
                incoming.put(None)

        threading.Thread(target=receive, name="pcm_receive", daemon=True).start()
        while True:
            try:
                line = incoming.get(timeout=0.01)
            except queue.Empty:
                if session is not None:
                    try:
                        for item in session.poll():
                            emit(item)
                    except Exception as exc:
                        print(
                            json.dumps(
                                {"event": "error", "error": str(exc)},
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )
                continue
            if line is None:
                if session is not None:
                    for item in session.flush(wait=True):
                        emit(item)
                break
            if isinstance(line, Exception):
                print(json.dumps({"event": "error", "error": str(line)}), flush=True)
                continue
            if not line.strip():
                continue
            request = None
            try:
                request = json.loads(line)
                event = request.get("event")
                if event == "start":
                    if session is not None:
                        session.close()
                    session = PcmStreamSession(
                        pipeline,
                        request.get("wake_word", args.wake_word),
                        threshold=float(request.get("vad_threshold", 0.012)),
                        vad=request.get("vad", args.vad),
                    )
                    output = [
                        {
                            "event": "started",
                            "vad": session.vad,
                            "session_id": session.session_id,
                        }
                    ]
                elif event == "status":
                    output = [
                        {
                            "event": "status",
                            "state": session.state if session is not None else "idle",
                        }
                    ]
                elif event == "shutdown":
                    emit({"event": "stopped"})
                    break
                elif event == "configure":
                    if session is not None:
                        session.close()
                        session = None
                    mode = request.get("mode", pipeline.mode)
                    if mode not in {"full", "streaming"}:
                        raise ValueError("invalid DAE mode")
                    first_chunk = float(
                        request.get(
                            "stream_first_chunk_seconds",
                            pipeline.stream_first_chunk_seconds,
                        )
                    )
                    if (
                        not 0.2 <= first_chunk <= pipeline.stream_chunk_seconds
                        or first_chunk <= pipeline.stream_overlap_seconds
                    ):
                        raise ValueError("invalid first DAE window")
                    pipeline.stream_first_chunk_seconds = first_chunk
                    pipeline.mode = mode
                    policy = request.get("scheduler_policy", pipeline.scheduler_policy)
                    concurrency = int(
                        request.get("max_npu_concurrency", pipeline.max_npu_concurrency)
                    )
                    if policy not in {
                        "serial",
                        "presence_first",
                        "eager_speculative",
                        "resource_aware",
                        "nano_first",
                        "stage_aware",
                        "stage_v2",
                    } or concurrency not in {1, 2}:
                        raise ValueError("invalid runtime configuration")
                    pipeline.model.configure_runtime(
                        policy=policy,
                        max_npu_concurrency=concurrency,
                        lstm_manifest=request.get("lstm_manifest"),
                        reuse_dae_cue=request.get("reuse_dae_cue"),
                    )
                    pipeline.model.presence_precompute = bool(
                        request.get("presence_precompute", False)
                    )
                    pipeline.speculative_enrollment = bool(
                        request.get("speculative_enrollment", False)
                    )
                    pipeline.endpoint_dae_prefetch = bool(
                        request.get("endpoint_dae_prefetch", False)
                    )
                    if "freeze_prefix_at_endpoint" in request:
                        os.environ["TSASR_PRESENCE_FREEZE_AT_ENDPOINT"] = (
                            "1" if request["freeze_prefix_at_endpoint"] else "0")
                    pipeline.scheduler_policy = policy
                    pipeline.max_npu_concurrency = concurrency
                    output = [
                        {
                            "event": "configured",
                            "scheduler_policy": policy,
                            "max_npu_concurrency": concurrency,
                            "mode": pipeline.mode,
                            "reuse_dae_cue": pipeline.model.reuse_dae_cue,
                        }
                    ]
                elif event == "diagnostic":
                    if session is not None:
                        session.close()
                        session = None
                    if request.get("kind") != "smoke":
                        raise ValueError("Unknown diagnostic")
                    pipeline.model.runtime.drain()
                    from tsasr_f210.benchmark_capture import install
                    import torch
                    install(pipeline.model)
                    torch.random.default_generator.manual_seed(20261117)
                    output = [dict(event="diagnostic_result", controlled=True)]
                elif event == "audio":
                    if session is None:
                        raise RuntimeError("send start before audio")
                    if (
                        request.get("session_id", session.session_id)
                        != session.session_id
                    ):
                        raise ValueError("audio belongs to another session")
                    output = session.push(
                        decode_pcm_request(request), request.get("timestamp")
                    )
                elif event in {"stop", "flush"}:
                    if session is None:
                        output = [{"event": "idle"}]
                    else:
                        output = session.flush()
                else:
                    raise ValueError(
                        "event must be start, configure, audio, stop or flush"
                    )
                for item in output:
                    item.setdefault("request_id", request.get("request_id"))
                    emit(item)
            except Exception as exc:
                print(
                    json.dumps(
                        {
                            "event": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "request_id": request.get("request_id")
                            if isinstance(request, dict)
                            else None,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    finally:
        if session is not None:
            session.close()
        if args.trace_output and pipeline.model is not None:
            pipeline.model.runtime.trace.write(args.trace_output)
        pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
