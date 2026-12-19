#!/usr/bin/env python3
"""Build an offline audio timeline from one or more v1 PCM smoke runs."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import wave

import numpy as np

from smoke_pcm import load_case

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
LANES = {
    "wake": ("唤醒", "mint"),
    "enroll_dae": ("Enroll · A 分离", "mint"),
    "enroll_refs": ("Enroll · 注册特征", "violet"),
    "target_dae": ("Target · B 分离", "blue"),
    "target_finalize": ("Target · B 收尾", "gray"),
    "target_prefix": ("Target · 前缀特征", "violet"),
    "target_prepare": ("Target · CPU 特征", "gray"),
    "presence": ("Target · 说话人验证", "amber"),
    "nano": ("Target B · Nano ASR", "green"),
}
STAGES = {
    "wake_ctc_task": ("wake", "唤醒词 CTC", "唤醒录音经 CTC 验证。"),
    "enrollment_waveform": ("enroll_dae", "准备注册波形", "准备从唤醒片段保留的注册音频。"),
    "kce_cue": ("enroll_dae", "KCE 提取 Cue", "从注册音频提取用于后续分离的 Cue。"),
    "enrollment_A": ("enroll_dae", "DAE 分离 A", "用 Cue 从注册录音中分离说话人音频 A。"),
    "persona_reference": ("enroll_refs", "Persona 注册", "从注册音频生成 Persona 参考特征。"),
    "campplus_reference": ("enroll_refs", "CAM++ 注册", "从注册音频 A 生成 CAM++ 参考特征。"),
    "redimnet_reference": ("enroll_refs", "ReDim 注册", "从注册音频 A 生成 ReDimNet 参考特征。"),
    "full_command_dae": ("target_dae", "整段 DAE", "收到端点后，将整段命令分离为目标音频 B。"),
    "endpoint_command_candidate": (
        "target_dae", "整段 DAE 早启", "确认一段短静音后先计算短命令的 B。端点确认后，仅当最终 PCM 完全相同时才复用。",
    ),
    "campplus_target_prefix": ("target_prefix", "CAM++ 前缀", "在已稳定的目标音频 B 前缀上提前计算 CAM++ 特征。"),
    "redimnet_target_prefix": ("target_prefix", "ReDim 前缀", "在已稳定的目标音频 B 前缀上提前计算 ReDimNet 特征。"),
    "nano_cpu_prepare": ("target_prepare", "Nano 输入特征", "从目标音频 B 准备语音识别输入。"),
    "presence_cpu_prepare": ("target_prepare", "Presence 输入特征", "为目标音频 B 准备说话人匹配所需输入。"),
    "first_window_presence_persona": ("presence", "首窗 Persona", "仅使用首个分离窗口和注册音频 A 做 Persona 判定。"),
    "first_window_presence_campplus": ("presence", "首窗 CAM++", "仅使用首个分离窗口计算三个窗长的 CAM++ 分数。"),
    "first_window_presence_redimnet": ("presence", "首窗 ReDimNet", "仅使用首个分离窗口计算 ReDimNet 分数。"),
    "presence_persona_forward.phase_execution": ("presence", "Persona", "计算用于识别目标说话人的 Persona 特征。"),
    "presence_cam_forward.phase_execution": ("presence", "CAM++", "计算目标音频 B 的 CAM++ 特征，供 A 与 B 比对。"),
    "presence_redim_om_199.phase_execution": ("presence", "ReDim", "计算目标音频 B 的 ReDimNet 特征，供 A 与 B 比对。"),
    "nano_encoder.phase_execution": ("nano", "Encoder", "对目标音频 B 的输入特征做 Nano 编码。"),
    "nano_decode.phase_execution": ("nano", "Decode", "Nano 的 Prefill 和自回归解码都计入此 Trace 区间。"),
}


def round_s(value):
    return round(float(value), 6)


def end_ts(event):
    return event["ts"] + event["dur"]


def speaker_windows(by_name, ordered, response):
    """Associate each Host model span with the windows recorded in its invocation."""
    matches = {}
    phases = {
        "campplus": by_name["presence_cam_forward.phase_execution"],
        "redimnet": by_name["presence_redim_om_199.phase_execution"],
    }
    pending = defaultdict(list)
    fallback_branches = set()
    for event in ordered:
        name = event["name"]
        if name not in {"speaker_cache_started", "speaker_cache_fallback_started",
                        "speaker_cache_fallback_finished"}:
            continue
        args = event["args"]
        branch = args["branch"]
        if branch not in phases:
            continue
        interval = (args["start_sample"], args["end_sample"])
        key = (branch, event["tid"])
        if name == "speaker_cache_started":
            candidates = [span for span in by_name[branch + "_target_prefix"]
                          if span["tid"] == event["tid"] and span["ts"] <= event["ts"] <= end_ts(span)]
            if len(candidates) == 1:
                matches[id(candidates[0])] = ("prefix", [interval])
        elif name == "speaker_cache_fallback_started":
            fallback_branches.add(branch)
            pending[key].append((event["ts"], interval))
        elif batch := pending.pop(key, None):
            spans = [span for span in phases[branch] if span["tid"] == event["tid"]
                     and batch[-1][0] <= span["ts"] and end_ts(span) <= event["ts"]]
            intervals = [interval for _, interval in batch]
            if branch == "campplus" and len(spans) == 1:
                matches[id(spans[0])] = ("final", intervals)
            elif branch == "redimnet" and len(spans) == len(intervals):
                for span, interval in zip(spans, intervals):
                    matches[id(span)] = ("final", [interval])

    # The short non-streamed path has no speaker cache. Its prepared spectral
    # packet records the per-scale batch offsets passed back to the models.
    presence = response.get("preparation_profiles", {}).get("presence", {})
    batches = presence.get("metadata", {}).get("prepared_spectral_batches", [])
    for branch, spans in phases.items():
        if branch in fallback_branches:
            continue
        groups = [[(start, start + batch["samples"]) for start in batch["offsets"]]
                  for batch in batches if batch["branch"] == branch]
        if branch == "redimnet":
            groups = [[interval] for group in groups for interval in group]
        if len(spans) == len(groups):
            for span, intervals in zip(spans, groups):
                matches[id(span)] = ("final", intervals)
    return matches


def build_trace(run, row, events, stems, response):
    by_name = defaultdict(list)
    ordered = sorted(events, key=lambda event: event["ts"])
    for event in ordered:
        by_name[event["name"]].append(event)

    endpoint_event, = by_name["command_endpoint_ready"]
    endpoint = float(endpoint_event["args"]["audio_timestamp"])
    origin = endpoint_event["ts"] - endpoint * 1e6

    def seconds(timestamp):
        return round_s((timestamp - origin) / 1e6)

    def marker(name):
        return seconds(by_name[name][0]["ts"]) if by_name[name] else None

    detection = response.get("endpoint_detection", {})
    speech_end = endpoint_event["args"].get("speech_end")
    if speech_end is None:
        speech_end = detection.get("command_speech_end")
    vad_command_start = detection.get("command_start")
    prefetch = response.get("endpoint_dae_prefetch", {})
    b_ready = marker("command_B_final_ready")
    presence = marker("presence_decision_ready")
    final = marker("final_result_ready")
    returned = round_s(endpoint + row["endpoint_to_result_seconds"])
    suffix_ready = by_name["command_dae_tail_ready"]
    tail_sample = suffix_ready[0]["args"]["start_sample"] if suffix_ready else None
    tail_end = None
    lanes = {key: dict(id=key, label=label, color=color, events=[]) for key, (label, color) in LANES.items()}
    streaming_windows = by_name["command_dae_window"]
    window_numbers = {sample: i for i, sample in enumerate(
        sorted({event["args"]["start_sample"] for event in streaming_windows}), 1
    )}
    candidates = by_name["endpoint_command_candidate"]
    accepted_candidate = candidates[-1] if prefetch.get("used") and candidates else None
    speaker_inputs = speaker_windows(by_name, ordered, response)
    b_samples = row["pcm"]["b"]["samples"]
    wake_end = stems[1]
    for event in ordered:
        name = event["name"]
        if event["dur"] <= 0:
            continue
        input_start = input_samples = None
        if name == "command_dae_window":
            lane_key = "target_dae"
            input_start = event["args"]["start_sample"]
            input_samples = event["args"]["samples"]
            label = f"DAE 窗口 {window_numbers[input_start]}"
            if input_start == tail_sample:
                label += " · 尾窗"
                tail_end = seconds(end_ts(event))
            description = f"分离命令音频的一个窗口，输入 {input_samples / RATE:.2f} 秒，输出用于拼接 B。"
        elif name in STAGES:
            lane_key, label, description = STAGES[name]
            if name == "full_command_dae" or event is accepted_candidate:
                input_start, input_samples = 0, row["pcm"]["b"]["samples"]
        else:
            continue
        start, end = seconds(event["ts"]), seconds(end_ts(event))
        if end <= start:
            continue
        span = dict(label=label, description=description, start=start, end=end, name=name)
        if name.startswith("first_window_presence_") and vad_command_start is not None:
            samples = event["args"]["samples"]
            span["audioStart"] = round_s(vad_command_start)
            span["audioEnd"] = round_s(vad_command_start + samples / RATE)
        if vad_command_start is not None and input_start is not None:
            span.update(audioStart=round_s(vad_command_start + input_start / RATE),
                        audioEnd=round_s(vad_command_start + (input_start + input_samples) / RATE))
        if name in {"campplus_reference", "redimnet_reference"}:
            model = "CAM++" if name == "campplus_reference" else "ReDimNet"
            span["speakerInput"] = dict(track="enroll", mode="enroll", windows=[[0.25, wake_end]])
            span["description"] = f"{model} 使用注册音频 A。图中标的是对应原始 Enroll 录音范围，推理输入规整成 1.5 秒。"
        elif vad_command_start is not None and id(event) in speaker_inputs:
            mode, intervals = speaker_inputs[id(event)]
            samples = intervals[0][1] - intervals[0][0]
            model = "CAM++" if name.startswith(("campplus_", "presence_cam_")) else "ReDimNet"
            track = f"cam-{samples}" if model == "CAM++" else "redim"
            windows = [[round_s(vad_command_start + start / RATE),
                        round_s(vad_command_start + min(end, b_samples) / RATE)]
                       for start, end in intervals]
            span["speakerInput"] = dict(track=track, mode=mode, windows=windows)
            span["label"] = f"{model} {samples / RATE:g}s" + (f" ×{len(windows)}" if len(windows) > 1 else "")
            if any(end > b_samples for _, end in intervals):
                span["description"] += " 音频短于模型窗口时补零，图中只显示原音频范围。"
        lanes[lane_key]["events"].append(span)
    window_spans = streaming_windows or by_name["full_command_dae"]
    if not window_spans and accepted_candidate is not None:
        window_spans = [accepted_candidate]
    dae_start = seconds(window_spans[0]["ts"]) if window_spans else None
    dae_end = seconds(max(map(end_ts, window_spans))) if window_spans else None
    dae_mode = ("流式尾窗" if tail_end is not None else
                "整段 DAE 早启" if prefetch.get("used") else "整段 DAE")
    finish_elapsed = response.get("online_timing", {}).get("stream_finish_seconds")
    finish = round_s(endpoint + finish_elapsed) if finish_elapsed is not None else None
    if (not response.get("streamed_dae") or dae_end is None or finish is None
            or not dae_end <= finish <= b_ready):
        finish = None
    finalize_spans = []
    if finish is not None:
        finalize_spans.extend([
            ("流式收尾", "DAE 窗口结束到 stream.finish() 返回，包含窗口回调、线程 join 和 Stitch。",
             dae_end, finish, "stream_finish_after_dae"),
            ("B 交接", "stream.finish() 返回到 command_B_final_ready，这段路径包含 Target 原始 WAV 写入和推理入口交接，内部步骤无独立计时。",
             finish, b_ready, "b_handoff"),
        ])
    elif dae_end is not None:
        finalize_spans.append(
            ("DAE 完成后等待 B", "从最后一段 DAE 记录结束到发布完整 B 的间隔。",
             dae_end, b_ready, "dae_end_to_b_ready"),
        )
    for label, description, start, end, name in finalize_spans:
        if end > start:
            lanes["target_finalize"]["events"].append(dict(
                label=label, description=description, start=start, end=end, name=name,
            ))
    for lane in lanes.values():
        ends = []
        for event in lane["events"]:
            slot = next((i for i, end in enumerate(ends) if end <= event["start"]), len(ends))
            if slot == len(ends):
                ends.append(event["end"])
            else:
                ends[slot] = event["end"]
            event["slot"] = slot
        lane["slots"] = max(len(ends), 1)

    def duration(name):
        spans = by_name[name]
        return round_s(sum(event["dur"] for event in spans) / 1e6) if spans else None

    pcm, wake_end, command_start, command_end, waveform, target_seconds = stems
    span_end = max(event["end"] for lane in lanes.values() for event in lane["events"])
    duration_samples = max(len(pcm), math.ceil(max(returned, final, span_end) * RATE))

    return dict(
        source=run.name, session=row["session_id"], case=row["case"], round=row.get("round"),
        duration=duration_samples / RATE, audioEnd=len(pcm) / RATE,
        wakeEnd=wake_end, commandStart=command_start, commandEnd=command_end, waveform=waveform,
        targetSeconds=target_seconds,
        firstWindowPresenceReady=marker("first_window_presence_decision_ready"),
        presenceScope=response.get("presence_scope", "full_command"),
        endpoint=endpoint, speechEnd=speech_end, daeStart=dae_start, earlyDaeUsed=bool(prefetch.get("used")),
        aReady=marker("enroll_A_ready"), enrollReady=marker("enrollment_complete_ready"),
        bReady=b_ready, finalReady=final, result=returned, text=row["output"],
        accepted=by_name["presence_decision_ready"][0]["args"]["accepted"],
        tailEnd=tail_end, daeEnd=dae_end, streamFinish=finish, daeMode=dae_mode,
        enrollDuration=duration("enrollment_A"), encoderDuration=duration("nano_encoder.phase_execution"),
        decodeDuration=duration("nano_decode.phase_execution"), nanoReady=marker("nano_decode_finish"),
        presenceReady=presence, lanes=list(lanes.values()),
    ), duration_samples


def load_audio(suite, fixture):
    raw = load_case(suite, fixture)
    pcm = (np.clip(raw["audio"], -1, 1) * 32767).astype("<i2")
    wake_end = 0.25 + fixture["assets"]["wake_mix"]["samples"] / RATE
    waveform = [
        round(max(abs(int(block.min())), abs(int(block.max()))) / 32768, 3)
        for block in np.array_split(pcm, 383)
    ]
    return pcm, wake_end, wake_end + 1, raw["command_end"], waveform, fixture["source_target_seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, default=ROOT / "tools/pcm_timeline")
    args = parser.parse_args()
    suite = json.loads((ROOT / "benchmarks/component_baseline_v1/manifest.json").read_text())
    fixtures = {fixture["name"]: load_audio(suite, fixture) for fixture in suite["cases"]}
    args.output.mkdir(parents=True, exist_ok=True)
    traces = []
    for run in args.run:
        report = json.loads((run / "results.json").read_text())
        if report["status"] != "complete":
            parser.error(f"Run is unfinished: {run}")
        events = defaultdict(list)
        for event in json.loads((run / "service.trace.json").read_text())["traceEvents"]:
            if session := event.get("args", {}).get("session_id"):
                events[session].append(event)
        responses = {}
        with (run / "events.jsonl").open() as log:
            for line in log:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("event") == "result":
                    responses[event["session_id"]] = event["result"]
        for row in report["rows"]:
            if not row["timing_valid"]:
                continue
            stems = fixtures[row["case"]]
            session = row["session_id"]
            data, samples = build_trace(run, row, events[session], stems, responses.get(session, {}))
            first_window_run = any(item.get("presence_scope") == "first_window" for item in report["rows"])
            first_window_parallel = any(item.get("presence_schedule", {}).get("mode") == "first_window_parallel"
                                        for item in report["rows"])
            data["beams"] = responses.get(session, {}).get("nano_num_beams", 4)
            fastest = first_window_run and all(item.get("beams", 4) == 1 for item in report["rows"])
            data["schedule"] = ("fastest" if fastest else
                                "first_window_parallel" if first_window_parallel else
                                "first_window" if first_window_run else report.get("tail_schedule", "parallel"))
            data["audio"] = f"replay-{session}.wav"
            with wave.open(str(args.output / data["audio"]), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                pcm = stems[0]
                wav.writeframes(np.pad(pcm, (0, samples - len(pcm))).tobytes())
            traces.append(data)
    if not traces:
        parser.error("No valid measured requests")
    temporary = args.output / "trace-data.tmp"
    temporary.write_text("const TRACES = " + json.dumps(traces, ensure_ascii=False, separators=(",", ":")) + ";\n")
    temporary.replace(args.output / "trace-data.js")
    print(f"Saved {len(traces)} measured requests in {args.output}")


if __name__ == "__main__":
    main()
