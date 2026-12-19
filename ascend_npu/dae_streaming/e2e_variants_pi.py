#!/usr/bin/env python3
"""End-to-end latency variants on the Orange Pi, all after the DAE prefetch.

For each sample, one prefetched `_extract` gives A/B; then we time, separately:
  * presence: serial / npu_streams / cpu_npu  (same calibrated 0.59 threshold)
  * ASR: beam4 / beam1 / CTC head of the same Nano checkpoint
and report the post-utterance latency:
    wait = max(0, prefetch_ms - command_duration_ms)
    post = wait + B + presence + decode
Texts are compared against beam4 and against the DatasetA reference (pos only).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--pos-ids", default="0,1,2,4,5,20")
    ap.add_argument("--neg-ids", default="1000")
    ap.add_argument("--modes", nargs="+", default=["serial", "npu_streams", "cpu_npu"])
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/e2e_variants.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize

    def timed(fn, *a, **kw):
        sync(); t0 = time.perf_counter(); out = fn(*a, **kw); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    neg = {}
    for line in open(root / "neg.jsonl", encoding="utf-8"):
        row = json.loads(line)
        neg[int(Path(row["识别音频"]).stem.split("_")[-1])] = row
    samples = [dict(kind="pos", row=pos[i], ref=pos[i]["识别文本"]) for i in
               [int(x) for x in args.pos_ids.split(",") if x.strip()]]
    samples += [dict(kind="neg", row=neg[i], ref=None) for i in
                [int(x) for x in args.neg_ids.split(",") if x.strip()]]

    def ctc_text(path: Path) -> str:
        from funasr.utils.load_utils import extract_fbank
        nano = model.nano_wrapper.model
        audio, _sr = sf.read(str(path), dtype="float32")
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.float16):
            speech, lengths = extract_fbank(audio, frontend=model.nano_wrapper.kwargs["frontend"])
            encoded, encoded_lengths = nano.encode(speech.to(model.device), lengths.to(model.device))
            decoded, _ = nano.ctc_decoder(encoded, encoded_lengths)
            ids = nano.ctc.ctc_lo(decoded).argmax(-1)[0]
            ids = torch.unique_consecutive(ids).cpu().tolist()
            text = nano.ctc_tokenizer.decode([i for i in ids if i != nano.blank_id])
        return text.replace("<|nospeech|>", "").strip()

    # warm every path once (shape compile)
    w = samples[0]["row"]
    model._prepared_enrollment = None
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model.prepare_enrollment(root / w["唤醒音频"], "".join(w["唤醒文本"].split()))
    a_path, b_path, _, _ = model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    for mode in args.modes:
        model.presence_parallel = mode
        model._presence_scores(a_path, root / w["识别音频"], b_path)
    model.presence_parallel = "serial"
    timed(model._transcribe, b_path, num_beams=4)
    timed(model._transcribe, b_path, num_beams=1)
    timed(ctc_text, b_path)

    items = []
    for s in samples:
        row = s["row"]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        dur_cmd = sf.info(str(recog)).duration

        model._prepared_enrollment = None
        ms_prepare, _ = timed(model.prepare_enrollment, wake, text)
        ms_after, (a_path, b_path, _, _) = timed(model._extract, wake, recog, text)
        b_ms = model._last_extract_schedule["command_dae_seconds"] * 1000
        prefetched_refs = getattr(model, "_active_enrollment_references", None) is not None

        presence = {}
        for mode in args.modes:
            model.presence_parallel = mode
            ms_pres, (red, cam, per) = timed(model._presence_scores, a_path, recog, b_path)
            prob, _feat = model._presence(red, cam, per)
            presence[mode] = dict(ms=round(ms_pres, 1), probability=round(float(prob), 4),
                                  accepted=bool(prob >= model.threshold),
                                  schedule=getattr(model, "_last_presence_schedule", {}).get("tasks"))
        model.presence_parallel = "serial"

        asr = {}
        for name, fn in (("beam4", lambda: model._transcribe(b_path, num_beams=4)),
                         ("beam1", lambda: model._transcribe(b_path, num_beams=1)),
                         ("ctc", lambda: ctc_text(b_path))):
            ms, out = timed(fn)
            asr[name] = dict(ms=round(ms, 1), text=out)

        base = asr["beam4"]["text"]
        for name in asr:
            asr[name]["same_as_beam4"] = asr[name]["text"] == base
        accept_default = presence["serial"]["accepted"]
        post = {}
        for mode in args.modes:
            for name in asr:
                post[f"{mode}+{name}"] = round(
                    max(0.0, ms_prepare - dur_cmd * 1000) + b_ms + presence[mode]["ms"] + asr[name]["ms"], 1)

        item = dict(kind=s["kind"], id=int(row["id"]), ref=s["ref"],
                    dur_wake=round(sf.info(str(wake)).duration, 2), dur_cmd=round(dur_cmd, 2),
                    prefetch_ms=round(ms_prepare, 1), b_ms=round(b_ms, 1),
                    extract_after_ms=round(ms_after, 1), refs_cached=prefetched_refs,
                    presence=presence, asr=asr, post_ms=post)
        items.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)

    # summaries
    def char_errors(ref, hyp):
        import re
        norm = lambda t: re.sub(r"[^0-9a-zA-Z一-鿿]", "", str(t)).lower()
        a, b = norm(ref), norm(hyp)
        if not a:
            return 0, 0
        # simple edit distance
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1], len(a)

    summary = {"n": len(items)}
    for mode in args.modes:
        summary[f"presence_{mode}_ms"] = round(float(np.mean([i["presence"][mode]["ms"] for i in items])), 1)
    for name in ("beam4", "beam1", "ctc"):
        summary[f"asr_{name}_ms"] = round(float(np.mean([i["asr"][name]["ms"] for i in items])), 1)
    for key in items[0]["post_ms"]:
        vals = [i["post_ms"][key] for i in items]
        summary[f"post_{key}"] = dict(mean=round(float(np.mean(vals)), 1),
                                      p50=round(float(np.median(vals)), 1))
    err = {"beam4": [0, 0], "beam1": [0, 0], "ctc": [0, 0]}
    for i in items:
        if i["kind"] != "pos" or not i["ref"]:
            continue
        for name in err:
            e, n = char_errors(i["ref"], i["asr"][name]["text"])
            err[name][0] += e
            err[name][1] += n
    summary["cer"] = {k: round(v[0] / v[1], 4) if v[1] else None for k, v in err.items()}
    summary["same_text_rate"] = {k: round(float(np.mean([i["asr"][k]["same_as_beam4"] for i in items])), 3)
                                 for k in ("beam4", "beam1", "ctc")}

    out = dict(device="npu:0", scope="F210 e2e variants after DAE prefetch",
               lstm_manifest=args.lstm_manifest, summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
