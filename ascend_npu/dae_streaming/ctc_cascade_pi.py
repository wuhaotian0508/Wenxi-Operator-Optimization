#!/usr/bin/env python3
"""Calibrate a CTC -> LLM confidence cascade.

For each sample: run the CTC head (text + mean max-prob confidence) and the LLM
(beam1) on the same separated B; report corpus CER and decode cost for several
confidence thresholds.  A low-confidence CTC result falls back to the LLM.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


def norm(t):
    return re.sub(r"[^0-9a-zA-Z一-鿿]", "", str(t)).lower()


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--ids", default="")
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.01])
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/ctc_cascade.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize
    nano = model.nano_wrapper

    def timed(fn):
        sync(); t0 = time.perf_counter(); out = fn(); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    def ctc(path):
        from funasr.utils.load_utils import extract_fbank
        audio, _sr = sf.read(str(path), dtype="float32")
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.float16):
            speech, lengths = extract_fbank(audio, frontend=nano.kwargs["frontend"])
            encoded, encoded_lengths = nano.model.encode(speech.to(model.device), lengths.to(model.device))
            decoded, _ = nano.model.ctc_decoder(encoded, encoded_lengths)
            logits = nano.model.ctc.ctc_lo(decoded)
            logp = logits.float().log_softmax(-1)
            maxp, ids = logp.max(-1)
            ids = torch.unique_consecutive(ids[0]).cpu().tolist()
            conf = float(maxp.mean().item())
            mask = logits[0].argmax(-1).ne(nano.model.blank_id)
            conf_nb = float(maxp[0][mask].mean().item()) if mask.any() else conf
            text = nano.model.ctc_tokenizer.decode([i for i in ids if i != nano.model.blank_id])
        return text.replace("<|nospeech|>", "").strip(), conf, conf_nb

    root = Path(args.data_root)
    rows = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
    else:
        all_ids = sorted(rows)
        step = max(1, len(all_ids) // max(1, args.n))
        ids = all_ids[::step][: args.n]

    w = rows[ids[0]]
    model._prepared_enrollment = None
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model.prepare_enrollment(root / w["唤醒音频"], "".join(w["唤醒文本"].split()))
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))

    items = []
    for sid in ids:
        row = rows[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        model._prepared_enrollment = None
        model.prepare_enrollment(wake, text)
        _, (a, b, _, _) = timed(lambda: model._extract(wake, recog, text))
        ms_ctc, (t_ctc, conf, conf_nb) = timed(lambda: ctc(b))
        ms_llm, t_llm = timed(lambda: model._transcribe(b, num_beams=1))
        ref = norm(row["识别文本"])
        item = dict(id=sid, dur=round(sf.info(str(recog)).duration, 2),
                    ctc=t_ctc, conf=round(conf, 4), conf_nb=round(conf_nb, 4),
                    llm=t_llm, ctc_ms=round(ms_ctc, 1), llm_ms=round(ms_llm, 1),
                    cer_ctc=round(edit(ref, norm(t_ctc)) / max(1, len(ref)), 4),
                    cer_llm=round(edit(ref, norm(t_llm)) / max(1, len(ref)), 4),
                    ref=row["识别文本"])
        items.append(item)
        print(json.dumps({k: item[k] for k in ("id", "conf", "cer_ctc", "cer_llm", "ctc_ms", "llm_ms")}, ensure_ascii=False), flush=True)

    summary = {"n": len(items)}
    lens = sum(len(norm(i["ref"])) for i in items)
    summary["cer_ctc"] = round(sum(edit(norm(i["ref"]), norm(i["ctc"])) for i in items) / lens, 4)
    summary["cer_llm"] = round(sum(edit(norm(i["ref"]), norm(i["llm"])) for i in items) / lens, 4)
    by_threshold = {}
    for thr in args.thresholds:
        errs = 0
        nd = 0
        ms = 0.0
        for i in items:
            use_llm = i["conf"] < thr
            text = i["llm"] if use_llm else i["ctc"]
            errs += edit(norm(i["ref"]), norm(text))
            ms += i["llm_ms"] if use_llm else i["ctc_ms"]
            nd += int(use_llm)
        by_threshold[str(thr)] = dict(cer=round(errs / lens, 4), llm_frac=round(nd / len(items), 3),
                                      mean_ms=round(ms / len(items), 1))
    summary["thresholds"] = by_threshold
    out = dict(device="npu:0", scope="CTC-LLM confidence cascade", summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
