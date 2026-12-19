#!/usr/bin/env python3
"""Decode variants on real DatasetA audio (Orange Pi), after the DAE prefetch.

Variants:
  beam4        official path (num_beams=4, max_new_tokens=64, default length_penalty)
  beam4_lp0    same but length_penalty=0.0 (beam search may otherwise prefer early EOS)
  beam4_lp06   length_penalty=0.6
  beam1        greedy
  ctc          CTC head of the same checkpoint

Reports corpus CER vs DatasetA references, exact matches, truncation counts,
and per-variant decode time on the same accepted samples.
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


def norm(t: str) -> str:
    return re.sub(r"[^0-9a-zA-Z一-鿿]", "", str(t)).lower()


def edit(a: str, b: str) -> int:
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
    ap.add_argument("--stride", type=int, default=45)
    ap.add_argument("--ids", default="", help="explicit comma list overrides --n/--stride")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/reports/decode_variants.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device="npu:0",
                      lstm_manifest=Path(args.lstm_manifest), presence_parallel="serial")
    sync = model.accelerator.synchronize
    nano = model.nano_wrapper
    nm = nano.model

    def timed(fn):
        sync(); t0 = time.perf_counter(); out = fn(); sync()
        return (time.perf_counter() - t0) * 1000.0, out

    def gen(path: Path, **overrides) -> str:
        tokenizer = nano.kwargs["tokenizer"]
        prompt = nm.get_prompt([], None, True)
        runtime = dict(nano.kwargs)
        runtime.pop("frontend", None)
        runtime.pop("tokenizer", None)
        runtime.update({"device": str(model.device), "language": None, "use_itn": False})
        data = [nm.generate_chatml(prompt, str(path))]
        with torch.autocast("npu", dtype=torch.float16):
            embeds, _c, batch, _s, _m = nm.inference_prepare(
                data, key=[path.stem], tokenizer=tokenizer,
                frontend=nano.kwargs["frontend"], **runtime)
            shared = embeds.to(dtype=next(nm.llm.parameters()).dtype)
            kw = dict(inputs_embeds=shared, attention_mask=batch.get("attention_mask"),
                      max_new_tokens=64, pad_token_id=nm.llm.config.pad_token_id or nm.llm.config.eos_token_id,
                      do_sample=False, num_beams=4, num_return_sequences=1)
            kw.update(overrides)
            generated = nm.llm.generate(**kw)
        return str(tokenizer.decode(generated[0].tolist(), skip_special_tokens=True)).strip()

    def ctc_text(path: Path) -> str:
        from funasr.utils.load_utils import extract_fbank
        audio, _sr = sf.read(str(path), dtype="float32")
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.float16):
            speech, lengths = extract_fbank(audio, frontend=nano.kwargs["frontend"])
            encoded, encoded_lengths = nm.encode(speech.to(model.device), lengths.to(model.device))
            decoded, _ = nm.ctc_decoder(encoded, encoded_lengths)
            ids = nm.ctc.ctc_lo(decoded).argmax(-1)[0]
            ids = torch.unique_consecutive(ids).cpu().tolist()
            text = nm.ctc_tokenizer.decode([i for i in ids if i != nm.blank_id])
        return text.replace("<|nospeech|>", "").strip()

    variants = {
        "beam4": lambda p: gen(p),
        "beam4_lp0": lambda p: gen(p, length_penalty=0.0),
        "beam4_lp06": lambda p: gen(p, length_penalty=0.6),
        "beam1": lambda p: gen(p, num_beams=1),
        "ctc": ctc_text,
    }

    root = Path(args.data_root)
    pos = {int(json.loads(l)["id"]): json.loads(l) for l in open(root / "pos.jsonl", encoding="utf-8")}
    if args.ids:
        ids = [int(x) for x in args.ids.split(",") if x.strip()]
        ids = [i for i in ids if i in pos]
    else:
        # DatasetA ids are not contiguous (0..2999 for 1364 rows): stride over
        # the sorted real ids, not over a numeric range.
        all_ids = sorted(pos)
        step = max(1, len(all_ids) // max(1, args.n))
        ids = all_ids[::step][: args.n]

    # warm (compile each decode shape)
    w = pos[ids[0]]
    model._prepared_enrollment = None
    model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model.prepare_enrollment(root / w["唤醒音频"], "".join(w["唤醒文本"].split()))
    a, b, _, _ = model._extract(root / w["唤醒音频"], root / w["识别音频"], "".join(w["唤醒文本"].split()))
    model._presence_scores(a, root / w["识别音频"], b)
    for fn in variants.values():
        timed(lambda: fn(b))

    items = []
    for sid in ids:
        row = pos[sid]
        wake, recog = root / row["唤醒音频"], root / row["识别音频"]
        text = "".join(row["唤醒文本"].split())
        ref = row["识别文本"]
        model._prepared_enrollment = None
        ms_prep, _ = timed(lambda: model.prepare_enrollment(wake, text))
        _, (a, b, _, _) = timed(lambda: model._extract(wake, recog, text))
        b_ms = model._last_extract_schedule["command_dae_seconds"] * 1000
        ms_pres, (red, cam, per) = timed(lambda: model._presence_scores(a, recog, b))
        prob, _ = model._presence(red, cam, per)
        accepted = bool(prob >= model.threshold)
        out = {}
        for name, fn in variants.items():
            ms, hyp = timed(lambda: fn(b))
            out[name] = dict(ms=round(ms, 1), text=hyp)
        item = dict(id=sid, ref=ref, dur_cmd=round(sf.info(str(recog)).duration, 2),
                    prefetch_ms=round(ms_prep, 1), b_ms=round(b_ms, 1),
                    presence_ms=round(ms_pres, 1), probability=round(float(prob), 4),
                    accepted=accepted, variants=out)
        items.append(item)
        print(json.dumps({k: item[k] for k in ("id", "dur_cmd", "b_ms", "presence_ms", "accepted")}, ensure_ascii=False), flush=True)

    summary = {"n": len(items), "accepted": int(sum(i["accepted"] for i in items))}
    for name in variants:
        errs = lens = 0
        trunc = exact = 0
        times = []
        for i in items:
            hyp = i["variants"][name]["text"]
            times.append(i["variants"][name]["ms"])
            if not i["accepted"]:
                continue  # deployment would answer NULL
            r, h = norm(i["ref"]), norm(hyp)
            errs += edit(r, h); lens += len(r)
            exact += int(r == h)
            trunc += int(len(h) < 0.8 * len(r))
        summary[name] = dict(cer=round(errs / lens, 4) if lens else None,
                             exact=exact, trunc=trunc, scored=sum(1 for i in items if i["accepted"]),
                             ms=round(float(np.mean(times)), 1))
    out = dict(device="npu:0", scope="DatasetA decode variants after DAE prefetch",
               lstm_manifest=args.lstm_manifest, summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
