#!/usr/bin/env python3
"""DAE enrollment/command split + background prefetch benchmark (Orange Pi).

Measures on real DatasetA audio, on the board:
  * enrollment DAE (A) vs command DAE (B) wall time, serial `_extract`
  * `prepare_enrollment` (A + presence reference encoders) as the prefetch work
  * `_extract` after a prefetch, and the post-utterance critical path for
    several wake->command-end gaps:
        post(gap) = max(0, prefetch_ms - gap_ms) + extract_after_ms
  * bit-equality of A/B wav vs the serial path
  * end-to-end `infer` (extract + presence + ASR) serial vs prefetched, for a
    small subset, to report the full-chain effect.

Read-only with respect to the shared repo: run it with cwd = the asr tree and
PYTHONPATH=$PWD/src; it only writes its own JSON + scratch files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/dev/shm/dsA_liu/datasetA")
    ap.add_argument("--pos-ids", default="0,1,2,3,4,5,20,110")
    ap.add_argument("--neg-ids", default="1000,1001")
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 3.0])
    ap.add_argument("--e2e-ids", default="0,20", help="pos ids also run end-to-end")
    ap.add_argument("--passes", type=int, default=1,
                    help="full passes over the sample list; earlier passes warm NPU shapes and are discarded")
    ap.add_argument("--lstm-manifest", default="output/f210/lstm_manifest_tensor.json")
    ap.add_argument("--device", default="npu:0",
                    help="npu:0 for the board NPU; cpu for a permission-free fallback")
    ap.add_argument("--out", default="/home/HwHiAiUser/work/liuzhengxiang/dae_split_pi.json")
    args = ap.parse_args()

    sys.path.insert(0, str(Path("src").resolve()))
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR

    torch.set_num_threads(2)
    print(f"loading F210 on {args.device} ...", flush=True)
    t_load = time.perf_counter()
    kwargs = {}
    if args.device.startswith("npu") and args.lstm_manifest:
        kwargs["lstm_manifest"] = Path(args.lstm_manifest)
    model = F210TSASR(F210ModelPaths.from_root(Path("model")), device=args.device, **kwargs)
    load_s = time.perf_counter() - t_load
    if args.device.split(":")[0] in {"npu", "cuda"}:
        sync = model.accelerator.synchronize
    else:
        sync = lambda: None  # CpuReference exposes no synchronize

    def timed(fn, *a, **kw):
        sync()
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        sync()
        return (time.perf_counter() - t0) * 1000.0, out

    root = Path(args.data_root)
    pos = {}
    with open(root / "pos.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pos[int(row["id"])] = row
    neg = {}
    with open(root / "neg.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = Path(row["识别音频"]).stem          # cmd_1000
            neg[int(key.split("_")[-1])] = row

    samples = []
    for value in [int(x) for x in args.pos_ids.split(",") if x.strip()]:
        row = pos[value]
        samples.append(dict(kind="pos", id=value, wake=root / row["唤醒音频"],
                            recog=root / row["识别音频"], text=row["唤醒文本"],
                            ref=row["识别文本"]))
    for value in [int(x) for x in args.neg_ids.split(",") if x.strip()]:
        row = neg[value]
        samples.append(dict(kind="neg", id=value, wake=root / row["唤醒音频"],
                            recog=root / row["识别音频"], text=row["唤醒文本"],
                            ref=None))

    import soundfile as sf

    # warmup on the first sample (NPU graph/op cache) and drop it
    warm = samples[0]
    model._prepared_enrollment = None
    timed(model._extract, warm["wake"], warm["recog"], "".join(warm["text"].split()))
    model.prepare_enrollment(warm["wake"], "".join(warm["text"].split()))
    timed(model._extract, warm["wake"], warm["recog"], "".join(warm["text"].split()))

    e2e_ids = {int(x) for x in args.e2e_ids.split(",") if x.strip()}

    def measure(s, do_e2e):
        text = "".join(s["text"].split())
        wake, recog = s["wake"], s["recog"]
        dur_wake = sf.info(str(wake)).duration
        dur_cmd = sf.info(str(recog)).duration

        # --- serial reference (no prefetch) ---
        model._prepared_enrollment = None
        ms_serial, (a_path, b_path, _, _) = timed(model._extract, wake, recog, text)
        sched_serial = dict(model._last_extract_schedule)
        md5_a, md5_b = md5(a_path), md5(b_path)
        a_ref, _ = sf.read(str(a_path), dtype="float32")
        b_ref, _ = sf.read(str(b_path), dtype="float32")
        serial_a_ms = sched_serial["enrollment_dae_seconds"] * 1000
        serial_b_ms = sched_serial["command_dae_seconds"] * 1000

        # --- prefetch work (what can run while the user speaks the command) ---
        ms_prepare, _ = timed(model.prepare_enrollment, wake, text)
        a_in_prepare = model._last_enrollment_dae_seconds * 1000
        refs_ms = ms_prepare - a_in_prepare

        # --- command ends now: consume the prepared enrollment ---
        ms_after, (a2, b2, _, _) = timed(model._extract, wake, recog, text)
        sched_after = dict(model._last_extract_schedule)
        a_new, _ = sf.read(str(a2), dtype="float32")
        b_new, _ = sf.read(str(b2), dtype="float32")
        a_err = float(np.abs(a_ref - a_new).max()) if a_ref.shape == a_new.shape else None
        b_err = float(np.abs(b_ref - b_new).max()) if b_ref.shape == b_new.shape else None
        same_a = md5(a2) == md5_a
        same_b = md5(b2) == md5_b
        post = {f"{g:.1f}": round(max(0.0, ms_prepare - g * 1000) + ms_after, 1)
                for g in args.gaps}

        item = dict(kind=s["kind"], id=s["id"],
                    dur_wake=round(dur_wake, 2), dur_cmd=round(dur_cmd, 2),
                    serial=dict(extract_ms=round(ms_serial, 1), a_ms=round(serial_a_ms, 1),
                                b_ms=round(serial_b_ms, 1)),
                    prefetch=dict(total_ms=round(ms_prepare, 1), a_ms=round(a_in_prepare, 1),
                                  refs_ms=round(refs_ms, 1)),
                    after=dict(extract_ms=round(ms_after, 1),
                               b_ms=round(sched_after["command_dae_seconds"] * 1000, 1),
                               prefetched=sched_after.get("enrollment_prefetched")),
                    same_a=same_a, same_b=same_b,
                    a_maxerr=None if a_err is None else round(a_err, 6),
                    b_maxerr=None if b_err is None else round(b_err, 6),
                    post_ms=post)

        # --- optional full chain, serial vs prefetched ---
        if do_e2e and s["id"] in e2e_ids and s["kind"] == "pos":
            model._prepared_enrollment = None
            ms_e2e, res = timed(model.infer, wake, recog, text)
            item["e2e"] = dict(serial_ms=round(ms_e2e, 1), text=res["output"],
                               accepted=res["accepted"],
                               presence=round(float(res["presence_probability"]), 4))
            model.prepare_enrollment(wake, text)
            ms_e2e_after, res2 = timed(model.infer, wake, recog, text)
            item["e2e"].update(
                after_ms=round(ms_e2e_after, 1), text2=res2["output"],
                same_text=res2["output"] == res["output"],
                post={f"{g:.1f}": round(max(0.0, ms_prepare - g * 1000) + ms_e2e_after, 1)
                      for g in args.gaps})
        return item

    items = []
    for p in range(args.passes):
        current = []
        for s in samples:
            item = measure(s, do_e2e=(p == args.passes - 1))
            current.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
        if p < args.passes - 1:
            print(f"pass {p + 1} discarded (shape warm-up)", flush=True)
        items = current

    def stats_vals(vals):
        return dict(mean=round(float(np.mean(vals)), 1), p50=round(float(np.median(vals)), 1),
                    min=round(float(np.min(vals)), 1), max=round(float(np.max(vals)), 1))

    def stats(key):
        return stats_vals([i[key] for i in items])

    for i in items:
        i["_serial_total"] = i["serial"]["extract_ms"]
        i["_a"] = i["serial"]["a_ms"]
        i["_b"] = i["serial"]["b_ms"]
        i["_prep"] = i["prefetch"]["total_ms"]
        i["_refs"] = i["prefetch"]["refs_ms"]
        i["_after"] = i["after"]["extract_ms"]
    summary = dict(n=len(items), passes=args.passes, load_seconds=round(load_s, 1),
                   speedup_extract=round(float(np.mean([i["serial"]["extract_ms"] for i in items])) /
                                         float(np.mean([i["after"]["extract_ms"] for i in items])), 2),
                   same_a_all=all(i["same_a"] for i in items),
                   same_b_all=all(i["same_b"] for i in items),
                   a_maxerr_max=max((i["a_maxerr"] or 0.0) for i in items),
                   b_maxerr_max=max((i["b_maxerr"] or 0.0) for i in items))
    summary["serial_extract"] = stats("_serial_total")
    summary["a_ms"] = stats("_a")
    summary["b_ms"] = stats("_b")
    summary["prefetch_total"] = stats("_prep")
    summary["prefetch_refs"] = stats("_refs")
    summary["after_extract"] = stats("_after")
    for g in args.gaps:
        vals = [i["post_ms"][f"{g:.1f}"] for i in items]
        summary[f"post_gap{g:.1f}s"] = stats_vals(vals)
    for i in items:
        for k in ("_serial_total", "_a", "_b", "_prep", "_refs", "_after"):
            i.pop(k, None)

    out = dict(device=args.device, scope="F210 DAE enrollment/command split + prefetch",
               prefetch_presence=os.environ.get("TSASR_PREFETCH_PRESENCE"),
               reuse_dae_cue=os.environ.get("TSASR_REUSE_DAE_CUE"),
               lstm_manifest=args.lstm_manifest, gaps=args.gaps,
               summary=summary, items=items)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
