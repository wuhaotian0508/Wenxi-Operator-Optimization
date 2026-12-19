#!/usr/bin/env python3
import argparse, json, re
from pathlib import Path
import numpy as np
import soundfile as sf


def norm(s):
    return "".join(re.findall(r"[a-z0-9\u3400-\u9fff]+", str(s or "").lower()))


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def keyword_cer(kw, hyp):
    if not kw: return 1.0
    if not hyp: return 1.0
    lengths = range(max(1, len(kw) - 2), len(kw) + 3)
    best = len(kw) + len(hyp)
    for n in lengths:
        if n >= len(hyp):
            best = min(best, edit(kw, hyp))
        else:
            best = min(best, *(edit(kw, hyp[i:i+n]) for i in range(len(hyp)-n+1)))
    return best / len(kw)


def audio_stats(path):
    x, sr = sf.read(path, always_2d=True)
    x = x.astype(np.float64).mean(1)
    if not len(x): return {"duration": 0, "rms": 0, "peak": 0, "silence_ratio": 1, "clip_ratio": 0, "voiced_ratio": 0}
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    peak = float(np.max(np.abs(x)))
    frame = max(1, int(sr * 0.02))
    n = len(x) // frame
    e = np.sqrt(np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12) if n else np.array([rms])
    threshold = max(1e-4, rms * 0.08)
    voiced = e >= threshold
    return {"duration": len(x) / sr, "rms": rms, "peak": peak,
            "silence_ratio": float(1 - voiced.mean()), "clip_ratio": float((np.abs(x) >= 0.999).mean()),
            "voiced_ratio": float(voiced.mean())}


def aggregate(rows, split):
    part = rows if split == "all" else [r for r in rows if r.get("split") == split]
    pos = [r for r in part if r.get("target_present")]
    neg = [r for r in part if not r.get("target_present")]
    out = {"split": split, "n": len(part), "positive_n": len(pos), "negative_n": len(neg)}
    for kind in ("raw", "estimate"):
        hit = lambda r: bool(r[f"keyword_hit_{kind}"])
        tp, fn, fp, tn = sum(hit(r) for r in pos), sum(not hit(r) for r in pos), sum(hit(r) for r in neg), sum(not hit(r) for r in neg)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        out.update({f"{kind}_tp": tp, f"{kind}_fn": fn, f"{kind}_fp": fp, f"{kind}_tn": tn,
                    f"{kind}_recall": recall, f"{kind}_precision": precision,
                    f"{kind}_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
                    f"{kind}_false_alarm_rate": fp / (fp + tn) if fp + tn else 0})
        if pos:
            cer = [r[f"keyword_cer_{kind}"] for r in pos]
            out[f"{kind}_keyword_cer_mean"] = float(np.mean(cer))
            out[f"{kind}_keyword_cer_median"] = float(np.median(cer))
    for kind in ("raw", "estimate"):
        for metric in ("rms", "peak", "silence_ratio", "voiced_ratio", "clip_ratio"):
            vals = [r[f"{kind}_{metric}"] for r in part]
            out[f"{kind}_{metric}_mean"] = float(np.mean(vals)) if vals else 0
            out[f"{kind}_{metric}_median"] = float(np.median(vals)) if vals else 0
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.input.read_text(encoding="utf-8").splitlines() if x.strip()]
    scored = []
    for r in rows:
        kw = norm(r.get("enrollment_text")); item = dict(r)
        for kind, text, wav in (("raw", r.get("asr_raw", ""), r["raw_copy"]), ("estimate", r.get("asr_estimate", ""), r["estimate"])):
            hyp = norm(text); item[f"keyword_cer_{kind}"] = keyword_cer(kw, hyp); item[f"keyword_hit_{kind}"] = kw in hyp
            st = audio_stats(wav)
            for k, v in st.items(): item[f"{kind}_{k}"] = v
        scored.append(item)
    args.out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in scored) + "\n", encoding="utf-8")
    summary = {s: aggregate(scored, s) for s in ("all", "pos", "neg")}
    (args.out.with_name("metrics_summary.json")).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for s, x in summary.items(): print(json.dumps(x, ensure_ascii=False))


if __name__ == "__main__": main()
