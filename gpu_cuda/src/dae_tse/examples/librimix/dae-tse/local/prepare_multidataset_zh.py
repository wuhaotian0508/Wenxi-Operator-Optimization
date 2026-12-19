#!/usr/bin/env python3
"""Build unified Chinese KCE manifests from speaker_samples.json files."""
import argparse
import concurrent.futures
import hashlib
import json
import threading
from pathlib import Path

THREAD = threading.local()

def load_vocab(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) >= 2 and f[1].lstrip("-").isdigit():
            out[f[0]] = int(f[1])
    return out

def clean_text(text):
    import re
    import unicodedata
    text = str(text or "").strip()
    text = re.sub(r"\[[^\]]+\]|\(\([^)]*\)\)", "", text)
    text = re.sub(r"\s+", "", text)
    return "".join(c for c in text if unicodedata.category(c)[0] in {"L", "N"})

def g2p(text):
    from g2p_zh_en.g2p_zh_en import G2P
    if not hasattr(THREAD, "g2p"):
        THREAD.g2p = G2P()
    phones = THREAD.g2p.g2p(language="zh-cn", text=text)
    return [str(x).strip() for x in phones if str(x).strip()]

def split_name(dataset, speaker):
    h = int(hashlib.sha1(f"{dataset}:{speaker}".encode()).hexdigest()[:8], 16) % 20
    return "test" if h == 0 else "valid" if h == 1 else "train"

def read_items(dataset, meta_path):
    obj = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    for speaker, entries in obj.items():
        if not isinstance(entries, dict):
            continue
        global_speaker = f"{dataset}_{speaker}"
        for item in entries.values():
            if not isinstance(item, dict) or not item.get("path") or not item.get("text"):
                continue
            wav = Path(item["path"])
            if not wav.exists():
                continue
            text = clean_text(item["text"])
            if not text:
                continue
            yield {"wav": str(wav), "speaker": global_speaker, "text": text,
                   "duration": round(float(item.get("duration", 0.0)), 3),
                   "split": split_name(dataset, str(speaker))}

def process(item):
    try:
        phones = g2p(item["text"])
        if not phones:
            return "empty", None
        return "ok", (item["split"], {"wav": item["wav"], "speaker": item["speaker"],
            "phn_label": phones, "text": item["text"], "duration": item["duration"]})
    except Exception as e:
        return "error", str(e)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--base_vocab", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dataset", action="append", nargs=2, metavar=("NAME", "JSON"))
    args = ap.parse_args()
    vocab = load_vocab(args.base_vocab)
    next_id = max(vocab.values()) + 1
    if not args.dataset:
        ap.error("at least one --dataset NAME speaker_samples.json is required")
    args.output.mkdir(parents=True, exist_ok=True)
    handles = {s: (args.output / f"{s}.jsonl").open("w", encoding="utf-8")
               for s in ("train", "valid", "test")}
    counts = {s: 0 for s in ("train", "valid", "test")}
    speakers = set(); unknown = {}; errors = 0; total = 0
    try:
        for dataset, meta in args.dataset:
            items = list(read_items(dataset, meta))
            if args.limit:
                items = items[:args.limit]
            print(f"{dataset}: candidates={len(items)}", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                for status, result in pool.map(process, items):
                    total += 1
                    if status != "ok":
                        errors += 1; continue
                    split, row = result
                    ids = []; bad = []
                    for p in row["phn_label"]:
                        if p in vocab: ids.append(vocab[p])
                        else: bad.append(p)
                    if bad:
                        for p in bad:
                            unknown[p] = unknown.get(p, 0) + 1
                            if p not in vocab:
                                vocab[p] = next_id
                                next_id += 1
                        ids = [vocab[p] for p in row["phn_label"]]
                    if not ids:
                        errors += 1; continue
                    row["phn_label"] = [ids]
                    handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[split] += 1; speakers.add(row["speaker"])
                    if total % 10000 == 0:
                        print(f"processed={total} written={sum(counts.values())}", flush=True)
    finally:
        for f in handles.values(): f.close()
    summary = {"counts": counts, "total_written": sum(counts.values()), "speakers": len(speakers),
               "errors_or_skipped": errors, "unknown_phone_types": len(unknown),
               "unknown_phone_top": sorted(unknown.items(), key=lambda x: -x[1])[:30],
               "base_vocab": str(args.base_vocab)}
    with (args.output / "phoneme2int.txt").open("w", encoding="utf-8") as f:
        for token, idx in sorted(vocab.items(), key=lambda x: x[1]):
            f.write(f"{token} {idx}\n")
    summary["num_phn_token"] = max(vocab.values()) + 1
    summary["new_phone_types"] = len(vocab) - len(load_vocab(args.base_vocab))
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
