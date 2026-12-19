#!/usr/bin/env python3
"""Generate readable Chinese/English keyword examples from KCE manifests."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def read_vocab(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1].isdigit():
            out[int(fields[1])] = fields[0]
    return out


def make_zh(row, rng, vocab):
    phones = row["phn_label"][0]
    n = min(rng.randint(8, 20), len(phones))
    start = rng.randint(0, max(0, len(phones) - n))
    ids = phones[start:start + n]
    return {"language": "zh", "wav": row["wav"], "speaker": row["speaker"],
            "text": row.get("text", ""), "keyword_phn_ids": ids,
            "keyword_phones": [vocab.get(i, f"<id:{i}>") for i in ids],
            "keyword_length": len(ids)}


def make_en(row, rng, vocab):
    words = row.get("text", "").split()
    labels = row["phn_label"]
    n = min(rng.randint(2, 6), len(words))
    start = rng.randint(0, max(0, len(words) - n))
    ids = [p for group in labels[start:start + n] for p in group]
    return {"language": "en", "wav": row["wav"], "speaker": row["speaker"],
            "text": row.get("text", ""), "keyword_text": " ".join(words[start:start + n]),
            "keyword_phn_ids": ids,
            "keyword_phones": [vocab.get(i, f"<id:{i}>") for i in ids],
            "keyword_length": len(ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zh_manifest", required=True, type=Path)
    ap.add_argument("--en_manifest", required=True, type=Path)
    ap.add_argument("--zh_vocab", required=True, type=Path)
    ap.add_argument("--en_vocab", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    zh_vocab, en_vocab = read_vocab(args.zh_vocab), read_vocab(args.en_vocab)
    zh_rows, en_rows = read_rows(args.zh_manifest), read_rows(args.en_manifest)
    rng.shuffle(zh_rows)
    rng.shuffle(en_rows)
    rows = [make_zh(x, rng, zh_vocab) for x in zh_rows[:5]]
    rows += [make_en(x, rng, en_vocab) for x in en_rows[:5]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    txt = []
    for i, x in enumerate(rows, 1):
        txt.append(f"[{i}] {x['language'].upper()} speaker={x['speaker']}")
        txt.append(f"audio: {x['wav']}")
        txt.append(f"full: {x['text']}")
        txt.append(f"keyword: {x.get('keyword_text', '（中文音素片段）')}")
        txt.append(f"keyword_length: {x['keyword_length']}")
        txt.append(f"keyword_phones: {' '.join(x['keyword_phones'])}")
        txt.append(f"keyword_ids: {x['keyword_phn_ids']}\n")
    args.output.with_suffix(".txt").write_text("\n".join(txt), encoding="utf-8")
    print(f"wrote {len(rows)} examples to {args.output} and {args.output.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
