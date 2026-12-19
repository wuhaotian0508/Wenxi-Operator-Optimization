#!/usr/bin/env python3
"""Create a small Chinese KCE manifest from the prepared Emilia 16-kHz data.

This first smoke path uses Chinese characters as tokens.  It is intentionally
dependency-free; replace the tokenizer with pinyin/phonemes after the training
pipeline is verified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path



def read_table(path):
    with open(path, encoding="utf-8") as f:
        return {line.split(maxsplit=1)[0]: line.split(maxsplit=1)[1].strip()
                for line in f if line.strip()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emilia_zh", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max_speakers", type=int, default=100)
    p.add_argument("--max_samples", type=int, default=2000)
    args = p.parse_args()

    root = Path(args.emilia_zh)
    version = next((root / "indices" / "versions").iterdir())
    wav = read_table(version / "wav.scp")
    text = read_table(version / "text")
    utt2spk = read_table(version / "utt2spk")

    selected = []
    speakers = set()
    vocab = set()
    for key, audio_path in wav.items():
        spk = utt2spk.get(key)
        sentence = text.get(key, "").strip()
        if not spk or not sentence or not all(k in text for k in [key]):
            continue
        if spk not in speakers and len(speakers) >= args.max_speakers:
            continue
        speakers.add(spk)
        chars = [c for c in sentence if not c.isspace()]
        if len(chars) < 3:
            continue
        vocab.update(chars)
        selected.append({
            "wav": audio_path,
            "speaker": spk,
            "phn_label": [[c] for c in chars],
        })
        if len(selected) >= args.max_samples:
            break

    if len(selected) < 2:
        raise RuntimeError("not enough Emilia samples selected")
    # KCE's speaker-classification validation head needs validation speakers to
    # exist in the training speaker map. Keep speakers shared here; create a
    # speaker-disjoint split later for the TSE generalization evaluation.
    train, valid = [], []
    for index, item in enumerate(selected):
        (valid if index % 10 == 0 else train).append(item)
    if not valid:
        valid.append(train.pop())
    if not train:
        raise RuntimeError("split produced an empty train set")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    token2id = {token: index for index, token in enumerate(sorted(vocab), start=74)}
    for row in selected:
        row["phn_label"] = [[token2id[word[0]]] for word in row["phn_label"]]

    for name, rows in (("train", train), ("valid", valid)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # IDs 0..70 are the released English IDs; 71/72 are psok/peok and 73 is
    # punk.  Chinese smoke tokens are appended after the existing vocabulary.
    vocab_path = out / "chinese_char2int.txt"
    with vocab_path.open("w", encoding="utf-8") as f:
        for token, index in token2id.items():
            f.write(f"{token}\t{index}\n")
    with (out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump({"train": len(train), "valid": len(valid),
                   "speakers": len(speakers), "num_phn_token": 74 + len(vocab),
                   "tokenizer": "character-smoke"}, f, ensure_ascii=False, indent=2)
    print(f"wrote {len(train)} train / {len(valid)} valid samples")
    print(f"speakers={len(speakers)} vocab={len(vocab)} num_phn_token={74 + len(vocab)}")


if __name__ == "__main__":
    main()
