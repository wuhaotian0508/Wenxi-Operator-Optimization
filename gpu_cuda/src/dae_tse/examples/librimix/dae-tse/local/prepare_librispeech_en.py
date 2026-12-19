#!/usr/bin/env python3
"""Create KCE manifests for LibriSpeech train-clean-100."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from text2phoneme import Text2Phoneme


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--librispeech_root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--phoneme_map", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=None)
    args = ap.parse_args()

    converter = Text2Phoneme(str(args.phoneme_map),
                             str(args.lexicon) if args.lexicon else None)
    rows = {"train": [], "valid": []}
    skipped = 0
    for trans_path in sorted(args.librispeech_root.rglob("*.trans.txt")):
        speaker = trans_path.parts[-3]
        for line in trans_path.read_text(encoding="utf-8").splitlines():
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                skipped += 1
                continue
            utt, text = fields
            audio = trans_path.parent / f"{utt}.flac"
            if not audio.exists():
                skipped += 1
                continue
            try:
                converted = converter.convert(text)
            except Exception as exc:
                if skipped < 3:
                    print(f"convert error for {utt}: {type(exc).__name__}: {exc}", flush=True)
                skipped += 1
                continue
            phn_label = [x for x in converted["phn_label"] if x]
            if not phn_label:
                skipped += 1
                continue
            # Keep every speaker in train; valid is an utterance-level check
            # and uses the same speaker map required by the KCE CE head.
            bucket = int(hashlib.sha1(utt.encode()).hexdigest()[:8], 16) % 100
            split = "valid" if bucket < 2 else "train"
            rows[split].append({
                "wav": str(audio),
                "speaker": f"en_{speaker}",
                "phn_label": phn_label,
                "text": text,
            })

    args.output.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for row in split_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"train": len(rows["train"]), "valid": len(rows["valid"]),
               "speakers": len({r["speaker"] for v in rows.values() for r in v}),
               "skipped": skipped, "tokenizer": "g2p_en.Text2Phoneme"}
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
