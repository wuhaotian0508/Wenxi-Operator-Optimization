#!/usr/bin/env python3
"""Prepare MagicData-RAMC for the KCE trainer.

The released RAMC audio is already 16-kHz mono.  This script cuts the
time-aligned utterances to FLAC and writes KCE JSONL manifests.  Chinese
phonemes are produced by the ``g2p_zh_en`` package; the original English
phoneme IDs are preserved and new tokens are appended to that vocabulary.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import subprocess
import threading
import unicodedata
import wave
from pathlib import Path


SPECIAL = re.compile(r"\[[^\]]+\]|\(\([^)]*\)\)")


def read_vocab(path: Path):
    token_to_id = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1].lstrip("-").isdigit():
            token_to_id[fields[0]] = int(fields[1])
    if not token_to_id:
        raise RuntimeError(f"empty phoneme vocabulary: {path}")
    return token_to_id


def split_name(name: str) -> str:
    # Keep a conversation in one split to prevent segment leakage.
    value = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) % 18
    return "test" if value < 2 else "valid" if value == 2 else "train"


def clean_text(text: str) -> str:
    text = SPECIAL.sub("", text).replace("<NOISE>", "").strip()
    text = re.sub(r"\s+", "", text)
    # g2p_zh_en routes punctuation-only fragments through its English G2P;
    # remove punctuation here because KCE consumes phoneme IDs, not prosody.
    return "".join(c for c in text if unicodedata.category(c)[0] in {"L", "N"})


_THREAD = threading.local()


def process_task(task):
    """Run G2P and ffmpeg for one utterance in a worker thread."""
    from g2p_zh_en.g2p_zh_en import G2P
    if not hasattr(_THREAD, "g2p"):
        _THREAD.g2p = G2P()
    wav_path, output_wav, split, speaker, text, start, end = task
    try:
        phones = [str(x) for x in _THREAD.g2p.g2p(language="zh-cn", text=text)
                  if str(x).strip()]
    except Exception:
        return "g2p_error", None
    if not phones:
        return "empty_g2p", None
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    # RAMC is already 16-kHz mono PCM.  Frame-level WAV slicing avoids
    # launching one ffmpeg process per utterance (there are ~200k utterances).
    try:
        with wave.open(str(wav_path), "rb") as source:
            source.setpos(max(0, int(start * 16000)))
            frames = source.readframes(max(1, int((end - start) * 16000)))
            params = source.getparams()
        with wave.open(str(output_wav), "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(params.sampwidth)
            target.setframerate(16000)
            target.writeframes(frames)
    except Exception:
        output_wav.unlink(missing_ok=True)
        return "wav_error", None
    return "ok", (split, {"wav": str(output_wav), "speaker": speaker,
                          "phn_label": [phones], "text": text,
                          "duration": round(end - start, 3)}, phones)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ramc_root", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--base_vocab", required=True, type=Path)
    ap.add_argument("--max_files", type=int, default=0)
    ap.add_argument("--max_segments", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min_duration", type=float, default=0.35)
    ap.add_argument("--max_duration", type=float, default=30.0)
    args = ap.parse_args()

    wav_dir = args.ramc_root / "WAV"
    txt_dir = args.ramc_root / "TXT"
    txt_files = sorted(txt_dir.rglob("*.txt"))
    if args.max_files:
        txt_files = txt_files[: args.max_files]
    if not txt_files:
        raise FileNotFoundError(f"no TXT files under {txt_dir}")

    out_audio = args.output / "audio_16k"
    out_audio.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "valid": [], "test": []}
    token_set = set()
    speakers = set()
    skipped = {}
    tasks = []
    for txt_path in txt_files:
        wav_path = wav_dir / (txt_path.stem + ".wav")
        if not wav_path.exists():
            skipped["missing_wav"] = skipped.get("missing_wav", 0) + 1
            continue
        try:
            with wave.open(str(wav_path), "rb") as wav_info:
                channels = wav_info.getnchannels()
                sr = wav_info.getframerate()
                frames = wav_info.getnframes()
        except Exception:
            skipped["bad_wav"] = skipped.get("bad_wav", 0) + 1
            continue
        if channels != 1 or sr != 16000:
            skipped["not_16k_mono"] = skipped.get("not_16k_mono", 0) + 1
            continue

        split = split_name(txt_path.name)
        for index, line in enumerate(txt_path.read_text(encoding="utf-8").splitlines()):
            fields = line.split("\t", 3)
            if len(fields) != 4:
                skipped["bad_line"] = skipped.get("bad_line", 0) + 1
                continue
            match = re.match(r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", fields[0])
            speaker, text = fields[1].strip(), clean_text(fields[3])
            if not match or not speaker or speaker == "G00000000" or not text:
                skipped["invalid_text"] = skipped.get("invalid_text", 0) + 1
                continue
            start, end = float(match.group(1)), float(match.group(2))
            duration = end - start
            if duration < args.min_duration or duration > args.max_duration or end <= start:
                skipped["duration"] = skipped.get("duration", 0) + 1
                continue
            rel = Path(speaker) / f"{txt_path.stem}_{index:06d}.wav"
            tasks.append((wav_path, out_audio / rel, split, speaker, text, start, end))

    if args.max_segments:
        tasks = tasks[:args.max_segments]
    made = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for status, result in pool.map(process_task, tasks):
            if status != "ok":
                skipped[status] = skipped.get(status, 0) + 1
                continue
            split, row, phones = result
            rows[split].append(row)
            token_set.update(phones)
            speakers.add(row["speaker"])
            made += 1
            if made % 1000 == 0:
                print(f"processed={made}/{len(tasks)}", flush=True)

    token_to_id = read_vocab(args.base_vocab)
    next_id = max(token_to_id.values()) + 1
    for token in sorted(token_set):
        if token not in token_to_id:
            token_to_id[token] = next_id
            next_id += 1
    for split_rows in rows.values():
        for row in split_rows:
            row["phn_label"] = [[token_to_id[p] for p in row["phn_label"][0]]]

    args.output.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for row in split_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output / "phoneme2int.txt").open("w", encoding="utf-8") as f:
        for token, idx in sorted(token_to_id.items(), key=lambda x: x[1]):
            f.write(f"{token} {idx}\n")
    summary = {"train": len(rows["train"]), "valid": len(rows["valid"]),
               "test": len(rows["test"]), "speakers": len(speakers),
               "num_phn_token": max(token_to_id.values()) + 1,
               "tokenizer": "g2p_zh_en(language=zh-cn)", "skipped": skipped}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
