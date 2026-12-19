#!/usr/bin/env python3
"""Select and convert approximately N hours of Emilia English audio to 16-kHz FLAC.

The source metadata is streamed because it is several GB. Source audio is read
by tar offset and decoded through ffmpeg; the original tar files are untouched.
"""
import argparse, csv, hashlib, json, os, subprocess, sys
from pathlib import Path


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--metadata", default=None, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--hours", type=float, default=300.0)
    p.add_argument("--min-dnsmos", type=float, default=3.0)
    p.add_argument("--min-duration", type=float, default=1.0)
    p.add_argument("--max-duration", type=float, default=30.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--speakers", type=int, default=40000)
    p.add_argument("--min-per-speaker", type=int, default=2)
    p.add_argument("--max-per-speaker", type=int, default=8)
    p.add_argument("--stage", choices=["select", "convert", "all"], default="all")
    return p.parse_args()


def metadata_path(a):
    return a.metadata or (a.root / "metadata/dataset_metadata.jsonl")


def good(x, a):
    return (x.get("language", "").lower() == "en"
            and a.min_duration <= float(x.get("duration", 0)) <= a.max_duration
            and float(x.get("dnsmos", 0)) >= a.min_dnsmos)


def select(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    selected = out / "selected.jsonl"
    target = a.hours * 3600.0
    speakers = {}
    total_seen = total_good = 0
    with metadata_path(a).open(encoding="utf-8") as f:
        for line in f:
            total_seen += 1
            x = json.loads(line)
            if good(x, a):
                total_good += 1
                bucket = speakers.setdefault(x["speaker"], [])
                if len(bucket) < a.max_per_speaker: bucket.append(x)
    speaker_ids = sorted(speakers, key=lambda s: hashlib.sha1(s.encode()).hexdigest())[:a.speakers]
    first = [x for s in speaker_ids for x in sorted(speakers[s], key=lambda z: z["id"])[:a.min_per_speaker]]
    chosen, seconds, used = [], 0.0, set()
    speaker_counts = {}
    for x in first:
        if target > 0 and seconds + float(x["duration"]) > target:
            continue
        chosen.append(x); used.add(x["id"]); speaker_counts[x["speaker"]] = speaker_counts.get(x["speaker"], 0) + 1; seconds += float(x["duration"])
    if target <= 0 or seconds < target:
        with metadata_path(a).open(encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                if not good(x, a) or x["speaker"] not in speaker_ids or x["id"] in used or speaker_counts.get(x["speaker"], 0) >= a.max_per_speaker:
                    continue
                # Stable pseudo-random order avoids selecting only adjacent shards.
                key = hashlib.sha1(x["id"].encode()).hexdigest()
                x["_key"] = key
                chosen.append(x); used.add(x["id"]); speaker_counts[x["speaker"]] = speaker_counts.get(x["speaker"], 0) + 1; seconds += float(x["duration"])
                if target > 0 and seconds >= target:
                    break
    chosen.sort(key=lambda x: x["id"])
    with selected.open("w", encoding="utf-8") as f:
        for x in chosen:
            x.pop("_key", None)
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    summary = {"target_hours": a.hours, "selected_hours": seconds / 3600,
               "selected_files": len(chosen), "speakers": len({x['speaker'] for x in chosen}),
               "min_per_speaker": a.min_per_speaker, "filtered_total": total_good, "metadata_rows": total_seen}
    (out / "selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def decode_one(x, root, out_audio):
    uid = x["id"]
    dst = out_audio / (uid + ".flac")
    if dst.exists() and dst.stat().st_size > 0:
        return uid, str(dst), "exists"
    tar = root / x["audio_tar"]
    with tar.open("rb") as f:
        f.seek(int(x["audio_offset"]))
        data = f.read(int(x["audio_length"]))
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "mp3", "-i", "pipe:0",
           "-ac", "1", "-ar", "16000", "-c:a", "flac", "-f", "flac", "pipe:1"]
    r = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True)
    tmp = dst.with_suffix(".tmp.flac")
    tmp.write_bytes(r.stdout)
    tmp.replace(dst)
    return uid, str(dst), "new"


def convert(a):
    import concurrent.futures
    selected = a.out / "selected.jsonl"
    audio = a.out / "audio_16k"
    audio.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in selected.open(encoding="utf-8") if x.strip()]
    manifest = a.out / "dataset_manifest_16k.csv"
    fields = ["uid", "wav", "speaker", "text", "duration", "language", "sample_rate"]
    done = 0
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
            jobs = [ex.submit(decode_one, x, a.root, audio) for x in rows]
            for job, x in zip(jobs, rows):
                uid, path, status = job.result(); done += 1
                w.writerow({"uid": uid, "wav": path, "speaker": x["speaker"],
                            "text": x.get("text", "").strip(), "duration": x["duration"],
                            "language": "en", "sample_rate": 16000})
                if done % 1000 == 0: print(f"converted {done}/{len(rows)}", flush=True)
    print(f"wrote {done} files to {audio}")


if __name__ == "__main__":
    a = args()
    if a.stage in ("select", "all"): select(a)
    if a.stage in ("convert", "all"): convert(a)
