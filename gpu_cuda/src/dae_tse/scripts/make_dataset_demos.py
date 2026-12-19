#!/usr/bin/env python3
"""Make short listening demos from each Chinese dataset in new_train_data."""
import json
import random
import subprocess
from pathlib import Path

ROOT = Path('/root/sj-tmp/data/new_train_data')
OUT = Path(__file__).resolve().parents[1] / 'demo' / 'new_data'
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    'AISHELL-2019A-EVAL', 'MDSC', 'RAMC', 'SynTTS',
    'aishell2-ios', 'aishell2-ios-wake4-split',
]

def load_meta(root):
    for p in root.glob('speaker_samples.json'):
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        by_path = {}
        for speaker in obj.values():
            if not isinstance(speaker, dict):
                continue
            for item in speaker.values():
                if isinstance(item, dict) and item.get('path'):
                    by_path[str(Path(item['path']).resolve())] = item
        return by_path
    return {}

def speaker_key(dataset, path):
    rel = path.relative_to(ROOT / dataset).parts
    if dataset == 'aishell2-ios':
        return rel[2] if len(rel) > 2 else rel[0]
    if dataset == 'SynTTS':
        try:
            return rel[rel.index('audio_by_speaker') + 1]
        except ValueError:
            return rel[0]
    if dataset == 'MDSC':
        try:
            return rel[rel.index('unified_train_data') + 1]
        except ValueError:
            return rel[0]
    return rel[0]

def choose(dataset, files):
    # Prefer different speakers so the demo reflects dataset diversity.
    files = list(files)
    random.SystemRandom().shuffle(files)
    chosen, seen = [], set()
    for f in files:
        s = speaker_key(dataset, f)
        if s not in seen:
            chosen.append(f); seen.add(s)
        if len(chosen) == 5:
            return chosen
    for f in files:
        if f not in chosen:
            chosen.append(f)
        if len(chosen) == 5:
            break
    return chosen

def main():
    manifest = []
    for dataset in DATASETS:
        root = ROOT / dataset
        files = sorted(root.rglob('*.wav'))
        if not files:
            continue
        meta = load_meta(root)
        for idx, src in enumerate(choose(dataset, files), 1):
            dataset_out = OUT / dataset
            dataset_out.mkdir(parents=True, exist_ok=True)
            dst = dataset_out / f'{dataset}_{idx:02d}.wav'
            # Keep the first 10 seconds; normalize only format, not loudness.
            subprocess.run([
                'sox', str(src), '-c', '1', '-r', '16000', str(dst),
                'trim', '0', '10'
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            info = meta.get(str(src.resolve()), {})
            manifest.append({
                'dataset': dataset,
                'index': idx,
                'demo': str(dst),
                'source': str(src),
                'speaker': speaker_key(dataset, src),
                'text': info.get('text', ''),
                'source_duration': info.get('duration'),
            })
    (OUT / 'metadata.jsonl').write_text(
        ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in manifest)
    )
    print(f'created {len(manifest)} demos in {OUT}')
    for x in manifest:
        print(f"{x['dataset']}\t{x['index']}\t{x['speaker']}\t{x['text']}\t{x['demo']}")

if __name__ == '__main__':
    main()
