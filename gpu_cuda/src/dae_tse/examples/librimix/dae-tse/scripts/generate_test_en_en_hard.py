#!/usr/bin/env python3
"""Mine five English-English attention-hard mixtures and run DAE-TSE."""
import json, random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from wesep.bin.train_joint_bilingual import load_model_and_backbone, align_target_interferer

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path('/root/sj-tmp/data/LibriSpeech_train_clean_100_kce/train.jsonl')
CKPT = ROOT / 'ckpt/fullft_bi_snr_m5_p3_gpu56_v2/checkpoint_step_40000.pt'
OUT = ROOT / 'demo/en_en_attention_hard_5'
SR = 16000


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
def read_wav(path):
    wav, sr = sf.read(str(path), dtype='float32', always_2d=True)
    if sr != SR:
        raise ValueError(f'{path}: expected {SR} Hz, got {sr}')
    return torch.from_numpy(wav.mean(axis=1))



def fit(x, n, rng):
    if x.numel() >= n:
        start = rng.randrange(x.numel() - n + 1)
        return x[start:start+n].clone()
    return torch.nn.functional.pad(x, (0, n-x.numel()))


def path_score(a):
    k, t = a.shape
    dp = np.full((k, t), -np.inf, dtype=np.float64)
    dp[0] = a[0]
    for i in range(1, k):
        best = -np.inf
        for j in range(t):
            if j:
                best = max(best, dp[i-1, j-1])
            dp[i, j] = best + float(a[i, j])
    return float(np.max(dp[-1]) / k)


def main():
    rng = random.Random(20260828)
    all_rows = rows(MANIFEST)
    ns = SimpleNamespace(
        config=str(ROOT/'examples/librimix/dae-tse/exp/backbone/config.yaml'),
        kce_checkpoint=str(ROOT/'ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt'),
        kce_model_config=str(ROOT/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml'),
        kce_frontend_config=str(ROOT/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml'),
        backbone_checkpoint=str(CKPT), unfreeze_kce=False)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model, _ = load_model_and_backbone(ns)
    model.to(device).eval()

    def attention(wav, ids):
        kw = torch.tensor([[71] + ids + [72]], dtype=torch.long, device=device)
        kl = torch.tensor([kw.shape[1]], dtype=torch.long, device=device)
        with torch.inference_mode():
            _, _, pack = model.asr_encoder(wav[None].to(device), [kw, kl],
                                            return_attention=True, attn_layer=-1)
        return pack['attention'][0].detach().cpu().numpy().T

    candidates = []
    for _ in range(160):
        target = all_rows[rng.randrange(len(all_rows))]
        choices = [x for x in all_rows if x.get('speaker') != target.get('speaker')]
        interferer = choices[rng.randrange(len(choices))]
        labels = target.get('phn_label', [])
        if len(labels) < 2:
            continue
        nword = min(rng.randint(2, 4), len(labels))
        start = rng.randrange(len(labels)-nword+1)
        ids = [int(p) for group in labels[start:start+nword] for p in group]
        if not ids:
            continue
        tw = read_wav(target['wav'])
        iw = fit(read_wav(interferer['wav']), tw.numel(), rng)
        at = attention(tw, ids)
        ai = attention(iw, ids)
        delta = path_score(at) - path_score(ai)
        candidates.append((delta, target, interferer, tw, iw, ids, ' '.join(target.get('text','').split()[start:start+nword])))
    candidates.sort(key=lambda x: x[0])
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (delta, target, interferer, tw, iw, ids, keyword) in enumerate(candidates[:5], 1):
        rng_i = random.Random(9100+i)
        tw, iw = align_target_interferer(tw, iw, rng_i)
        tr = tw.pow(2).mean().sqrt().clamp_min(1e-6)
        ir = iw.pow(2).mean().sqrt().clamp_min(1e-6)
        sir = rng_i.uniform(-5.0, 2.0)
        iw = iw * (tr / ir) * 10**(-sir/20)
        mix = tw + iw
        peak = max(float(mix.abs().max()), float(tw.abs().max()), float(iw.abs().max()), 1.0)
        if peak > .95:
            tw, iw, mix = tw*.95/peak, iw*.95/peak, mix*.95/peak
        kw = torch.tensor([[71] + ids + [72]], dtype=torch.long, device=device)
        kl = torch.tensor([kw.shape[1]], dtype=torch.long, device=device)
        with torch.inference_mode():
            est, _ = model(mix[None].to(device), torch.zeros(1, 1, device=device),
                           {'data_type':'TC-ASR', 'data':{'kw_label':kw, 'kw_len':kl}})
        est = est.squeeze(0).cpu().float()
        stem = f'en_en_hard_{i:02d}'
        paths = {}
        for name, wav in [('target_clean',tw), ('interferer_clean',iw), ('mix',mix), ('estimate',est)]:
            path = OUT / f'{stem}_{name}.wav'; sf.write(path, wav.numpy(), SR); paths[name] = str(path)
        records.append({'id': stem, 'target_language':'en', 'interferer_language':'en',
                        'keyword':keyword, 'keyword_ids':ids, 'delta_path':delta, 'sir_db':sir,
                        'target_text':target.get('text',''), 'target_speaker':target.get('speaker'),
                        'interferer_speaker':interferer.get('speaker'), **paths})
        print(f'{stem} delta_path={delta:+.4f} keyword={keyword}', flush=True)
    (OUT/'metadata.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records), encoding='utf-8')
    print(f'wrote {len(records)} to {OUT}')


if __name__ == '__main__':
    main()
