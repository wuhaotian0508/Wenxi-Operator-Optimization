#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g2p_zh_en.g2p_zh_en import G2P
from g2p_en import G2p
from wesep.bin.train_joint_bilingual import load_model_and_backbone

IDS = [2694, 2671, 2691, 2788, 2826, 2751, 2715, 2734]
DIRS = {2694:'pos_001058', 2671:'pos_001035', 2691:'pos_001055',
        2788:'pos_001152', 2826:'pos_001190', 2751:'pos_001115',
        2715:'pos_001079', 2734:'pos_001098'}

def vocab(path):
    d = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        p = line.split()
        if len(p) >= 2 and p[1].lstrip('-').isdigit(): d[p[0]] = int(p[1])
    return d

def read(path):
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(1).astype(np.float32)
    if sr != 16000: raise ValueError(f'{path}: expected 16 kHz, got {sr}')
    return x

def crop(x, n):
    if len(x) >= n: return x[:n]
    return np.pad(x, (0, n-len(x)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT/'demo/testa_kce_attention_8')
    ap.add_argument('--device', default='cuda:4')
    ap.add_argument('--attn-layer', type=int, default=-1)
    ap.add_argument('--checkpoint', type=Path, default=ROOT/'ckpt/fullft_bi_snr_m5_p3_gpu56_v2/checkpoint_step_40000.pt')
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    vp = Path('/root/sj-tmp/data/Chinese_multi_manifest/phoneme2int.txt')
    v = vocab(vp); gz, ge = G2P(), G2p()
    from types import SimpleNamespace
    ns = SimpleNamespace(config=str(ROOT/'examples/librimix/dae-tse/exp/backbone/config.yaml'),
        kce_checkpoint=str(ROOT/'ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt'),
        kce_model_config=str(ROOT/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml'),
        kce_frontend_config=str(ROOT/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml'),
        backbone_checkpoint=str(args.checkpoint), unfreeze_kce=False)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model, _ = load_model_and_backbone(ns); model.to(device).eval()
    rows = []
    for sid in IDS:
        d = DIRS[sid]; meta = json.loads((Path('/root/sj-tmp/binghao.cai/TESTA/pos')/d/'metadata.json').read_text())
        text = meta['enrollment_text']
        phones = gz.g2p(language='zh-cn', text=text) if any('\u4e00' <= c <= '\u9fff' for c in text) else ge(text)
        phones = [str(x).strip() for x in phones if str(x).strip()]
        missing = [p for p in phones if p not in v]
        if missing: raise ValueError(f'{sid} unknown phones: {missing}')
        kw = torch.tensor([[71] + [v[p] for p in phones] + [72]], dtype=torch.long, device=device)
        kl = torch.tensor([kw.shape[1]], dtype=torch.long, device=device)
        mix = read(Path('/root/sj-tmp/binghao.cai/TESTA/pos')/d/'enrollment.wav')
        target = crop(read(Path('/root/sj-tmp/data/test_sets/datasetA/pos')/f'kws_{sid}.wav'), len(mix))
        # Least-squares removal of clean target; residual is the actual interferer/noise proxy.
        alpha = float(np.dot(mix, target) / (np.dot(target, target) + 1e-8))
        residual = mix - alpha * target
        signals = {'mixed_enrollment': mix, 'target_clean_keyword': target, 'interferer_residual': residual}
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
        summary = {'id': sid, 'sample_key': meta['sample_key'], 'keyword': text, 'phones': phones,
                   'target_projection_scale': alpha, 'checkpoint': str(args.checkpoint), 'layers': {}}
        for ax, (name, wav) in zip(axes, signals.items()):
            wb = torch.from_numpy(wav).unsqueeze(0).to(device)
            with torch.inference_mode():
                _, _, pack = model.asr_encoder(wb, [kw, kl], return_attention=True, attn_layer=args.attn_layer)
            a = pack['attention'][0].numpy()
            # Per-speech-frame attention mass over keyword positions.
            mass = a.sum(axis=1); peak = int(np.argmax(mass)); centroid = float((np.arange(len(mass))*mass).sum()/(mass.sum()+1e-8))
            summary['layers'][name] = {'shape': list(a.shape), 'mean': float(a.mean()), 'max': float(a.max()),
                                       'frame_mass_peak': peak, 'frame_centroid': centroid,
                                       'peak_time_s': peak * float(pack['frame_shift_s'])}
            im = ax.imshow(a.T, aspect='auto', origin='lower', interpolation='nearest', cmap='magma')
            ax.set_title(f'{name} | T={a.shape[0]}, K={a.shape[1]} | peak={peak*pack["frame_shift_s"]:.2f}s')
            ax.set_ylabel('keyword phone position'); ax.set_xlabel('speech frame (10 ms)')
            fig.colorbar(im, ax=ax, fraction=.015, pad=.01)
        fig.suptitle(f'testA {sid} | keyword: {text} | Attend layer {pack["layer_idx"]}')
        fig.savefig(args.out/f'{sid}_attention.png', dpi=160); plt.close(fig)
        sf.write(args.out/f'{sid}_mixed_enrollment.wav', mix, 16000, subtype='PCM_16')
        sf.write(args.out/f'{sid}_target_clean_keyword.wav', target, 16000, subtype='PCM_16')
        sf.write(args.out/f'{sid}_interferer_residual_proxy.wav', residual, 16000, subtype='PCM_16')
        rows.append(summary); print(f'{sid}: {text} done', flush=True)
    (args.out/'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__': main()
