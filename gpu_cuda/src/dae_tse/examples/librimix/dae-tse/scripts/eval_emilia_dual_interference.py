#!/usr/bin/env python3
"""Evaluate DAE-TSE with paired clean references on synthetic Emilia mixtures."""
import argparse, json, random, subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from g2p_zh_en.g2p_zh_en import G2P
from g2p_en import G2p
from wesep.bin.train_joint_bilingual import load_model_and_backbone

SR = 16000

def load_audio(path, en_tar_root=None, cache_dir=None, en_index=None):
    path=Path(path)
    if not path.exists() and en_tar_root and path.name.startswith('EN_'):
        block=path.stem.split('_')[1]
        archive=Path(en_tar_root)/f'EN-{block}0.tar'
        member=path.stem+'.bin'
        if en_index and member in en_index: archive=Path(en_index[member])
        if not archive.exists(): raise FileNotFoundError(path)
        cache_dir=Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True)
        wav_cache=cache_dir/(path.stem+'.wav')
        if not wav_cache.exists():
            raw=cache_dir/(path.stem+'.bin')
            if not raw.exists():
                with raw.open('wb') as f: subprocess.run(['tar','-xOf',str(archive),member],stdout=f,check=True)
            subprocess.run(['sox','-t','mp3',str(raw),'-r','16000',str(wav_cache)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        path=wav_cache
    x, sr = sf.read(str(path), always_2d=True)
    x = x.astype(np.float32).mean(1)
    if sr != SR:
        x = resample_poly(x, SR, sr).astype(np.float32)
    return torch.from_numpy(x)

def fit(x, n, rng):
    if x.numel() >= n:
        start = rng.randrange(max(1, x.numel() - n + 1))
        return x[start:start+n].clone()
    return torch.nn.functional.pad(x, (0, n - x.numel()))

def rms(x):
    return x.pow(2).mean().sqrt().clamp_min(1e-7)

def sisdr(est, ref):
    n = min(est.numel(), ref.numel()); est, ref = est[:n], ref[:n]
    est = est - est.mean(); ref = ref - ref.mean()
    proj = (est * ref).sum() / (ref.pow(2).sum() + 1e-8) * ref
    noise = est - proj
    return float(10 * torch.log10((proj.pow(2).sum()+1e-8) / (noise.pow(2).sum()+1e-8)))

def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]

def read_vocab(path):
    out = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        f = line.split()
        if len(f) >= 2 and f[1].lstrip('-').isdigit(): out[f[0]] = int(f[1])
    return out

def read_noise(path):
    out=[]
    for line in Path(path).read_text(errors='ignore').splitlines():
        f=line.split()
        if len(f)>=2 and Path(f[-1]).exists(): out.append(f[-1])
    return out

def choose_keyword(item, lang, rng, gzh, gen, vocab, native=False):
    text=item.get('text','').strip()
    if native:
        groups=item['phn_label']; n=min(rng.randint(2,4),len(groups)); start=rng.randrange(len(groups)-n+1)
        if lang=='zh':
            chars=[c for c in text if '\u4e00' <= c <= '\u9fff']; kw=''.join(chars[start:start+n])
        else:
            words=text.split(); kw=' '.join(words[start:start+n])
        return kw,[int(p) for g in groups[start:start+n] for p in g]
    if lang == 'zh':
        chars=[c for c in text if '\u4e00' <= c <= '\u9fff']
        if len(chars) < 2: raise ValueError('Chinese text too short')
        n=min(rng.randint(2,4),len(chars)); start=rng.randrange(len(chars)-n+1)
        kw=''.join(chars[start:start+n])
        phones=[str(p).strip() for p in gzh.g2p(language='zh-cn', text=kw) if str(p).strip()]
    else:
        words=text.split()
        if len(words)<2: raise ValueError('English text too short')
        n=min(rng.randint(2,4),len(words)); start=rng.randrange(len(words)-n+1)
        kw=' '.join(words[start:start+n])
        phones=[str(p).strip() for p in gen(kw) if str(p).strip() in vocab]
    missing=[p for p in phones if p not in vocab]
    if missing: raise ValueError('unknown phones '+repr(missing))
    return kw, phones

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True,type=Path)
    ap.add_argument('--zh_manifest',required=True,type=Path)
    ap.add_argument('--en_manifest',required=True,type=Path)
    ap.add_argument('--noise_scp',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--num_each',type=int,default=50)
    ap.add_argument('--pairs',default='zh_zh,zh_en,en_en,en_zh')
    ap.add_argument('--device',default='cuda:4')
    ap.add_argument('--en_tar_root',default='/root/sj-tmp/data/Emilia_complete_spk2_repacked_temp/Emilia_complete/EN')
    ap.add_argument('--en_index',default='/tmp/emilia_en_index.tsv')
    ap.add_argument('--kce_checkpoint',default='ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt')
    ap.add_argument('--kce_model_config',default='examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml')
    ap.add_argument('--kce_frontend_config',default='examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml')
    ap.add_argument('--vocab',default='/root/sj-tmp/data/Chinese_multi_manifest/phoneme2int.txt')
    ap.add_argument('--native_labels',action='store_true')
    ap.add_argument('--seed',type=int,default=20260826)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    cache_dir=args.out/'_en_cache'
    en_index={}
    if Path(args.en_index).exists():
      for line in Path(args.en_index).read_text().splitlines():
        a,b=line.split('\t',1); en_index[b]=a
    zh,en=read_jsonl(args.zh_manifest),read_jsonl(args.en_manifest)
    noise=read_noise(args.noise_scp); vocab=read_vocab(Path(args.vocab))
    zh=[x for x in zh if Path(x['wav']).exists()]
    en=[x for x in en if Path(x['wav']).stem+'.bin' in en_index]
    if len(zh)<args.num_each or len(en)<args.num_each: raise RuntimeError(f'insufficient decodable pools zh={len(zh)} en={len(en)}')
    gzh,g_en=G2P(),G2p(); rng=random.Random(args.seed)
    from types import SimpleNamespace
    root=Path(__file__).resolve().parents[1]
    ns=SimpleNamespace(config=str(root/'examples/librimix/dae-tse/exp/backbone/config.yaml'),
      kce_checkpoint=str(Path(args.kce_checkpoint)),
      kce_model_config=str(Path(args.kce_model_config)),
      kce_frontend_config=str(Path(args.kce_frontend_config)),
      backbone_checkpoint=str(args.checkpoint),unfreeze_kce=False)
    device=torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model,_=load_model_and_backbone(ns); model.to(device).eval()
    rows=[]; cache={}
    pools={'zh':zh,'en':en}
    pairs=[x.strip() for x in args.pairs.split(',') if x.strip()]
    for pair in pairs:
      lang,inter_lang=pair.split('_')
      for idx in range(args.num_each):
        for attempt in range(30):
          try:
            target_item=rng.choice(pools[lang]); kw,phones=choose_keyword(target_item,lang,rng,gzh,g_en,vocab,args.native_labels)
            target=load_audio(target_item['wav'],args.en_tar_root,cache_dir,en_index); n=target.numel()
            others=[x for x in pools[inter_lang] if x.get('speaker')!=target_item.get('speaker')]
            others.sort(key=lambda x: abs(float(x.get('duration',0) or 0)-n/SR) if x.get('duration') else 9999)
            int_items=rng.sample(others[:min(64,len(others))],2)
            ints=[fit(load_audio(x['wav'],args.en_tar_root,cache_dir,en_index),n,rng) for x in int_items]
            sir=[rng.uniform(-5,2),rng.uniform(-5,2)]
            for j in range(2): ints[j]*=rms(target)/rms(ints[j])*10**(-sir[j]/20)
            no=fit(load_audio(rng.choice(noise)),n,rng); snr=rng.uniform(-5,3); no*=rms(target)/rms(no)*10**(-snr/20)
            mix=target+ints[0]+ints[1]+no
            scale=max(1.0,float(mix.abs().max())/0.95); target/=scale; ints=[x/scale for x in ints]; no/=scale; mix/=scale
            kw_ids=phones if args.native_labels else [vocab[p] for p in phones]
            kwb=torch.tensor([[71]+kw_ids+[72]],dtype=torch.long,device=device)
            with torch.inference_mode(): est,_=model(mix[None].to(device),torch.zeros(1,1,device=device),{'data_type':'TC-ASR','data':{'mix_enroll':mix[None].to(device),'kw_label':kwb,'kw_len':torch.tensor([kwb.shape[1]],device=device)}})
            est=est.squeeze().cpu().float(); stem=f'{pair}_{idx+1:03d}'
            files={k:args.out/f'{stem}_{k}.wav' for k in ('target_clean','interferer1_clean','interferer2_clean','noise','mix','estimate')}
            for k,x in [('target_clean',target),('interferer1_clean',ints[0]),('interferer2_clean',ints[1]),('noise',no),('mix',mix),('estimate',est)]: sf.write(files[k],x.numpy(),SR,subtype='PCM_16')
            row={'id':stem,'pair':pair,'language':lang,'interferer_language':inter_lang,'keyword':kw,'keyword_phones':phones,'target_text':target_item.get('text',''),'target_speaker':target_item.get('speaker'),'interferer_speakers':[x.get('speaker') for x in int_items],'snr_db':snr,'sir_db':sir,'keyword_ids':kw_ids,'files':{k:str(v) for k,v in files.items()},'sisdr_mix':sisdr(mix,target),'sisdr_estimate':sisdr(est,target),'sisdr_improvement':sisdr(est,target)-sisdr(mix,target)}
            rows.append(row); print(json.dumps({'id':stem,'keyword':kw,'sisdri':row['sisdr_improvement']},ensure_ascii=False),flush=True); break
          except Exception as e:
            if attempt==29: print(f'[{lang} {idx}] failed: {e}',flush=True)
    (args.out/'metadata.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in rows)+'\n',encoding='utf-8')
    summary={}
    for pair in pairs:
      a=[x for x in rows if x['pair']==pair]
      summary[pair]={'count':len(a),'sisdr_mix_mean':float(np.mean([x['sisdr_mix'] for x in a])) if a else None,'sisdr_estimate_mean':float(np.mean([x['sisdr_estimate'] for x in a])) if a else None,'sisdr_improvement_mean':float(np.mean([x['sisdr_improvement'] for x in a])) if a else None}
    (args.out/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
