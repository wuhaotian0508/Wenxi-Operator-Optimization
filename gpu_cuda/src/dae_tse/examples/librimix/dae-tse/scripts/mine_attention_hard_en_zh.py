#!/usr/bin/env python3
import argparse, csv, json, random, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g2p_en import G2p
from wesep.bin.train_joint_bilingual import load_model_and_backbone

SR=16000

def read_jsonl(p):
    with Path(p).open(encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]

def load(p):
    x,s=sf.read(str(p),always_2d=True)
    if s != SR: raise ValueError(f'{p}: {s} Hz')
    return x.mean(1).astype('float32')

def fit(x,n,rng):
    if len(x)>=n:
        st=rng.randrange(len(x)-n+1)
        return x[st:st+n].copy()
    return np.pad(x,(0,n-len(x)))

def rms(x): return float(np.sqrt(np.mean(x*x))+1e-7)

def path_score(a):
    k,t=a.shape
    if t<k: return float('nan')
    dp=np.full((k,t),-np.inf,dtype=np.float64); dp[0]=a[0]
    for i in range(1,k):
        best=-np.inf
        for j in range(t):
            if j: best=max(best,dp[i-1,j-1])
            dp[i,j]=best+float(a[i,j])
    return float(np.max(dp[-1])/k)

def max_score(a): return float(a.max(axis=1).mean())

def main():
    root=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser()
    ap.add_argument('--pairs',type=Path,default=root/'kce_hard_negative_finetune_data/cross_short_en_zh_6s/train.jsonl')
    ap.add_argument('--en-manifest',type=Path,default=Path('/root/sj-tmp/data/LibriSpeech_train_clean_100_kce/train.jsonl'))
    ap.add_argument('--checkpoint',type=Path,default=root/'ckpt/fullft_bi_snr_m5_p3_gpu56_v2/checkpoint_step_40000.pt')
    ap.add_argument('--out',type=Path,default=root/'kce_hard_negative_finetune_data/attention_hard_en_zh_6s')
    ap.add_argument('--device',default='cuda:4'); ap.add_argument('--seed',type=int,default=20260827)
    ap.add_argument('--sir-min',type=float,default=-5.0); ap.add_argument('--sir-max',type=float,default=2.0)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(args.seed); pairs=read_jsonl(args.pairs)
    en={x['wav']:x for x in read_jsonl(args.en_manifest)}
    g2p=G2p()
    from types import SimpleNamespace
    ns=SimpleNamespace(config=str(root/'examples/librimix/dae-tse/exp/backbone/config.yaml'),
      kce_checkpoint=str(root/'ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt'),
      kce_model_config=str(root/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml'),
      kce_frontend_config=str(root/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml'),
      backbone_checkpoint=str(args.checkpoint),unfreeze_kce=False)
    dev=torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model,_=load_model_and_backbone(ns); model.to(dev).eval()
    def attention(wav,ids):
        kw=torch.tensor([[71]+ids+[72]],dtype=torch.long,device=dev)
        kl=torch.tensor([kw.shape[1]],dtype=torch.long,device=dev)
        with torch.inference_mode():
            _,_,pack=model.asr_encoder(torch.from_numpy(wav)[None].to(dev),[kw,kl],return_attention=True,attn_layer=-1)
        return pack['attention'][0].detach().cpu().numpy().T
    results=[]
    for i,pair in enumerate(pairs):
        try:
            tmeta=en[pair['target_wav']]
            words=tmeta.get('text','').split()
            labels=tmeta.get('phn_label',[])
            if len(words)<2 or len(labels)<len(words): raise ValueError('invalid English phoneme labels')
            nword=min(rng.randint(2,4),len(words)); start=rng.randrange(len(words)-nword+1)
            ids=[int(q) for g in labels[start:start+nword] for q in g]
            if not ids: raise ValueError('empty keyword')
            target=load(pair['target_wav']); inter=fit(load(pair['interferer_wav']),len(target),rng)
            sir=rng.uniform(args.sir_min,args.sir_max)
            inter*=rms(target)/rms(inter)*10**(-sir/20)
            mix=target+inter; scale=max(1.,float(np.max(np.abs(mix)))/.95)
            target/=scale; inter/=scale; mix/=scale
            at=attention(target,ids); ai=attention(inter,ids); am=attention(mix,ids)
            spt,spi=path_score(at),path_score(ai); smt,smi=max_score(at),max_score(ai)
            row={'id':f'en_zh_hard_{i:07d}','target_wav':pair['target_wav'],'interferer_wav':pair['interferer_wav'],'target_speaker':pair.get('target_speaker'),'interferer_speaker':pair.get('interferer_speaker'),'keyword':' '.join(words[start:start+nword]),'keyword_ids':ids,'target_duration':pair.get('target_duration'),'sir_db':sir,'S_max_tar':smt,'S_max_int':smi,'Delta_S_max':smt-smi,'S_path_tar':spt,'S_path_int':spi,'Delta_path':spt-spi,'source_pair_id':pair.get('pair_id'),'negative_type':'attention_hard_cross_en_zh'}
            results.append(row)
            if (i+1)%25==0: print(f'[{i+1}/{len(pairs)}] delta_path={row["Delta_path"]:+.4f}',flush=True)
        except Exception as e:
            print(f'[{i}] failed: {e}',flush=True)
    results.sort(key=lambda x:(float('inf') if not np.isfinite(x['Delta_path']) else x['Delta_path']))
    allp=args.out/'all_scores.jsonl'
    with allp.open('w',encoding='utf-8') as f:
        for x in results: f.write(json.dumps(x,ensure_ascii=False)+'\n')
    hard=[x for x in results if np.isfinite(x['Delta_path']) and x['Delta_path']<=0.05]
    if len(hard)<min(500,len(results)): hard=results[:min(500,len(results))]
    cut=max(1,int(len(hard)*.95))
    for name,data in [('train',hard[:cut]),('valid',hard[cut:])]:
        with (args.out/f'{name}.jsonl').open('w',encoding='utf-8') as f:
            for x in data: f.write(json.dumps(x,ensure_ascii=False)+'\n')
    vals=[x['Delta_path'] for x in results if np.isfinite(x['Delta_path'])]
    summary={'candidates':len(pairs),'scored':len(results),'threshold':0.05,'threshold_count':sum(np.isfinite(x['Delta_path']) and x['Delta_path']<=0.05 for x in results),'selected':len(hard),'train':cut,'valid':len(hard)-cut,'delta_path_min':float(min(vals)) if vals else None,'delta_path_mean':float(np.mean(vals)) if vals else None,'delta_path_median':float(np.median(vals)) if vals else None,'checkpoint':str(args.checkpoint),'device':str(dev)}
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
