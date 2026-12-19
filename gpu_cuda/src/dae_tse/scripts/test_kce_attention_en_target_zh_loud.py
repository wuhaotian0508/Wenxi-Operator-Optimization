#!/usr/bin/env python3
import argparse, json, random, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g2p_en import G2p
from g2p_zh_en.g2p_zh_en import G2P
from wesep.bin.train_joint_bilingual import load_model_and_backbone

SR=16000
def rows(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def vocab(p):
 d={}
 for x in Path(p).read_text(encoding='utf-8').splitlines():
  a=x.split();
  if len(a)>1 and a[1].lstrip('-').isdigit(): d[a[0]]=int(a[1])
 return d
def load(p):
 x,s=sf.read(str(p),always_2d=True); x=x.mean(1).astype('float32')
 if s!=SR: raise ValueError(f'{p} is {s} Hz')
 return x
def fit(x,n,r):
 if len(x)>=n: return x[r.randrange(len(x)-n+1):][:n]
 return np.pad(x,(0,n-len(x)))
def rms(x): return float(np.sqrt(np.mean(x*x))+1e-7)
def main():
 ap=argparse.ArgumentParser(); root=Path(__file__).resolve().parents[1]
 ap.add_argument('--out',type=Path,default=root/'demo/kce_attention_en_target_zh_loud_10')
 ap.add_argument('--device',default='cuda:4'); ap.add_argument('--seed',type=int,default=20260826)
 ap.add_argument('--checkpoint',type=Path,default=root/'ckpt/fullft_bi_snr_m5_p3_gpu56_v2/checkpoint_step_40000.pt')
 a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True); r=random.Random(a.seed)
 zh=rows('/root/sj-tmp/data/Chinese_multi_manifest/train.jsonl'); en=rows('/root/sj-tmp/data/LibriSpeech_train_clean_100_kce/train.jsonl')
 zh=[x for x in zh if Path(x['wav']).exists() and len(x.get('text',''))>=4]
 en=[x for x in en if Path(x['wav']).exists() and len(x.get('text','').split())>=4]
 v=vocab('/root/sj-tmp/data/Chinese_multi_manifest/phoneme2int.txt'); ge=G2p(); gz=G2P()
 from types import SimpleNamespace
 ns=SimpleNamespace(config=str(root/'examples/librimix/dae-tse/exp/backbone/config.yaml'),kce_checkpoint=str(root/'ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt'),kce_model_config=str(root/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml'),kce_frontend_config=str(root/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml'),backbone_checkpoint=str(a.checkpoint),unfreeze_kce=False)
 dev=torch.device(a.device if torch.cuda.is_available() else 'cpu'); model,_=load_model_and_backbone(ns); model.to(dev).eval()
 out=[]
 for i in range(10):
  for attempt in range(50):
   try:
    ti=r.choice(en); zi=r.choice(zh); words=ti['text'].split(); nword=min(r.randint(2,4),len(words)); st=r.randrange(len(words)-nword+1); kw=' '.join(words[st:st+nword]); ph=[str(x).strip() for x in ge(kw) if str(x).strip()]
    if not ph or any(x not in v for x in ph): continue
    target=load(ti['wav']); n=len(target); inter=fit(load(zi['wav']),n,r); sir=r.uniform(-5,-3); inter*=rms(target)/rms(inter)*10**(-sir/20); mix=target+inter; scale=max(1.,float(np.max(np.abs(mix)))/.95); target/=scale; inter/=scale; mix/=scale
    ids=[v[x] for x in ph]; kwb=torch.tensor([[71]+ids+[72]],dtype=torch.long,device=dev); kl=torch.tensor([len(ids)+2],dtype=torch.long,device=dev)
    sig={'mix':mix,'target':target,'interferer_zh':inter}; fig,axs=plt.subplots(3,1,figsize=(10,9),constrained_layout=True); stats={}
    for ax,(name,w) in zip(axs,sig.items()):
     with torch.inference_mode():
      _,_,pack=model.asr_encoder(torch.from_numpy(w).unsqueeze(0).to(dev),[kwb,kl],return_attention=True,attn_layer=-1)
     z=pack['attention'][0].numpy(); mass=z.sum(1); peak=int(np.argmax(mass)); cen=float((np.arange(len(mass))*mass).sum()/(mass.sum()+1e-8)); stats[name]={'shape':list(z.shape),'max':float(z.max()),'peak_time_s':peak*float(pack['frame_shift_s']),'centroid_time_s':cen*float(pack['frame_shift_s'])}
     im=ax.imshow(z.T,aspect='auto',origin='lower',cmap='magma',interpolation='nearest'); ax.set_title(f'{name} | peak={stats[name]["peak_time_s"]:.2f}s'); ax.set_ylabel('keyword phone'); ax.set_xlabel('speech frame (10 ms)'); fig.colorbar(im,ax=ax,fraction=.015,pad=.01)
    stem=f'en_zh_loud_{i+1:02d}'; fig.suptitle(f'{stem} | keyword: {kw} | SIR={sir:.2f} dB'); fig.savefig(a.out/f'{stem}_attention.png',dpi=160); plt.close(fig)
    files={};
    for name,w in sig.items(): files[name]=str(a.out/f'{stem}_{name}.wav'); sf.write(files[name],w,SR,subtype='PCM_16')
    out.append({'id':stem,'keyword':kw,'keyword_phones':ph,'target_text':ti.get('text'),'target_speaker':ti.get('speaker'),'interferer_text':zi.get('text'),'interferer_speaker':zi.get('speaker'),'sir_db':sir,'files':files,'attention':stats}); print(f'{stem}: {kw} | SIR={sir:.2f} dB',flush=True); break
   except Exception as e:
    if attempt==49: print(f'{i} failed: {e}',flush=True)
  
 (a.out/'metadata.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in out)+'\n',encoding='utf-8'); (a.out/'summary.json').write_text(json.dumps({'count':len(out),'target_language':'en','interferer_language':'zh','interferer_sir_db':'-5 to -3','checkpoint':str(a.checkpoint)},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': main()
