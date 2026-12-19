#!/usr/bin/env python3
"""Compute max-match and monotonic-path attention margins for saved demos."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np, soundfile as sf, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wesep.bin.train_joint_bilingual import load_model_and_backbone

SR=16000
def load_wav(p):
 x,s=sf.read(str(p),always_2d=True); x=x.mean(1).astype('float32')
 if s!=SR: raise ValueError(f'{p}: {s} Hz')
 return x
def max_score(a):
 # a: K x T
 return float(a.max(axis=1).mean())
def path_score(a):
 # Strictly monotonic path: t_1 < ... < t_K.
 k,t=a.shape
 if t<k: return float('nan')
 dp=np.full((k,t),-np.inf,dtype=np.float64); dp[0]=a[0]
 for i in range(1,k):
  best=-np.inf
  for j in range(t):
   if j>0: best=max(best,dp[i-1,j-1])
   dp[i,j]=best+float(a[i,j])
 return float(np.max(dp[-1])/k)
def main():
 ap=argparse.ArgumentParser(); root=Path(__file__).resolve().parents[1]
 ap.add_argument('--input-dir',type=Path,required=True); ap.add_argument('--device',default='cuda:4')
 ap.add_argument('--checkpoint',type=Path,default=root/'ckpt/fullft_bi_snr_m5_p3_gpu56_v2/checkpoint_step_40000.pt')
 ap.add_argument('--kce-checkpoint',type=Path,default=root/'ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt')
 a=ap.parse_args(); meta=a.input_dir/'metadata.jsonl'; rows=[json.loads(x) for x in meta.read_text(encoding='utf-8').splitlines() if x.strip()]
 from types import SimpleNamespace
 ns=SimpleNamespace(config=str(root/'examples/librimix/dae-tse/exp/backbone/config.yaml'),kce_checkpoint=str(a.kce_checkpoint),kce_model_config=str(root/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml'),kce_frontend_config=str(root/'examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml'),backbone_checkpoint=str(a.checkpoint),unfreeze_kce=False)
 dev=torch.device(a.device if torch.cuda.is_available() else 'cpu'); model,_=load_model_and_backbone(ns); model.to(dev).eval(); out=[]
 for row in rows:
  ids=row['keyword_phn_ids']; kw=torch.tensor([[71]+ids+[72]],dtype=torch.long,device=dev); kl=torch.tensor([len(ids)+2],dtype=torch.long,device=dev); scores={}
  for name in ('target','interferer_zh'):
   p=Path(row['files'][name]); x=torch.from_numpy(load_wav(p)).unsqueeze(0).to(dev)
   with torch.inference_mode(): _,_,pack=model.asr_encoder(x,[kw,kl],return_attention=True,attn_layer=-1)
   # Implementation returns T x K; formulas use K x T.
   scores[name]=pack['attention'][0].numpy().T
  mt,mi=max_score(scores['target']),max_score(scores['interferer_zh']); pt,pi=path_score(scores['target']),path_score(scores['interferer_zh'])
  out.append({'id':row['id'],'keyword':row['keyword'],'sir_db':row.get('sir_db'),'S_max_tar':mt,'S_max_int':mi,'Delta_S_max':mt-mi,'S_path_tar':pt,'S_path_int':pi,'Delta_path':pt-pi,'K':len(ids)+2,'T_target':scores['target'].shape[1],'T_interferer':scores['interferer_zh'].shape[1]})
  print(f"{row['id']} max={mt-mi:+.4f} path={pt-pi:+.4f}",flush=True)
 (a.input_dir/'attention_margin.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
 with (a.input_dir/'attention_margin.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]) if out else ['id']); w.writeheader(); w.writerows(out)
 def avg(key): return float(np.mean([x[key] for x in out])) if out else None
 summary={'count':len(out),'mean_Delta_S_max':avg('Delta_S_max'),'mean_Delta_path':avg('Delta_path'),'positive_Delta_S_max':sum(x['Delta_S_max']>0 for x in out),'positive_Delta_path':sum(x['Delta_path']>0 for x in out),'checkpoint':str(a.checkpoint)}
 (a.input_dir/'attention_margin_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
