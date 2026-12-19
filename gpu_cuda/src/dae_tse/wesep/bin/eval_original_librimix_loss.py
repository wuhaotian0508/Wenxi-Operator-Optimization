import argparse, random, json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from wesep.bin.train_joint_bilingual import load_wav, collate, sisnr_loss, load_model_and_backbone, keyword_from_label

class OriginalLibriProxy(Dataset):
    def __init__(self, manifest, chunk_len=48000):
        self.items=[json.loads(x) for x in Path(manifest).read_text().splitlines() if x.strip()]
        self.chunk_len=chunk_len
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        rng=random.Random(12345+i)
        a=self.items[i]
        j=rng.randrange(len(self.items)-1)
        if j >= i: j += 1
        b=self.items[j]
        target=load_wav(a["wav"],16000)
        other=load_wav(b["wav"],16000)
        n=max(target.numel(),other.numel())
        target=torch.nn.functional.pad(target,(0,n-target.numel()))
        other=torch.nn.functional.pad(other,(0,n-other.numel()))
        mix=rng.uniform(.1,.9)*target+rng.uniform(.1,.9)*other
        if n >= self.chunk_len:
            st=rng.randrange(n-self.chunk_len+1)
            mix,target=mix[st:st+self.chunk_len],target[st:st+self.chunk_len]
        else:
            pad=self.chunk_len-n
            mix=torch.nn.functional.pad(mix,(0,pad))
            target=torch.nn.functional.pad(target,(0,pad))
        return mix,target,keyword_from_label(a["phn_label"],rng)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True)
    p.add_argument("--config",required=True)
    p.add_argument("--kce_checkpoint",required=True)
    p.add_argument("--kce_model_config",required=True)
    p.add_argument("--backbone_checkpoint",required=True)
    p.add_argument("--max_batches",type=int,default=200)
    p.add_argument("--batch_size",type=int,default=8)
    args=p.parse_args()
    from types import SimpleNamespace
    ns=SimpleNamespace(config=args.config,kce_checkpoint=args.kce_checkpoint,
        kce_model_config=args.kce_model_config,kce_frontend_config=None,
        backbone_checkpoint=args.backbone_checkpoint,unfreeze_kce=False)
    model,_=load_model_and_backbone(ns)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    ds=OriginalLibriProxy(args.manifest)
    dl=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=8,
                  pin_memory=True,collate_fn=collate)
    vals=[]
    with torch.no_grad():
        for bi,b in enumerate(dl):
            if bi >= args.max_batches: break
            mix,target,kw,kwlen=[x.to(device,non_blocking=True) for x in b]
            est,_=model(mix,torch.zeros(mix.size(0),1,device=device),
                {"data_type":"TC-ASR","data":{"kw_label":kw,"kw_len":kwlen}})
            loss=sisnr_loss(est,target)
            vals.append(float(loss))
            if (bi+1)%20==0: print("batch",bi+1,"loss",sum(vals)/len(vals),flush=True)
    t=torch.tensor(vals)
    print(json.dumps({"batches":len(vals),"samples":len(vals)*args.batch_size,
        "loss_mean":float(t.mean()),"loss_std":float(t.std(unbiased=False)),
        "loss_min":float(t.min()),"loss_max":float(t.max()),
        "sisdr_mean":float(-t.mean())},indent=2))

if __name__=="__main__": main()
