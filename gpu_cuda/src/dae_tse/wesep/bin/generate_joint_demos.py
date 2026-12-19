import argparse, json, random
from pathlib import Path
import torch
import torchaudio
from wesep.bin.train_joint_bilingual import read_jsonl, read_scp, load_wav, crop_or_pad_no_repeat, align_target_interferer, keyword_from_label
from wesep.models import get_model
from types import SimpleNamespace
from wesep.bin.train_joint_bilingual import load_model_and_backbone, pick_duration_matched

def save(path, wav):
    torchaudio.save(str(path), wav.detach().cpu().float().unsqueeze(0), 16000)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--out_dir",required=True)
    p.add_argument("--zh_manifest",required=True)
    p.add_argument("--en_manifest",required=True)
    p.add_argument("--noise_scp",required=True)
    p.add_argument("--mode",choices=["mixed","zhzh","random"],default="mixed")
    p.add_argument("--num",type=int,default=10)
    p.add_argument("--min_snr",type=float,default=-5)
    p.add_argument("--max_snr",type=float,default=3)
    p.add_argument("--min_sir",type=float,default=-5)
    p.add_argument("--max_sir",type=float,default=2)
    args=p.parse_args()
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    ns=SimpleNamespace(
        config="examples/librimix/dae-tse/data/emilia_bilingual_phoneme_smoke/backbone_smoke.yaml",
        kce_checkpoint="ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt",
        kce_model_config="examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml",
        kce_frontend_config="examples/librimix/dae-tse/exp/kce/data.yaml",
        backbone_checkpoint=args.checkpoint, unfreeze_kce=False)
    model,_=load_model_and_backbone(ns)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    zh=read_jsonl(args.zh_manifest); en=read_jsonl(args.en_manifest)
    noise_paths=read_scp(args.noise_scp)
    rows=[]
    duration_cache={}
    num = args.num
    for i in range(num):
        rng=random.Random(8800+i)
        if args.mode=="random":
            target_lang = rng.choice(["zh", "en"])
            other_lang = rng.choice(["zh", "en"])
            target_pool = zh if target_lang=="zh" else en
            other_pool = zh if other_lang=="zh" else en
        else:
            target_lang = "en" if (args.mode == "mixed" and rng.random() >= 0.90) else "zh"
            target_pool = zh if target_lang == "zh" else en
            other_pool = zh + en
        target_item=target_pool[rng.randrange(len(target_pool))]
        target=load_wav(target_item["wav"],16000)
        other_item=pick_duration_matched(other_pool, target_item, target.numel(), rng,
                                         duration_cache)
        target, interferer=align_target_interferer(target, load_wav(other_item["wav"],16000), rng)
        target_rms=target.pow(2).mean().sqrt().clamp_min(1e-6)
        int_rms=interferer.pow(2).mean().sqrt().clamp_min(1e-6)
        sir=rng.uniform(args.min_sir, args.max_sir)
        interferer=interferer*(target_rms/int_rms)*10**(-sir/20)
        noise=crop_or_pad_no_repeat(load_wav(noise_paths[rng.randrange(len(noise_paths))],16000),target.numel(),rng)
        noise_rms=noise.pow(2).mean().sqrt().clamp_min(1e-6)
        snr=rng.uniform(args.min_snr, args.max_snr)
        noise=noise*(target_rms/noise_rms)*10**(-snr/20)
        mix=target+interferer+noise
        peak=max(float(mix.abs().max()),float(target.abs().max()),float(interferer.abs().max()),1.0)
        if peak>0.95:
            scale=0.95/peak
            target=target*scale; interferer=interferer*scale; mix=mix*scale
        kw=keyword_from_label(target_item["phn_label"],rng)
        mix_b=mix.unsqueeze(0).to(device)
        kw_b=torch.tensor([[71]+list(kw)+[72]],dtype=torch.long,device=device)
        kw_len=torch.tensor([kw_b.shape[1]],dtype=torch.long,device=device)
        with torch.no_grad():
            est,_=model(mix_b,torch.zeros(1,1,device=device),
                {"data_type":"TC-ASR","data":{"kw_label":kw_b,"kw_len":kw_len}})
        est=est.squeeze(0).cpu().float()
        stem = f"zhzh_{i+1:02d}" if args.mode == "zhzh" else (f"rnd_{i+1:02d}" if args.mode == "random" else f"{target_lang}_{i+1:02d}")
        save(out/f"{stem}_target_clean.wav",target)
        save(out/f"{stem}_interferer_clean.wav",interferer)
        save(out/f"{stem}_mix.wav",mix)
        save(out/f"{stem}_estimate.wav",est)
        rows.append({"id":stem,"target_language":target_lang,"interferer_language": ("zh" if other_item in zh else "en"),
            "target_clean":str(out/f"{stem}_target_clean.wav"),
            "interferer_clean":str(out/f"{stem}_interferer_clean.wav"),
            "mix":str(out/f"{stem}_mix.wav"),
            "estimate":str(out/f"{stem}_estimate.wav"),
            "target_text":target_item.get("text",""),
            "sir_db":sir,"snr_db":snr,
            "duration_sec":target.numel()/16000,"keyword":kw})
        print(stem,rows[-1]["duration_sec"],flush=True)
    (out/"metadata.jsonl").write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in rows)+"\n")
    print("wrote",len(rows),"demos to",out)

if __name__=="__main__": main()
