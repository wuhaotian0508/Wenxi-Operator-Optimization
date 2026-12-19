"""Train DAE-BSRNN with a frozen KCE cue encoder.

The manifest is JSONL with fields ``mix``, ``target`` and ``keyword``. The
keyword is a list of phoneme IDs without the special tokens; this trainer adds
psok=71 and peok=72. Checkpoints use the format consumed by ``infer.py``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torchaudio
import yaml
from torch.utils.data import DataLoader, Dataset

from wesep.models import get_model


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_wav(path, sr=16000):
    wav, in_sr = torchaudio.load(path)
    wav = wav.mean(0)
    if in_sr != sr:
        wav = torchaudio.functional.resample(wav, in_sr, sr)
    return wav


class DAETrainDataset(Dataset):
    def __init__(self, manifest, chunk_len=48000, sr=16000):
        self.items = read_jsonl(manifest)
        self.chunk_len = chunk_len
        self.sr = sr

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        mix = load_wav(item["mix"], self.sr)
        target = load_wav(item["target"], self.sr)
        n = min(mix.numel(), target.numel())
        mix, target = mix[:n], target[:n]
        if self.chunk_len > 0:
            if n >= self.chunk_len:
                start = torch.randint(0, n - self.chunk_len + 1, ()).item()
                mix = mix[start:start + self.chunk_len]
                target = target[start:start + self.chunk_len]
            else:
                pad = self.chunk_len - n
                mix = torch.nn.functional.pad(mix, (0, pad))
                target = torch.nn.functional.pad(target, (0, pad))
        return mix, target, item["keyword"]


def collate(batch):
    mix, target, keywords = zip(*batch)
    max_len = max(x.numel() for x in mix)
    mix = torch.stack([torch.nn.functional.pad(x, (0, max_len - x.numel())) for x in mix])
    target = torch.stack([torch.nn.functional.pad(x, (0, max_len - x.numel())) for x in target])
    kw = [torch.tensor([71] + list(x) + [72], dtype=torch.long) for x in keywords]
    max_kw = max(x.numel() for x in kw)
    kw_pad = torch.zeros(len(kw), max_kw, dtype=torch.long)
    kw_len = torch.tensor([x.numel() for x in kw], dtype=torch.long)
    for i, x in enumerate(kw):
        kw_pad[i, :x.numel()] = x
    return mix, target, kw_pad, kw_len


def sisnr_loss(est, ref, eps=1e-8):
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    proj = (est * ref).sum(-1, keepdim=True) * ref / (ref.pow(2).sum(-1, keepdim=True) + eps)
    noise = est - proj
    return -10 * torch.log10((proj.pow(2).sum(-1) + eps) /
                             (noise.pow(2).sum(-1) + eps)).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--train_manifest", required=True)
    p.add_argument("--init_checkpoint", required=True)
    p.add_argument("--exp_dir", required=True)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--chunk_len", type=int, default=48000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true")
    args = p.parse_args()
    os.makedirs(Path(args.exp_dir) / "models", exist_ok=True)
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    model = get_model(config["model"]["tse_model"])(**config["model_args"]["tse_model"])
    states = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    state = states["models"][0]
    current = model.state_dict()
    compatible = {k: v for k, v in state.items()
                  if k in current and current[k].shape == v.shape}
    missing, _ = model.load_state_dict(compatible, strict=False)
    print(f"loaded={len(compatible)} missing={len(missing)} skipped={len(state) - len(compatible)}")
    for name, param in model.named_parameters():
        if name.startswith("asr_encoder"):
            param.requires_grad = False
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    dataset = DAETrainDataset(args.train_manifest, args.chunk_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=0)
    optimizer = torch.optim.Adam((x for x in model.parameters() if x.requires_grad), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.asr_encoder.eval()
        total = 0.0
        for mix, target, kw, kw_len in loader:
            mix, target, kw, kw_len = (x.to(device) for x in (mix, target, kw, kw_len))
            additional = {"data_type": "TC-ASR", "data": {"kw_label": kw, "kw_len": kw_len}}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=args.amp):
                estimate, _ = model(mix, torch.zeros(mix.size(0), 1, device=device), additional)
                loss = sisnr_loss(estimate, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
        print(f"epoch={epoch} train_loss={total / max(1, len(loader)):.4f}")
        torch.save({"models": [model.state_dict()], "epoch": epoch, "config": config},
                   Path(args.exp_dir) / "models" / f"checkpoint_{epoch}.pt")


if __name__ == "__main__":
    main()
