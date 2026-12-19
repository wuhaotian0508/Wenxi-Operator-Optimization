"""Bilingual joint training for DAE-BSRNN with the adapted KCE encoder.

The mixture duration is the longer of target/interferer. Short signals are
zero-padded without looping; a short target is randomly placed in the longer interferer.
"""
from __future__ import annotations
import argparse
import copy
import math
import json
import os
import random
import time
from pathlib import Path

import torch
import torchaudio
import soundfile as sf
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from wesep.models import get_model
from wesep.bin.train_kce import read_scp, load_wav, flatten_list
from wesep.modules.gtcrn_frontend import GTCRNPreEnhance


def read_jsonl(path):
    paths = path if isinstance(path, (list, tuple)) else [path]
    rows = []
    for one in paths:
        if not one:
            continue
        rows.extend(json.loads(x) for x in Path(one).read_text().splitlines() if x.strip())
    return rows



def pick_duration_matched(pool, target_item, target_len, rng, cache, attempts=16):
    target_sec = target_len / 16000.0
    candidates = []
    for _ in range(attempts):
        item = pool[rng.randrange(len(pool))]
        if len(pool) > 1 and str(item.get("speaker")) == str(target_item.get("speaker")):
            continue
        key = item["wav"]
        if key not in cache:
            if "duration" in item:
                cache[key] = float(item["duration"])
            else:
                info = sf.info(key)
                cache[key] = float(info.frames) / max(1, info.samplerate)
        duration = cache[key]
        # Prefer candidates that cover the target; among those choose the
        # closest duration. This minimizes looping of short interferers.
        short_penalty = 0.25 if duration < target_sec else 0.0
        score = abs(duration - target_sec) / max(target_sec, 0.1) + short_penalty
        candidates.append((score, item))
    if not candidates:
        candidates = [(0.0, pool[rng.randrange(len(pool))])]
    return min(candidates, key=lambda x: x[0])[1]

def crop_or_pad_no_repeat(wav, length, rng):
    """Fit one signal to length without ever looping short audio."""
    if wav.numel() >= length:
        start = rng.randrange(max(1, wav.numel() - length + 1))
        return wav[start:start + length]
    return torch.nn.functional.pad(wav, (0, length - wav.numel()))


def limit_librispeech_interferer(wav, item, rng, max_seconds=4.0):
    """Limit LibriSpeech only when it is used as an interferer."""
    path = str(item.get("wav", ""))
    speaker = str(item.get("speaker", ""))
    if "librispeech" not in path.lower() and not speaker.startswith("en_"):
        return wav
    limit = int(max_seconds * 16000)
    if wav.numel() <= limit:
        return wav
    start = rng.randrange(wav.numel() - limit + 1)
    return wav[start:start + limit]


def align_target_interferer(target, interferer, rng):
    """Align two utterances without looping either signal.

    If target is shorter, randomly place it inside the full interferer and
    zero-pad target on both sides. If target is longer, keep target intact and
    zero-pad the shorter interferer at the end.
    """
    nt, ni = target.numel(), interferer.numel()
    length = max(nt, ni)
    if nt < length:
        offset = rng.randrange(length - nt + 1)
        target = torch.nn.functional.pad(target, (offset, length - nt - offset))
    elif nt > length:
        target = target[:length]
    if ni < length:
        interferer = torch.nn.functional.pad(interferer, (0, length - ni))
    elif ni > length:
        interferer = interferer[:length]
    return target, interferer


def keyword_from_label(label, rng, item=None):
    words = [flatten_list(w) for w in label]
    is_chinese = bool(item) and ("new_train_data" in str(item.get("wav", ""))
                                 or not str(item.get("speaker", "")).startswith("en_"))
    if is_chinese:
        phones = flatten_list(words)
        n = min(rng.randint(4, 10), len(phones))
        start = rng.randint(0, max(0, len(phones) - n))
        return phones[start:start + n]
    if len(words) == 1:
        phones = words[0]
        n = min(rng.randint(4, 10), len(phones))
        start = rng.randint(0, max(0, len(phones) - n))
        return phones[start:start + n]
    n = min(rng.randint(2, 6), len(words))
    start = rng.randint(0, max(0, len(words) - n))
    return flatten_list(words[start:start + n])


class BilingualMixtureDataset(Dataset):
    def __init__(self, primary_manifest, secondary_manifest=None,
                 secondary_probability=0.10, noise_scp=None, noise_probability=1.0,
                 min_sir=-5.0, max_sir=2.0, min_snr=-5.0, max_snr=5.0,
                 chunk_len=48000, training=True, deterministic=False,
                 single_speaker_probability=0.0):
        self.primary = read_jsonl(primary_manifest)
        self.secondary = read_jsonl(secondary_manifest) if secondary_manifest else []
        self.pool = self.primary + self.secondary
        self.secondary_probability = secondary_probability
        self.noise = read_scp(noise_scp)
        self.noise_probability = noise_probability
        self.min_sir, self.max_sir = min_sir, max_sir
        self.min_snr, self.max_snr = min_snr, max_snr
        self.chunk_len = chunk_len
        self.training = training
        self.deterministic = deterministic
        self.single_speaker_probability = single_speaker_probability
        self.duration_cache = {}
        self.primary_by_speaker = {}
        for i, item in enumerate(self.primary):
            self.primary_by_speaker.setdefault(str(item.get("speaker")), []).append(i)

    def __len__(self):
        # The primary Chinese pool defines an epoch. English is injected by
        # secondary_probability instead of extending the epoch length.
        return len(self.primary)

    def __getitem__(self, index):
        rng = random.Random(700001 + index) if self.deterministic else random
        use_secondary = bool(self.secondary) and rng.random() < self.secondary_probability
        source = self.secondary if use_secondary else self.primary
        item = source[index % len(source)]
        target = load_wav(item["wav"], 16000)
        single_speaker = (self.training and
                          rng.random() < self.single_speaker_probability)
        length = target.numel()
        target_rms = target.pow(2).mean().sqrt().clamp_min(1e-6)
        if single_speaker:
            # Target-only condition: preserve target and add noise below.
            # Keep a zero interferer so the collated target/interferer alignment
            # and optional leak loss remain well-defined.
            interferer = torch.zeros_like(target)
            mixture = target.clone()
        else:
            other = pick_duration_matched(self.pool, item, target.numel(), rng,
                                          self.duration_cache)
            interferer = load_wav(other["wav"], 16000)
            interferer = limit_librispeech_interferer(interferer, other, rng)
            target, interferer = align_target_interferer(target, interferer, rng)
            length = target.numel()
            target_rms = target.pow(2).mean().sqrt().clamp_min(1e-6)
            interferer_rms = interferer.pow(2).mean().sqrt().clamp_min(1e-6)
            sir_db = rng.uniform(self.min_sir, self.max_sir)
            interferer = interferer * (target_rms / interferer_rms) * 10 ** (-sir_db / 20)
            mixture = target + interferer
        if self.noise and rng.random() < self.noise_probability:
            noise = crop_or_pad_no_repeat(load_wav(self.noise[rng.randrange(len(self.noise))], 16000),
                                   length, rng)
            noise_rms = noise.pow(2).mean().sqrt().clamp_min(1e-6)
            snr_db = rng.uniform(self.min_snr, self.max_snr)
            mixture = mixture + noise * (target_rms / noise_rms) * 10 ** (-snr_db / 20)
        # Prevent summation of target/interferer/noise from overflowing the
        # waveform range. Scale target by the same factor so SI-SDR is valid.
        peak = max(float(mixture.abs().max()), float(target.abs().max()), 1.0)
        if peak > 0.95:
            mixture = mixture * (0.95 / peak)
            target = target * (0.95 / peak)
        keyword = keyword_from_label(item["phn_label"], rng, item)
        if self.chunk_len > 0:
            if length >= self.chunk_len:
                start = rng.randrange(length - self.chunk_len + 1)
                mixture = mixture[start:start + self.chunk_len]
                target = target[start:start + self.chunk_len]
                interferer = interferer[start:start + self.chunk_len]
            else:
                pad = self.chunk_len - length
                mixture = torch.nn.functional.pad(mixture, (0, pad))
                target = torch.nn.functional.pad(target, (0, pad))
                interferer = torch.nn.functional.pad(interferer, (0, pad))
        return mixture, target, interferer, keyword


def collate(batch):
    mix, target, interferer, keywords = zip(*batch)
    max_len = max(x.numel() for x in mix)
    mix = torch.stack([torch.nn.functional.pad(x, (0, max_len - x.numel())) for x in mix])
    target = torch.stack([torch.nn.functional.pad(x, (0, max_len - x.numel())) for x in target])
    interferer = torch.stack([torch.nn.functional.pad(x, (0, max_len - x.numel())) for x in interferer])
    kw = [torch.tensor([71] + list(x) + [72], dtype=torch.long) for x in keywords]
    kw_pad = pad_sequence(kw, batch_first=True, padding_value=0)
    kw_len = torch.tensor([x.numel() for x in kw], dtype=torch.long)
    return mix, target, interferer, kw_pad, kw_len


def interference_leak_loss(estimate, interferer, eps=1e-6):
    """Fraction of estimate energy explained by the interferer projection."""
    estimate = torch.nan_to_num(estimate.float(), nan=0.0, posinf=0.0, neginf=0.0)
    interferer = torch.nan_to_num(interferer.float(), nan=0.0, posinf=0.0, neginf=0.0)
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    interferer = interferer - interferer.mean(dim=-1, keepdim=True)
    int_energy = interferer.square().sum(dim=-1, keepdim=True).clamp_min(eps)
    coef = (estimate * interferer).sum(dim=-1, keepdim=True) / int_energy
    leak = coef * interferer
    leak_energy = leak.square().sum(dim=-1)
    estimate_energy = estimate.square().sum(dim=-1).clamp_min(eps)
    return (leak_energy / estimate_energy).clamp(0.0, 1.0).mean()


def sisnr_loss(est, ref, eps=1e-4):
    """Numerically stable SI-SDR loss, always evaluated in FP32."""
    est = torch.nan_to_num(est.float(), nan=0.0, posinf=0.0, neginf=0.0)
    ref = torch.nan_to_num(ref.float(), nan=0.0, posinf=0.0, neginf=0.0)
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    ref_energy = ref.square().sum(-1, keepdim=True).clamp_min(eps)
    alpha = (est * ref).sum(-1, keepdim=True) / ref_energy
    proj = alpha * ref
    noise = est - proj
    target_energy = proj.square().sum(-1).clamp_min(eps)
    noise_energy = noise.square().sum(-1).clamp_min(eps)
    ratio = ((target_energy + eps) / (noise_energy + eps)).clamp(1e-4, 1e4)
    return (-10.0 / torch.log(torch.tensor(10.0, device=ratio.device)) * torch.log(ratio)).mean()


def load_model_and_backbone(args):
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    asr = cfg["model_args"]["tse_model"]["asr_encoder"]
    asr["checkpoint_path"] = str(Path(args.kce_checkpoint).resolve())
    asr["model_config_path"] = str(Path(args.kce_model_config).resolve())
    if args.kce_frontend_config:
        asr["frontend_config_path"] = str(Path(args.kce_frontend_config).resolve())
    asr["backbone_freeze"] = not args.unfreeze_kce
    model = get_model(cfg["model"]["tse_model"])(**cfg["model_args"]["tse_model"])
    if getattr(args, "residual_gate", False):
        model.enable_residual_gate(getattr(args, "residual_gate_init_bias", 4.0))
    if getattr(args, "target_presence_gate", False):
        model.enable_target_presence_gate(
            getattr(args, "target_presence_init_bias", 8.0)
        )
    state = torch.load(args.backbone_checkpoint, map_location="cpu", weights_only=True)
    state = state.get("models", [state])[0]
    current = model.state_dict()
    compatible = {}
    for key, value in state.items():
        # Keep the current bilingual KCE acoustic encoder. Reuse the DAE
        # adapter if the old backbone has one with the same shape.
        if (key.startswith("asr_encoder.tcasr_encoder.") and
                not getattr(args, "load_backbone_kce", False)):
            continue
        if key in current and current[key].shape == value.shape:
            compatible[key] = value
    missing, _ = model.load_state_dict(compatible, strict=False)
    print(f"backbone_loaded={len(compatible)} missing={len(missing)} skipped={len(state)-len(compatible)}")
    gtcrn_checkpoint = getattr(args, "gtcrn_checkpoint", None)
    if gtcrn_checkpoint:
        model = GTCRNPreEnhance(model, gtcrn_checkpoint, getattr(args, "gtcrn_trainable", False))
        print(f"gtcrn_enabled checkpoint={gtcrn_checkpoint} trainable={getattr(args, 'gtcrn_trainable', False)}")
    return model, cfg


def set_kce_trainable(model, trainable):
    core = model.module if hasattr(model, "module") else model
    if hasattr(core, "base_model"):
        core = core.base_model
    for p in core.asr_encoder.tcasr_encoder.parameters():
        p.requires_grad_(trainable)


def run_epoch(model, loader, optimizer, device, amp, train, epoch, total_epochs, rank,
              save_callback=None, global_step_offset=0, save_interval=0, scheduler=None,
              lambda_int=0.0):
    model.train(train)
    core = model.module if hasattr(model, "module") else model
    base_core = core.base_model if hasattr(core, "base_model") else core
    # requires_grad=False does not freeze BatchNorm running statistics.
    # Keep KCE in eval mode whenever its parameters are frozen.
    if (not train or
            not any(p.requires_grad for p in base_core.asr_encoder.parameters())):
        base_core.asr_encoder.eval()
    total = 0.0
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=1.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000)
    start = time.time()
    for i, (mix, target, interferer, kw, kw_len) in enumerate(loader, 1):
        mix, target, interferer, kw, kw_len = (x.to(device, non_blocking=True) for x in (mix, target, interferer, kw, kw_len))
        if train:
            optimizer.zero_grad(set_to_none=True)
        additional = {"data_type": "TC-ASR", "data": {"kw_label": kw, "kw_len": kw_len}}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            estimate, _ = model(mix, torch.zeros(mix.size(0), 1, device=device), additional)
        if not torch.isfinite(estimate).all():
            if rank == 0:
                print("[{}] batch={} non-finite estimate; skipped".format("train" if train else "valid", i), flush=True)
            continue
        loss = sisnr_loss(estimate, target)
        leak_loss = interference_leak_loss(estimate, interferer) if lambda_int > 0 else loss.detach().new_zeros(())
        loss = loss + lambda_int * leak_loss
        if not torch.isfinite(loss):
            if rank == 0:
                print("[{}] batch={} non-finite loss; skipped".format("train" if train else "valid", i), flush=True)
            continue
        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                if rank == 0:
                    print(f"[train] batch={i} non-finite gradient; skipped", flush=True)
                continue
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
        val = loss.detach()
        leak_val = leak_loss.detach()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(val, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(leak_val, op=torch.distributed.ReduceOp.SUM)
            val /= torch.distributed.get_world_size()
            leak_val /= torch.distributed.get_world_size()
        total += float(val)
        global_step = global_step_offset + i
        if train and rank == 0 and save_callback and save_interval > 0 \
                and global_step % save_interval == 0:
            save_callback(global_step, epoch)
        if rank == 0 and (i == 1 or i % 100 == 0 or i == len(loader)):
            print(f"[{'train' if train else 'valid'}] epoch={epoch}/{total_epochs} "
                  f"batch={i}/{len(loader)} loss={float(val):.4f} leak={float(leak_val):.6f} "
                  f"elapsed={(time.time()-start)/60:.1f}m", flush=True)
    return total / max(1, len(loader))


class BilingualSpeakerBalancedSampler(torch.utils.data.Sampler):
    """Sample Chinese target utterances uniformly over global speakers."""
    def __init__(self, dataset, num_replicas=1, rank=0, seed=1337):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples = (len(dataset) + num_replicas - 1) // num_replicas
        self.total_size = self.num_samples * num_replicas
        self.speakers = sorted(dataset.primary_by_speaker)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = []
        for _ in range(self.total_size):
            speaker = self.speakers[rng.randrange(len(self.speakers))]
            indices.append(rng.choice(self.dataset.primary_by_speaker[speaker]))
        return iter(indices[self.rank:self.total_size:self.num_replicas])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


def build_lr_scheduler(optimizer, mode, total_epochs, min_ratio):
    if mode == "none":
        return None
    if mode == "cosine":
        def lr_lambda(epoch):
            progress = min(1.0, epoch / max(1, total_epochs - 1))
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    gamma = min_ratio ** (1.0 / max(1, total_epochs - 1))
    return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--kce_checkpoint", required=True)
    p.add_argument("--kce_model_config", required=True)
    p.add_argument("--kce_frontend_config", default=None)
    p.add_argument("--backbone_checkpoint", required=True)
    p.add_argument("--gtcrn_checkpoint", default=None, help="optional GTCRN front-end checkpoint")
    p.add_argument("--gtcrn_trainable", action="store_true", help="jointly fine-tune GTCRN; default frozen")
    p.add_argument("--gtcrn_lr", type=float, default=0.0,
                   help="GTCRN learning rate; defaults to --lr when trainable")
    p.add_argument("--train_manifest", required=True, nargs="+")
    p.add_argument("--secondary_train_manifest", default=None, nargs="+")
    p.add_argument("--valid_manifest", default=None, nargs="+")
    p.add_argument("--secondary_valid_manifest", default=None, nargs="+")
    p.add_argument("--secondary_probability", type=float, default=0.10)
    p.add_argument("--single_speaker_probability", type=float, default=0.30,
                   help="fraction of training samples with target+noise and no interferer")
    p.add_argument("--noise_scp", default="/root/sj-tmp/data/urgent2025_challenge/data/noise_train.scp")
    p.add_argument("--noise_probability", type=float, default=1.0)
    p.add_argument("--min_sir", type=float, default=-5)
    p.add_argument("--max_sir", type=float, default=2)
    p.add_argument("--min_snr", type=float, default=-5)
    p.add_argument("--max_snr", type=float, default=5)
    p.add_argument("--exp_dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--chunk_len", type=int, default=48000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--kce_lr", type=float, default=0.0)
    p.add_argument("--lr_decay", choices=["cosine", "exponential", "none"], default="cosine")
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--unfreeze_kce", action="store_true")
    p.add_argument("--unfreeze_kce_epoch", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--ddp", action="store_true")
    p.add_argument("--save_interval", type=int, default=0,
                   help="save an additional checkpoint every N training batches")
    p.add_argument("--lambda_int", type=float, default=0.0,
                   help="weight of interferer projection-energy suppression loss")
    args = p.parse_args()
    ddp = args.ddp or "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if ddp else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if ddp else 1
    if ddp:
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    os.makedirs(args.exp_dir, exist_ok=True)
    model, cfg = load_model_and_backbone(args)
    device = torch.device(f"cuda:{local_rank}" if ddp else "cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=args.unfreeze_kce)
    train_set = BilingualMixtureDataset(args.train_manifest, args.secondary_train_manifest,
        args.secondary_probability, args.noise_scp, args.noise_probability,
        args.min_sir, args.max_sir, args.min_snr, args.max_snr, args.chunk_len, True, False,
        args.single_speaker_probability)
    valid_set = None
    if args.valid_manifest:
        valid_set = BilingualMixtureDataset(args.valid_manifest, args.secondary_valid_manifest,
            args.secondary_probability, args.noise_scp, args.noise_probability, args.min_sir, args.max_sir,
            args.min_snr, args.max_snr, args.chunk_len, False, True)
    train_sampler = BilingualSpeakerBalancedSampler(
        train_set, num_replicas=world if ddp else 1, rank=rank)
    valid_sampler = DistributedSampler(valid_set, shuffle=False) if ddp and valid_set else None
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                       pin_memory=True, persistent_workers=args.num_workers > 0,
                       collate_fn=collate)
    train_loader = DataLoader(train_set, sampler=train_sampler, shuffle=train_sampler is None, **loader_args)
    valid_loader = DataLoader(valid_set, sampler=valid_sampler, shuffle=False, **loader_args) if valid_set else None
    set_kce_trainable(model, args.unfreeze_kce)
    core = model.module if hasattr(model, "module") else model
    param_core = core.base_model if hasattr(core, "base_model") else core
    dae_params = [p for n,p in param_core.named_parameters() if not n.startswith("asr_encoder.") and p.requires_grad]
    kce_params = [p for n,p in param_core.named_parameters() if n.startswith("asr_encoder.") and p.requires_grad]
    groups = [{"params": dae_params, "lr": args.lr}]
    if hasattr(core, "gtcrn"):
        gtcrn_params = [p for p in core.gtcrn.parameters() if p.requires_grad]
        if gtcrn_params:
            groups.append({"params": gtcrn_params,
                           "lr": args.gtcrn_lr if args.gtcrn_lr > 0 else args.lr})
            print(f"gtcrn_optimizer_params={len(gtcrn_params)}", flush=True)
    if kce_params and args.kce_lr > 0:
        groups.append({"params": kce_params, "lr": args.kce_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = build_lr_scheduler(optimizer, args.lr_decay, args.epochs * len(train_loader), args.min_lr_ratio)
    scaler_amp = args.amp

    def save_step_checkpoint(step, epoch):
        state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        torch.save({"models": [state], "epoch": epoch, "step": step, "config": cfg},
                   Path(args.exp_dir) / f"checkpoint_step_{step}.pt")
        print(f"checkpoint_saved step={step} epoch={epoch}", flush=True)
    for epoch in range(1, args.epochs + 1):
        if args.unfreeze_kce_epoch and epoch == args.unfreeze_kce_epoch:
            set_kce_trainable(model, True)
            param_core = core.base_model if hasattr(core, "base_model") else core
            for p_ in param_core.asr_encoder.tcasr_encoder.parameters():
                if not any(p_ is q for q in optimizer.param_groups[-1]["params"]):
                    optimizer.param_groups.append({"params": [p_], "lr": args.kce_lr})
            print(f"stage=2 unfreeze_kce epoch={epoch}", flush=True)
        if train_sampler:
            train_sampler.set_epoch(epoch)
        run_epoch(model, train_loader, optimizer, device, scaler_amp, True, epoch, args.epochs, rank,
                  save_callback=save_step_checkpoint,
                  global_step_offset=(epoch - 1) * len(train_loader),
                  save_interval=args.save_interval, scheduler=scheduler, lambda_int=args.lambda_int)
        valid_loss = run_epoch(model, valid_loader, optimizer, device, scaler_amp, False, epoch, args.epochs, rank, lambda_int=args.lambda_int) if valid_loader else None
        if rank == 0:
            state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save({"models": [state], "epoch": epoch, "config": cfg},
                       Path(args.exp_dir) / f"checkpoint_{epoch}.pt")
            print(f"epoch={epoch} train_loss=see-above valid_loss={valid_loss} lr={[g['lr'] for g in optimizer.param_groups]}", flush=True)
    if ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
