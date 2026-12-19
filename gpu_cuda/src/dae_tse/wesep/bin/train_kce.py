"""Train the keyword cue encoder used by DAE-TSE.

The input manifest is JSONL. Each line must contain ``wav``, ``speaker`` and
``phn_label``; ``phn_label`` is a list of word-level phoneme-id lists.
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
import torch.distributed as dist
import torchaudio
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler

from kce.model.AEDKWSASRPhone import AEDKWSASRPhone
from wesep.dataset.processor import flatten_list


def read_jsonl(path):
    paths = path if isinstance(path, (list, tuple)) else [path]
    rows = []
    for one in paths:
        if not one:
            continue
        with open(one, encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def read_scp(path):
    if not path:
        return []
    scp_path = Path(path)
    root = scp_path.parent.parent
    items = []
    for line in scp_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        audio = fields[-1]
        audio_path = Path(audio)
        if not audio_path.is_absolute():
            audio_path = root / audio_path
        if audio_path.exists():
            items.append(str(audio_path))
    return items


def load_wav(path, sample_rate=16000):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return wav


def limit_librispeech_interferer(wav, item, sample_rate, rng, max_seconds=4.0):
    """Limit LibriSpeech only in the interferer branch; target is unrestricted."""
    path = str(item.get("wav", ""))
    speaker = str(item.get("speaker", ""))
    if "librispeech" not in path.lower() and not speaker.startswith("en_"):
        return wav
    limit = int(max_seconds * sample_rate)
    if wav.numel() <= limit:
        return wav
    start = rng.randrange(wav.numel() - limit + 1)
    return wav[start:start + limit]


class KCETrainDataset(Dataset):
    """Online two-speaker mixture dataset for positive keyword examples."""

    def __init__(self, manifest, sample_rate=16000, keyword_range=(2, 6), spk2id=None,
                 secondary_manifest=None, secondary_probability=0.0,
                 training=True, deterministic=False, augment=False,
                 noise_scp=None, noise_probability=0.0, min_snr=5.0, max_snr=15.0,
                 min_sir=-2.0, max_sir=5.0):
        self.items = read_jsonl(manifest)
        self.secondary_items = read_jsonl(secondary_manifest) if secondary_manifest else []
        self.secondary_probability = secondary_probability
        self.sample_rate = sample_rate
        self.keyword_range = keyword_range
        self.training = training
        self.deterministic = deterministic
        self.augment = augment and training
        self.noise_items = read_scp(noise_scp)
        self.noise_probability = noise_probability
        self.min_snr, self.max_snr = min_snr, max_snr
        self.min_sir, self.max_sir = min_sir, max_sir
        speakers = sorted({str(x["speaker"]) for x in self.items + self.secondary_items})
        self.spk2id = spk2id or {s: i for i, s in enumerate(speakers)}
        self.items = [x for x in self.items if str(x["speaker"]) in self.spk2id]
        self.by_speaker = {}
        self.secondary_by_speaker = {}
        for i, item in enumerate(self.items):
            self.by_speaker.setdefault(str(item["speaker"]), []).append(i)
        for item in self.secondary_items:
            self.secondary_by_speaker.setdefault(str(item["speaker"]), []).append(item)

    def __len__(self):
        return len(self.items)

    def _keyword(self, words, rng=None, item=None):
        rng = rng or random
        words = [flatten_list(w) for w in words]
        is_chinese = bool(item) and ("new_train_data" in str(item.get("wav", ""))
                                     or not str(item.get("speaker", "")).startswith("en_"))
        # Chinese always uses a 4-10 phone keyword, including manifests whose
        # phonemes are split into multiple groups. English keeps its original
        # word-based range.
        if is_chinese:
            phones = flatten_list(words)
            if not phones:
                return phones
            n = min(rng.randint(4, 10), len(phones))
            start = rng.randint(0, max(0, len(phones) - n))
            return phones[start:start + n]
        if len(words) == 1:
            phones = words[0]
            if not phones:
                return phones
            n = min(rng.randint(4, 10), len(phones))
            start = rng.randint(0, max(0, len(phones) - n))
            return phones[start:start + n]
        n = min(rng.randint(*self.keyword_range), len(words))
        start = rng.randint(0, max(0, len(words) - n))
        return flatten_list(words[start:start + n])

    def __getitem__(self, index):
        rng = random.Random(1000003 + index) if self.deterministic else random
        use_secondary = bool(self.secondary_items) and rng.random() < self.secondary_probability
        if use_secondary:
            speakers = sorted(self.secondary_by_speaker)
            speaker = speakers[rng.randrange(len(speakers))]
            item = self.secondary_by_speaker[speaker][rng.randrange(len(self.secondary_by_speaker[speaker]))]
        else:
            item = self.items[index % len(self.items)]
        target = load_wav(item["wav"], self.sample_rate)
        if self.augment:
            target = self._augment(target, rng)
        fixed_interferer = item.get("fixed_interferer_wav")
        if fixed_interferer:
            other = {"wav": fixed_interferer, "speaker": item.get("fixed_interferer_speaker", "fixed_interferer")}
        else:
            other_pool = self.items + self.secondary_items
            other = other_pool[rng.randrange(len(other_pool))]
            while str(other["speaker"]) == str(item["speaker"]) and len(other_pool) > 1:
                other = other_pool[rng.randrange(len(other_pool))]
        interferer = load_wav(other["wav"], self.sample_rate)
        interferer = limit_librispeech_interferer(interferer, other, self.sample_rate, rng)
        if self.augment:
            interferer = self._augment(interferer, rng)
        # Do not loop short speech. The mixture spans the longer utterance;
        # a short target is randomly placed in it, while a short interferer is
        # zero-padded at the end.
        nt, ni = target.numel(), interferer.numel()
        length = max(nt, ni)
        if nt < length:
            offset = rng.randrange(length - nt + 1)
            target = torch.nn.functional.pad(target, (offset, length - nt - offset))
        if ni < length:
            interferer = torch.nn.functional.pad(interferer, (0, length - ni))
        elif ni > length:
            start = rng.randrange(max(1, ni - length + 1))
            interferer = interferer[start:start + length]
        if self.noise_items and rng.random() < self.noise_probability:
            noise = load_wav(self.noise_items[rng.randrange(len(self.noise_items))], self.sample_rate)
            if noise.numel() < length:
                noise = torch.nn.functional.pad(noise, (0, length - noise.numel()))
            else:
                start = rng.randrange(max(1, noise.numel() - length + 1))
                noise = noise[start:start + length]
            target_rms = target.pow(2).mean().sqrt().clamp_min(1e-6)
            interferer_rms = interferer.pow(2).mean().sqrt().clamp_min(1e-6)
            noise_rms = noise.pow(2).mean().sqrt().clamp_min(1e-6)
            sir_db = rng.uniform(self.min_sir, self.max_sir)
            snr_db = rng.uniform(self.min_snr, self.max_snr)
            interferer = interferer * (target_rms / interferer_rms) * 10 ** (-sir_db / 20)
            noise = noise * (target_rms / noise_rms) * 10 ** (-snr_db / 20)
            mixture = target + interferer + noise
        else:
            mixture = rng.uniform(0.1, 0.9) * target + rng.uniform(0.1, 0.9) * interferer
        fixed_keyword = item.get("fixed_keyword_ids")
        keyword_ids = fixed_keyword if fixed_keyword is not None else self._keyword(item["phn_label"], rng, item)
        return {
            "wav": mixture,
            "path_target_wav": target,
            "path_interferer_wav": interferer,
            "phn_label": torch.tensor(flatten_list(item["phn_label"]), dtype=torch.long),
            "kw_label": torch.tensor(keyword_ids, dtype=torch.long),
            "speaker": self.spk2id[str(item["speaker"])],
        }

    @staticmethod
    def _augment(wav, rng):
        gain = rng.uniform(0.75, 1.25)
        wav = wav * gain
        if rng.random() < 0.5:
            rms = wav.pow(2).mean().sqrt().clamp_min(1e-5)
            noise = torch.randn_like(wav) * rms * rng.uniform(0.005, 0.03)
            wav = wav + noise
        return wav.clamp(-1.0, 1.0)


class SpeakerBalancedSampler(Sampler):
    """Draw primary utterances by uniformly sampling speakers."""
    def __init__(self, dataset, num_replicas=1, rank=0, seed=1337):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples = (len(dataset) + num_replicas - 1) // num_replicas
        self.total_size = self.num_samples * num_replicas
        self.speakers = sorted(dataset.by_speaker)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices = []
        for _ in range(self.total_size):
            spk = self.speakers[int(torch.randint(len(self.speakers), (1,), generator=generator))]
            choices = self.dataset.by_speaker[spk]
            index = choices[int(torch.randint(len(choices), (1,), generator=generator))]
            indices.append(index)
        return iter(indices[self.rank:self.total_size:self.num_replicas])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


class KCEDataParallel(torch.nn.DataParallel):
    """DataParallel that splits the variable-length phoneme stream by sample."""

    @staticmethod
    def _split_batch(batch, n):
        batch_size = batch[0].size(0)
        chunks = []
        for start, end in zip(
                range(0, batch_size, (batch_size + n - 1) // n),
                range((batch_size + n - 1) // n, batch_size + (batch_size + n - 1) // n, (batch_size + n - 1) // n)):
            end = min(end, batch_size)
            if start >= end:
                continue
            phn_start = int(batch[3][:start].sum())
            phn_end = int(batch[3][:end].sum())
            local_sph = batch[1][start:end]
            local_kw = batch[5][start:end]
            chunks.append((
                batch[0][start:end, :int(local_sph.max())], local_sph,
                batch[2][phn_start:phn_end], batch[3][start:end],
                batch[4][start:end, :int(local_kw.max())], local_kw,
                batch[6][start:end], batch[7][start:end],
                batch[8][start:end, :int(batch[9][start:end].max())], batch[9][start:end],
                batch[10][start:end, :int(batch[11][start:end].max())], batch[11][start:end],
            ))
        return chunks

    def scatter(self, inputs, kwargs, device_ids):
        chunks = self._split_batch(inputs[0], len(device_ids))
        scattered = []
        for device_id, chunk in zip(device_ids, chunks):
            device = torch.device("cuda", device_id)
            chunk = tuple(x.to(device, non_blocking=True) if torch.is_tensor(x) else x
                          for x in chunk)
            scattered.append((chunk,))
        return tuple(scattered), tuple({} for _ in scattered)


def collate(batch, frame_length=25, frame_shift=10, num_mel_bins=80):
    fbanks = [torchaudio.compliance.kaldi.fbank(
        x["wav"].unsqueeze(0), num_mel_bins=num_mel_bins,
        frame_length=frame_length, frame_shift=frame_shift) for x in batch]
    sph_len = torch.tensor([x.size(0) for x in fbanks], dtype=torch.long)
    sph_input = pad_sequence(fbanks, batch_first=True)
    phn = [x["phn_label"] for x in batch]
    kw = [torch.cat([torch.tensor([71]), x["kw_label"], torch.tensor([72])]) for x in batch]
    path_target = [torchaudio.compliance.kaldi.fbank(
        x["path_target_wav"].unsqueeze(0), num_mel_bins=num_mel_bins,
        frame_length=frame_length, frame_shift=frame_shift) for x in batch]
    path_interferer = [torchaudio.compliance.kaldi.fbank(
        x["path_interferer_wav"].unsqueeze(0), num_mel_bins=num_mel_bins,
        frame_length=frame_length, frame_shift=frame_shift) for x in batch]
    path_target_len = torch.tensor([x.size(0) for x in path_target], dtype=torch.long)
    path_interferer_len = torch.tensor([x.size(0) for x in path_interferer], dtype=torch.long)
    return (
        sph_input, sph_len, torch.cat(phn), torch.tensor([x.numel() for x in phn]),
        pad_sequence(kw, batch_first=True), torch.tensor([x.numel() for x in kw]),
        torch.ones(len(batch)), torch.tensor([x["speaker"] for x in batch], dtype=torch.long),
        pad_sequence(path_target, batch_first=True), path_target_len,
        pad_sequence(path_interferer, batch_first=True), path_interferer_len,
    )


def load_model(config_path, num_speakers, init_checkpoint=None):
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config = copy.deepcopy(config)
    if config.get("sv_net_config"):
        config["sv_net_config"]["num_classes"] = num_speakers
    config["loss_weight"] = {"phn_ctc": 1.0, "sv_ce": 0.5}
    model = AEDKWSASRPhone(**config)
    if init_checkpoint:
        state = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        state = state.get("model", state.get("models", [state])[0])
        current = model.state_dict()
        compatible = {}
        expanded = []
        for key, value in state.items():
            if key not in current:
                continue
            target = current[key]
            if target.shape == value.shape:
                compatible[key] = value
            # Preserve the released English rows when expanding the phoneme
            # vocabulary for Chinese.  The additional rows remain at the
            # model's random initialization.
            elif (key in {"phn_emb.emb.weight",
                          "asr_phn_criterion.linear_project.weight",
                          "asr_phn_criterion.linear_project.bias"}
                  and target.ndim == value.ndim
                  and target.shape[1:] == value.shape[1:]
                  and target.shape[0] > value.shape[0]):
                expanded_value = target.detach().clone()
                expanded_value[:value.shape[0]] = value
                compatible[key] = expanded_value
                expanded.append(f"{key}:{tuple(value.shape)}->{tuple(target.shape)}")
        missing, _ = model.load_state_dict(compatible, strict=False)
        print(f"loaded={len(compatible)} expanded={expanded} missing={len(missing)} "
              f"skipped={len(state) - len(compatible)}")
    return model


def set_kce_stage(model, freeze_audio):
    """Freeze the acoustic encoder for the warm-up stage of adaptation."""
    core = model.module if hasattr(model, "module") else model
    audio_prefixes = (
        "au_conv", "au_conv_trans", "speech_input_projection",
        "speech_pe_module", "speech_transformer",
    )
    frozen = 0
    trainable = 0
    for name, parameter in core.named_parameters():
        should_freeze = freeze_audio and name.startswith(audio_prefixes)
        parameter.requires_grad_(not should_freeze)
        if should_freeze:
            frozen += parameter.numel()
        else:
            trainable += parameter.numel()
    return frozen, trainable


def soft_monotonic_path_score(att, temperature=0.05):
    """Differentiable approximation of the best strict monotonic path."""
    k, t = att.shape
    if t < k:
        return att.new_zeros(())
    tau = max(float(temperature), 1e-4)
    dp = att[0]
    neg_inf = -1e4
    for i in range(1, k):
        # Strict prefix reduction: predecessor time must be < current time.
        prefix = tau * torch.logcumsumexp(dp / tau, dim=0)
        prefix = torch.cat([dp.new_full((1,), neg_inf), prefix[:-1]])
        dp = att[i] + prefix
    return tau * torch.logsumexp(dp / tau, dim=0) / k


def path_margin_loss(target_maps, interferer_maps, margin=0.05, temperature=0.05):
    losses = []
    for tar, intr in zip(target_maps, interferer_maps):
        tar_score = soft_monotonic_path_score(tar, temperature)
        int_score = soft_monotonic_path_score(intr, temperature)
        losses.append(torch.relu(tar.new_tensor(float(margin)) - tar_score + int_score))
    return torch.stack(losses).mean() if losses else target_maps[0].new_zeros(())


def run_epoch(model, loader, optimizer, device, train=True, amp=False, max_batches=0,
              epoch=0, total_epochs=1, other_batches=0, rank=0,
              exp_dir=None, spk2id=None, save_interval=10000, log_name=None, scheduler=None,
              path_loss_weight=0.0, path_margin=0.05, path_temperature=0.05):
    model.train(train)
    total = 0.0
    epoch_start = time.time()
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch = tuple(x.to(device) if torch.is_tensor(x) else x for x in batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss, detail = model(batch)
            path_loss = loss.detach().new_zeros(())
            if path_loss_weight > 0:
                core = model.module if hasattr(model, "module") else model
                target_maps = core.forward_attention(batch[8], batch[9], batch[4], batch[5])
                interferer_maps = core.forward_attention(batch[10], batch[11], batch[4], batch[5])
                path_loss = path_margin_loss(target_maps, interferer_maps, path_margin, path_temperature)
                loss = loss + path_loss_weight * path_loss
            # DataParallel gathers scalar losses from each GPU into a vector.
            if loss.ndim:
                loss = loss.mean()
            ctc_loss = detail["phn_ctc_loss"]
            sv_loss = detail.get("sv_ce_loss", loss.detach().new_zeros(()))
            sv_acc = detail.get("sv_acc", loss.detach().new_zeros(()))
            if ctc_loss.ndim:
                ctc_loss = ctc_loss.mean()
            if sv_loss.ndim:
                sv_loss = sv_loss.mean()
            if sv_acc.ndim:
                sv_acc = sv_acc.mean()
        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            if (rank == 0 and exp_dir and save_interval > 0
                    and (batch_index + 1) % save_interval == 0):
                state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
                torch.save({
                    "model": state_dict,
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "batch": batch_index + 1,
                    "spk2id": spk2id,
                }, Path(exp_dir) / f"step_e{epoch:03d}_b{batch_index + 1:06d}.pt")
        total += float(loss.detach())
        log_metrics = torch.stack([loss.detach(), ctc_loss.detach(),
                                   sv_loss.detach(), sv_acc.detach(), path_loss.detach()])
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(log_metrics, op=dist.ReduceOp.SUM)
            log_metrics /= dist.get_world_size()
        if rank == 0 and ((batch_index + 1) % 100 == 0 or batch_index + 1 == total_batches):
            elapsed = time.time() - epoch_start
            done = batch_index + 1
            current_remaining = max(total_batches - done, 0)
            future_remaining = max(total_epochs - epoch, 0) * (total_batches + other_batches)
            if train:
                total_remaining = current_remaining + other_batches + future_remaining
            else:
                total_remaining = current_remaining + future_remaining
            eta = elapsed / max(done, 1) * total_remaining
            print(f"[{log_name or ('train' if train else 'valid')}] epoch={epoch}/{total_epochs} "
                  f"batch={done}/{total_batches} elapsed={elapsed / 60:.1f}m "
                  f"total_eta={eta / 60:.1f}m loss={log_metrics[0].item():.4f} "
                  f"ctc={log_metrics[1].item():.4f} speaker_ce={log_metrics[2].item():.4f} "
                  f"speaker_acc={log_metrics[3].item():.4f} path={log_metrics[4].item():.4f}", flush=True)
    return total / max(1, len(loader))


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
    p.add_argument("--model_config", required=True)
    p.add_argument("--train_manifest", required=True, nargs="+")
    p.add_argument("--valid_manifest", required=True, nargs="+")
    p.add_argument("--secondary_train_manifest", default=None, nargs="+")
    p.add_argument("--secondary_valid_manifest", default=None, nargs="+")
    p.add_argument("--secondary_probability", type=float, default=0.0)
    p.add_argument("--no_speaker_balanced", action="store_true")
    p.add_argument("--no_augment", action="store_true")
    p.add_argument("--noise_scp", default="/root/sj-tmp/data/urgent2025_challenge/data/noise_train.scp")
    p.add_argument("--noise_probability", type=float, default=1.0)
    p.add_argument("--min_snr", type=float, default=5.0)
    p.add_argument("--max_snr", type=float, default=15.0)
    p.add_argument("--min_sir", type=float, default=-2.0)
    p.add_argument("--max_sir", type=float, default=5.0)
    p.add_argument("--init_checkpoint", default=None)
    p.add_argument("--exp_dir", required=True)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--unfrozen_lr", type=float, default=1e-4)
    p.add_argument("--lr_decay", choices=["cosine", "exponential", "none"], default="cosine")
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--freeze_audio_epochs", type=int, default=1)
    p.add_argument("--no_freeze_audio", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--max_batches", type=int, default=0)
    p.add_argument("--ddp", action="store_true")
    p.add_argument("--save_interval", type=int, default=0)
    p.add_argument("--keep_last", type=int, default=3)
    p.add_argument("--path_loss_weight", type=float, default=0.0,
                   help="Weight of differentiable target/interferer path-margin loss")
    p.add_argument("--path_margin", type=float, default=0.05)
    p.add_argument("--path_temperature", type=float, default=0.05)
    args = p.parse_args()
    noise_kwargs = dict(noise_scp=args.noise_scp,
                        noise_probability=args.noise_probability,
                        min_snr=args.min_snr, max_snr=args.max_snr,
                        min_sir=args.min_sir, max_sir=args.max_sir)
    ddp = args.ddp or "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if ddp else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if ddp else 0
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if ddp else 1
    if ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    os.makedirs(args.exp_dir, exist_ok=True)

    all_manifests = []
    for manifests in (args.train_manifest, args.valid_manifest,
                      args.secondary_train_manifest, args.secondary_valid_manifest):
        if manifests:
            all_manifests.extend(manifests if isinstance(manifests, list) else [manifests])
    all_speakers = set()
    for manifest in all_manifests:
        all_speakers.update(str(x["speaker"]) for x in read_jsonl(manifest))
    # Preserve the speaker-ID namespace from the initialization checkpoint.
    # Rebuilding IDs from a subset changes the classifier semantics and can
    # silently force the speaker head to random initialization.
    spk2id = None
    if args.init_checkpoint:
        try:
            init_state = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
            saved_spk2id = init_state.get("spk2id")
            if isinstance(saved_spk2id, dict) and saved_spk2id:
                spk2id = {str(k): int(v) for k, v in saved_spk2id.items()}
        except Exception as exc:
            if rank == 0:
                print(f"warning: cannot load checkpoint spk2id: {exc}", flush=True)
    if spk2id is None:
        spk2id = {speaker: i for i, speaker in enumerate(sorted(all_speakers))}
    else:
        next_id = max(spk2id.values(), default=-1) + 1
        for speaker in sorted(all_speakers):
            if speaker not in spk2id:
                spk2id[speaker] = next_id; next_id += 1
    if rank == 0:
        print(f"speaker_classes={len(spk2id)} checkpoint_speaker_map={bool(args.init_checkpoint)}", flush=True)

    train_set = KCETrainDataset(
        args.train_manifest, spk2id=spk2id,
        secondary_manifest=args.secondary_train_manifest,
        secondary_probability=args.secondary_probability,
        training=True, augment=not args.no_augment, **noise_kwargs)
    valid_zh_set = KCETrainDataset(
        args.valid_manifest, spk2id=train_set.spk2id,
        secondary_manifest=args.secondary_valid_manifest,
        secondary_probability=0.0, training=False, deterministic=True, **noise_kwargs)
    valid_en_set = None
    if args.secondary_valid_manifest:
        valid_en_set = KCETrainDataset(
            args.secondary_valid_manifest, spk2id=train_set.spk2id,
            secondary_manifest=args.valid_manifest,
            secondary_probability=0.0, training=False, deterministic=True, **noise_kwargs)

    if args.no_speaker_balanced:
        train_sampler = DistributedSampler(train_set, shuffle=True) if ddp else None
    else:
        train_sampler = SpeakerBalancedSampler(
            train_set, num_replicas=world_size if ddp else 1, rank=rank)
    valid_zh_sampler = DistributedSampler(valid_zh_set, shuffle=False) if ddp else None
    valid_en_sampler = (DistributedSampler(valid_en_set, shuffle=False)
                        if ddp and valid_en_set is not None else None)
    kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=True, collate_fn=collate,
                  persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=False, sampler=train_sampler, **kwargs)
    valid_zh_loader = DataLoader(valid_zh_set, shuffle=False,
                                 sampler=valid_zh_sampler, **kwargs)
    valid_en_loader = (DataLoader(valid_en_set, shuffle=False,
                                  sampler=valid_en_sampler, **kwargs)
                       if valid_en_set is not None else None)

    device = torch.device(f"cuda:{local_rank}" if ddp else
                          (args.device if torch.cuda.is_available() else "cpu"))
    model = load_model(args.model_config, len(train_set.spk2id), args.init_checkpoint).to(device)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=True)
        if rank == 0:
            print(f"using DDP on {world_size} GPUs", flush=True)
    elif device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"using DataParallel on {torch.cuda.device_count()} GPUs", flush=True)
        model = KCEDataParallel(model)

    freeze_epochs = 0 if args.no_freeze_audio else max(0, args.freeze_audio_epochs)
    frozen, trainable = set_kce_stage(model, freeze_audio=freeze_epochs > 0)
    if rank == 0:
        print(f"speaker_balanced={not args.no_speaker_balanced} augment={not args.no_augment}", flush=True)
        print(f"stage=1 {'frozen_audio' if freeze_epochs else 'all_trainable'} "
              f"frozen_params={frozen} trainable_params={trainable}", flush=True)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scheduler = build_lr_scheduler(optimizer, args.lr_decay, args.epochs * len(train_loader), args.min_lr_ratio)

    best_valid = float("inf")
    for epoch in range(1, args.epochs + 1):
        if epoch == freeze_epochs + 1 and freeze_epochs > 0:
            frozen, trainable = set_kce_stage(model, freeze_audio=False)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.unfrozen_lr)
            scheduler = build_lr_scheduler(optimizer, args.lr_decay, (args.epochs - epoch + 1) * len(train_loader), args.min_lr_ratio)
            if rank == 0:
                print(f"stage=2 all_trainable lr={args.unfrozen_lr} "
                      f"frozen_params={frozen} trainable_params={trainable}", flush=True)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss = run_epoch(
            model, train_loader, optimizer, device, True, args.amp,
            args.max_batches, epoch, args.epochs,
            len(valid_zh_loader) + (len(valid_en_loader) if valid_en_loader else 0),
            rank, args.exp_dir, train_set.spk2id, args.save_interval,
            log_name="train", scheduler=scheduler, path_loss_weight=args.path_loss_weight,
            path_margin=args.path_margin, path_temperature=args.path_temperature)
        with torch.no_grad():
            valid_zh_loss = run_epoch(
                model, valid_zh_loader, optimizer, device, False, args.amp,
                args.max_batches, epoch, args.epochs, len(train_loader), rank,
                log_name="valid_zh", path_loss_weight=args.path_loss_weight,
                path_margin=args.path_margin, path_temperature=args.path_temperature)
            valid_en_loss = None
            if valid_en_loader is not None:
                valid_en_loss = run_epoch(
                    model, valid_en_loader, optimizer, device, False, args.amp,
                    args.max_batches, epoch, args.epochs, len(train_loader), rank,
                    log_name="valid_en", path_loss_weight=args.path_loss_weight,
                    path_margin=args.path_margin, path_temperature=args.path_temperature)
        valid_batches = len(valid_zh_loader) + (len(valid_en_loader) if valid_en_loader else 0)
        valid_loss = (valid_zh_loss * len(valid_zh_loader) +
                      (valid_en_loss * len(valid_en_loader) if valid_en_loss is not None else 0.0)) / max(1, valid_batches)
        if ddp:
            values = [train_loss, valid_loss, valid_zh_loss, valid_en_loss or 0.0]
            losses = torch.tensor(values, device=device)
            dist.all_reduce(losses, op=dist.ReduceOp.SUM)
            train_loss, valid_loss, valid_zh_loss, valid_en_reduced = (losses / world_size).tolist()
            if valid_en_loss is not None:
                valid_en_loss = valid_en_reduced
        if rank == 0:
            extra = f" valid_zh={valid_zh_loss:.4f}"
            if valid_en_loss is not None:
                extra += f" valid_en={valid_en_loss:.4f}"
            print(f"epoch={epoch} train_loss={train_loss:.4f} "
                  f"valid_loss={valid_loss:.4f}{extra}", flush=True)
            state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            state = {"model": state_dict, "epoch": epoch,
                     "spk2id": train_set.spk2id,
                     "valid_loss": float(valid_loss)}
            out_dir = Path(args.exp_dir)
            epoch_path = out_dir / f"epoch_{epoch - 1}.pt"
            tmp_path = out_dir / f".epoch_{epoch - 1}.pt.tmp"
            torch.save(state, tmp_path)
            tmp_path.replace(epoch_path)
            if valid_loss < best_valid:
                best_valid = float(valid_loss)
                best_tmp = out_dir / ".best.pt.tmp"
                torch.save(state, best_tmp)
                best_tmp.replace(out_dir / "best.pt")
                print(f"best_checkpoint=epoch_{epoch - 1}.pt valid_loss={best_valid:.4f}", flush=True)
                epoch_files = sorted(out_dir.glob("epoch_*.pt"),
                                     key=lambda x: int(x.stem.split("_")[1]))
                for old_path in epoch_files[:-max(1, args.keep_last)]:
                    old_path.unlink(missing_ok=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
