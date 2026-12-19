#!/usr/bin/env python3
import argparse, json, shutil
from pathlib import Path
from types import SimpleNamespace

import sys
import torch
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from g2p_zh_en.g2p_zh_en import G2P
from g2p_en import G2p
from wesep.bin.train_joint_bilingual import load_model_and_backbone


def read_vocab(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) >= 2 and f[1].lstrip("-").isdigit():
            out[f[0]] = int(f[1])
    return out


def collect(root):
    rows = []
    paths = []
    for split in ("pos", "neg"):
        paths.extend(Path(root).glob(f"{split}/*/metadata.json"))
    for meta in sorted(paths):
        obj = json.loads(meta.read_text(encoding="utf-8"))
        obj["metadata_path"] = str(meta)
        obj["enrollment_path"] = str(meta.parent / "enrollment.wav")
        rows.append(obj)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testa", type=Path, default=Path("/root/sj-tmp/binghao.cai/TESTA"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    root = PROJECT_ROOT
    vocab = read_vocab(Path("/root/sj-tmp/data/Chinese_multi_manifest/phoneme2int.txt"))
    rows = collect(args.testa)
    if args.limit:
        rows = rows[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    done = {}
    meta_out = args.out / "metadata.jsonl"
    if meta_out.exists():
        for line in meta_out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                x = json.loads(line); done[x["sample_key"]] = x
    g2p_zh = G2P(); g2p_en = G2p()
    ns = SimpleNamespace(
        config=str(root / "examples/librimix/dae-tse/exp/backbone/config.yaml"),
        kce_checkpoint=str(root / "ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt"),
        kce_model_config=str(root / "examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml"),
        kce_frontend_config=str(root / "examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml"),
        backbone_checkpoint=str(args.checkpoint), unfreeze_kce=False)
    device = torch.device(args.device)
    model, _ = load_model_and_backbone(ns)
    model.to(device).eval()
    with meta_out.open("a", encoding="utf-8") as mf:
        for i, row in enumerate(rows, 1):
            key = row["sample_key"]
            if key in done and done[key].get("estimate") and Path(done[key]["estimate"]).exists():
                continue
            text = row.get("enrollment_text", "").strip()
            try:
                phones = (g2p_zh.g2p(language="zh-cn", text=text)
                          if any("\u4e00" <= c <= "\u9fff" for c in text)
                          else g2p_en(text))
                phones = [str(p).strip() for p in phones if str(p).strip()]
                missing = [p for p in phones if p not in vocab]
                if missing:
                    raise ValueError("unknown phones: " + repr(missing))
                arr, sr = sf.read(row["enrollment_path"], always_2d=True)
                wav = torch.from_numpy(arr).float().mean(1)
                if sr != 16000:
                    import torchaudio.functional as AF
                    wav = AF.resample(wav, sr, 16000)
                wb = wav.unsqueeze(0).to(device)
                kw = torch.tensor([[71] + [vocab[p] for p in phones] + [72]], dtype=torch.long, device=device)
                kw_len = torch.tensor([kw.shape[1]], dtype=torch.long, device=device)
                with torch.inference_mode():
                    est, _ = model(wb, torch.zeros(wb.size(0), 1, device=device),
                                   {"data_type": "TC-ASR", "data":
                                    {"mix_enroll": wb, "kw_label": kw, "kw_len": kw_len}})
                out_wav = args.out / row["split"] / f"{key}_estimate.wav"
                raw_wav = args.out / row["split"] / f"{key}_enroll.wav"
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(out_wav), est.squeeze(0).cpu().float().numpy(), 16000, subtype="PCM_16")
                shutil.copy2(row["enrollment_path"], raw_wav)
                result = dict(row, estimate=str(out_wav), raw_copy=str(raw_wav),
                              keyword_phones=phones, keyword_ids=[vocab[p] for p in phones],
                              checkpoint=str(args.checkpoint))
                mf.write(json.dumps(result, ensure_ascii=False) + "\n"); mf.flush()
                print(f"[{i}/{len(rows)}] {key} ok", flush=True)
            except Exception as e:
                result = dict(row, error=repr(e), checkpoint=str(args.checkpoint))
                mf.write(json.dumps(result, ensure_ascii=False) + "\n"); mf.flush()
                print(f"[{i}/{len(rows)}] {key} ERROR {e}", flush=True)


if __name__ == "__main__":
    main()
