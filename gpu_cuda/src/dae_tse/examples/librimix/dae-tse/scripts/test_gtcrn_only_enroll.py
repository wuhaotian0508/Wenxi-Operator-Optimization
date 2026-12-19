"""Run GTCRN only on selected datasetA enrollment wav files."""
from pathlib import Path
import json
import sys

import soundfile as sf
import torch

from wesep.modules.gtcrn_frontend import GTCRNPreEnhance


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = Path("/root/sj-tmp/binghao.cai/TESTA/pos")
OUT_ROOT = ROOT / "demo/datasetA_pos_1_4_gtcrn_only"
CKPT = ROOT / "gtcrn/checkpoints/model_trained_on_dns3.tar"
IDS = ["pos_000001", "pos_000002", "pos_000003", "pos_000004"]


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Reuse the frontend implementation, but call enhance() directly so that
    # neither KCE nor DAE-TSE is involved.
    frontend = GTCRNPreEnhance(torch.nn.Identity(), CKPT, trainable=False).to(device)
    frontend.eval()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    for sample_id in IDS:
        source = SRC_ROOT / sample_id / "enrollment.wav"
        wav, sr = sf.read(source, dtype="float32", always_2d=False)
        if sr != 16000:
            raise ValueError(f"{source}: expected 16 kHz, got {sr}")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        x = torch.from_numpy(wav).unsqueeze(0).to(device)
        with torch.inference_mode():
            enhanced = frontend.enhance(x)[0].cpu().numpy()
        original_out = OUT_ROOT / f"{sample_id}_original.wav"
        enhanced_out = OUT_ROOT / f"{sample_id}_gtcrn.wav"
        sf.write(original_out, wav, sr)
        sf.write(enhanced_out, enhanced, sr)
        records.append({
            "sample_key": sample_id,
            "source": str(source),
            "original": str(original_out),
            "gtcrn": str(enhanced_out),
            "processing": "GTCRN only",
            "sample_rate": sr,
        })
        print(f"{sample_id} ok", flush=True)
    (OUT_ROOT / "metadata.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    print(f"wrote {len(records)} to {OUT_ROOT}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
