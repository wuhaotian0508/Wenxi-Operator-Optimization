#!/usr/bin/env python3
import argparse, json, re
from pathlib import Path

from funasr import AutoModel


def norm(s):
    s = str(s or "").lower()
    return "".join(re.findall(r"[a-z0-9\u3400-\u9fff]+", s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.metadata.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [x for x in rows if x.get("estimate") and not x.get("error")]
    model = AutoModel(model="iic/SenseVoiceSmall", device=args.device, disable_update=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        paths = [x["raw_copy"] for x in batch] + [x["estimate"] for x in batch]
        outputs = model.generate(input=paths, batch_size=args.batch_size,
                                 language="auto", use_itn=False)
        for i, row in enumerate(batch):
            raw = outputs[i].get("text", "") if isinstance(outputs[i], dict) else str(outputs[i])
            est = outputs[i + len(batch)].get("text", "") if isinstance(outputs[i + len(batch)], dict) else str(outputs[i + len(batch)])
            kw = row.get("enrollment_text", "")
            results.append(dict(row, asr_raw=raw, asr_estimate=est,
                                keyword_hit_raw=norm(kw) in norm(raw),
                                keyword_hit_estimate=norm(kw) in norm(est)))
        print(f"[{min(start + len(batch), len(rows))}/{len(rows)}]", flush=True)
    args.out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in results) + "\n", encoding="utf-8")
    for split in ("all", "pos", "neg"):
        part = results if split == "all" else [x for x in results if x.get("split") == split]
        if not part: continue
        print(json.dumps({"split": split, "n": len(part),
                          "raw_hit": sum(x["keyword_hit_raw"] for x in part) / len(part),
                          "estimate_hit": sum(x["keyword_hit_estimate"] for x in part) / len(part)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
