#!/usr/bin/env python3
"""End-to-end benchmark of a static Nano CTC OM model."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--om', default='output/ctc_64.om')
    p.add_argument('--frames', type=int, default=64)
    p.add_argument('--audio', default='examples/command.wav')
    p.add_argument('--runs', type=int, default=10)
    p.add_argument('--output', default='output/om_benchmark.json')
    a = p.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from funasr.frontends.wav_frontend import WavFrontend
    from funasr.tokenizer.whisper_tokenizer import SenseVoiceTokenizer
    from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank
    from tsasr_f210.acl_model import OmModel
    from tsasr_f210.ctc import load_waveform
    torch.set_num_threads(4)
    root = Path('model/nano/Fun-ASR-Nano-2512')
    config = yaml.safe_load((root / 'config.yaml').read_text())
    frontend = WavFrontend(**config['frontend_conf'])
    tokenizer = SenseVoiceTokenizer(vocab_path=str(root / 'multilingual.tiktoken'))
    model = OmModel(a.om)
    times, texts, kernel_times = [], [], []
    try:
        for index in range(a.runs + 1):
            start = time.perf_counter()
            audio = load_waveform(a.audio)
            speech, lens = extract_fbank(audio, frontend=frontend)
            length = int(lens.item())
            if length > a.frames:
                raise ValueError(f'{length} feature frames exceed compiled bucket {a.frames}; export a larger bucket')
            features = np.zeros((1, a.frames, 560), dtype=np.float32)
            features[:, :length] = speech.numpy()
            kernel_start = time.perf_counter()
            ids = model([features, np.asarray([length], dtype=np.int32)])[:length]
            kernel_seconds = time.perf_counter() - kernel_start
            keep = np.r_[True, ids[1:] != ids[:-1]]
            ids = ids[keep]
            text = tokenizer.decode(ids[ids != 60514].tolist()).replace('<|nospeech|>', '')
            seconds = time.perf_counter() - start
            print(json.dumps(dict(iteration=index, seconds=seconds, graph_seconds=kernel_seconds, text=text), ensure_ascii=False), flush=True)
            if index:
                times.append(seconds)
                texts.append(text)
                kernel_times.append(kernel_seconds)
    finally:
        model.close()
    report = dict(audio=a.audio, audio_seconds=sf.info(a.audio).duration,
                  frames=a.frames, om=a.om, seconds=times, mean_seconds=float(np.mean(times)),
                  rtf=float(np.mean(times))/sf.info(a.audio).duration,
                  graph_seconds=kernel_times, texts=texts,
                  neural_backend='Ascend OM / ACL', cpu_work='audio I/O, resampling, fbank, CTC collapse and text decoding')
    Path(a.output).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
