#!/usr/bin/env python3
"""Compare NPU ASR routes in one resident process."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--audio', default='examples/command.wav')
    p.add_argument('--validation-audio', action='append', default=[])
    p.add_argument('--output', default='output/optimization.json')
    args = p.parse_args()
    import torch
    import soundfile as sf
    from tsasr_f210.device import accelerator
    from tsasr_f210.npu_ops import adapt_nano, optimize_nano
    backend = accelerator('npu:0')
    from funasr import AutoModel
    from transformers.modeling_utils import no_init_weights
    with no_init_weights():
        wrapper = AutoModel(model=str(Path('model/nano/Fun-ASR-Nano-2512').resolve()),
                            device='cpu', disable_update=True,
                            llm_conf={'llm_dtype': 'fp32', 'load_kwargs': {'attn_implementation': 'eager'}})
    nano = wrapper.model
    nano.llm.half()
    nano.llm_dtype = 'fp16'
    nano.to('npu:0').eval()
    adapt_nano(nano)
    wrapper.kwargs['device'] = 'npu:0'
    audio_seconds = sf.info(args.audio).duration
    reports = {}
    ctc_decoder = nano.ctc_decoder

    def generate():
        return wrapper.generate(input=str(Path(args.audio).resolve()), device='npu:0',
                                llm_dtype='fp16', max_length=64,
                                llm_kwargs={'do_sample': False, 'num_beams': 1})

    def measure(name, fn):
        times, texts = [], []
        for i in range(args.runs + 1):
            backend.synchronize()
            start = time.perf_counter()
            result = fn()
            backend.synchronize()
            elapsed = time.perf_counter() - start
            print(json.dumps(dict(route=name, iteration=i, seconds=elapsed, result=result), ensure_ascii=False), flush=True)
            if i:
                times.append(elapsed)
                texts.append(result)
        reports[name] = dict(seconds=times, mean_seconds=sum(times)/len(times),
                             rtf=sum(times)/len(times)/audio_seconds, results=texts)
        Path(args.output).write_text(json.dumps(dict(audio=args.audio, audio_seconds=audio_seconds, routes=reports), ensure_ascii=False, indent=2))

    with torch.inference_mode(), torch.autocast('npu', dtype=torch.float16):
        measure('baseline_timestamps', generate)
        nano.ctc_decoder = None
        measure('text_only', generate)
        optimize_nano(nano)
        measure('npu_text_only', generate)
        from tsasr_f210.npu_ops import fuse_qwen
        fuse_qwen(nano)
        measure('npu_packed_qwen', generate)
        nano.ctc_decoder = ctc_decoder
        from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank

        def ctc():
            waveform = load_audio_text_image_video(str(Path(args.audio).resolve()), fs=16000)
            speech, lengths = extract_fbank(waveform, frontend=wrapper.kwargs['frontend'])
            encoded, encoded_lengths = nano.encode(speech.to('npu:0'), lengths.to('npu:0'))
            decoded, _ = nano.ctc_decoder(encoded, encoded_lengths)
            # Argmax of logits equals argmax of log_softmax; omit the latter.
            ids = nano.ctc.ctc_lo(decoded).argmax(dim=-1)[0]
            ids = torch.unique_consecutive(ids)
            ids = ids[ids != nano.blank_id].cpu().tolist()
            return [{'text': nano.ctc_tokenizer.decode(ids).replace('<|nospeech|>', '')}]
        measure('npu_ctc', ctc)
        comparisons = []
        for audio in args.validation_audio:
            args.audio = audio
            nano.ctc_decoder = None
            qwen_result = generate()
            nano.ctc_decoder = ctc_decoder
            ctc_result = ctc()
            comparisons.append(dict(audio=audio, qwen=qwen_result, ctc=ctc_result))
            print(json.dumps(comparisons[-1], ensure_ascii=False), flush=True)
        if comparisons:
            target = Path(args.output)
            report = json.loads(target.read_text())
            report['additional_audio'] = comparisons
            target.write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
