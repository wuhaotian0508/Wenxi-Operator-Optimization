#!/usr/bin/env python3
"""Offline Nano ASR benchmark. RTF excludes loading and warmup."""
import argparse
import json
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--decoder', choices=['qwen', 'ctc'], default='qwen', help='CTC is faster but uses different decoding; evaluate accuracy separately')
    parser.add_argument('--packed', action='store_true', help='Pack Q/K/V and gate/up projections on the Qwen path')
    parser.add_argument('--timestamps', action='store_true', help='Qwen route: also compute CTC timestamps')
    parser.add_argument('--model', default='model/nano/Fun-ASR-Nano-2512')
    parser.add_argument('--audio', default='examples/command.wav')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--output', default='output/nano_optimized.json')
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error('runs must be positive and warmup nonnegative')
    import torch
    import soundfile as sf
    from tsasr_f210.device import accelerator
    print('Initializing accelerator...', flush=True)
    backend = accelerator(args.device)
    print('Importing ASR runtime...', flush=True)
    from funasr import AutoModel
    print('Loading Nano ASR...', flush=True)
    started = time.perf_counter()
    # 310B uses FP16; the original model config requests BF16.
    from transformers.modeling_utils import no_init_weights
    # The local checkpoint supplies every parameter (verified by FunASR).
    with no_init_weights():
        wrapper = AutoModel(model=str(Path(args.model).resolve()), device='cpu',
                            disable_update=True, llm_conf={'llm_dtype': 'fp32', 'load_kwargs': {'attn_implementation': 'eager'}},
                            trust_remote_code=False)
    if args.decoder == 'ctc':
        from tsasr_f210.ctc import prepare_ctc
        wrapper.model = prepare_ctc(wrapper.model, args.device)
    else:
        wrapper.model.llm.half()
        wrapper.model.llm_dtype = 'fp16'
        wrapper.model = wrapper.model.to(args.device).eval()
        if args.device.startswith('npu'):
            from tsasr_f210.npu_ops import adapt_nano, optimize_nano
            adapt_nano(wrapper.model)
            optimize_nano(wrapper.model)
            if args.packed:
                from tsasr_f210.npu_ops import fuse_qwen
                fuse_qwen(wrapper.model)
        if not args.timestamps:
            wrapper.model.ctc_decoder = None
    wrapper.kwargs['device'] = args.device
    backend.synchronize()
    load_seconds = time.perf_counter() - started
    print(f'Model ready after {load_seconds:.3f}s; starting inference', flush=True)
    info = sf.info(args.audio)
    torch.manual_seed(20260904)
    times, texts, warmup_times = [], [], []
    with torch.inference_mode(), torch.autocast(args.device.split(':')[0], dtype=torch.float16):
        for index in range(args.warmup + args.runs):
            backend.synchronize()
            started = time.perf_counter()
            if args.decoder == 'ctc':
                from tsasr_f210.ctc import decode_ctc
                result = decode_ctc(wrapper.model, wrapper.kwargs['frontend'], Path(args.audio).resolve(), args.device)
            else:
                result = wrapper.generate(input=str(Path(args.audio).resolve()),
                                          device=args.device, llm_dtype='fp16', max_length=64,
                                          llm_kwargs={'do_sample': False, 'num_beams': 1})
            backend.synchronize()
            elapsed = time.perf_counter() - started
            print(json.dumps({'iteration': index, 'seconds': elapsed, 'result': result}, ensure_ascii=False), flush=True)
            if index < args.warmup:
                warmup_times.append(elapsed)
            if index >= args.warmup:
                times.append(elapsed)
                texts.append(result)
    report = dict(decoder=args.decoder, timestamps=args.timestamps, neural_compute="NPU" if args.device.startswith("npu") else args.device,
                  cpu_work="audio I/O, resampling, fbank, text decoding and generation control", device=args.device, torch=torch.__version__, audio=args.audio,
                  audio_seconds=info.duration, load_seconds=load_seconds,
                  warmup=args.warmup, warmup_seconds=warmup_times, seconds=times, mean_seconds=sum(times)/len(times),
                  rtf=sum(times)/len(times)/info.duration, results=texts,
                  allocated_mb=backend.memory_allocated()/1024**2)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
