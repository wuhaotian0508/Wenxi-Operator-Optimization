#!/usr/bin/env python3
"""Original-shape convolution orientation/layout screen; exact outputs first."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixture', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--repeats', type=int, default=30)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import torch_npu
    from benchmark_caibinghao_nano import exclusive_npu_lock
    from tsasr_f210.device import accelerator
    result = dict(status='running', modes=[], scope='operator diagnostic only; no full-model acceleration claim')
    def save():
        (args.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    save()
    with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')):
        accelerator('npu:0')
        packet = torch.load(args.fixture, map_location='cpu', weights_only=False)
        value, weight = packet['input'].to('npu:0'), packet['weight'].to('npu:0')
        result['fixture_metadata'] = packet['metadata']
        groups = weight.shape[0]
        def build(name):
            if name == 'native_1d':
                return lambda: torch.nn.functional.conv1d(value, weight, groups=groups)
            orient = -2 if name.startswith('hw') else -1
            w = weight.unsqueeze(orient)
            if 'half' in name or 'pack' in name:
                w = w.half()
            if 'pack' in name:
                w = torch_npu.npu_format_cast(w, 4)
            def run():
                x = value.unsqueeze(orient)
                if 'input3' in name:
                    x = torch_npu.npu_format_cast(x, 3)
                output = torch.nn.functional.conv2d(x, w, groups=groups)
                # Return original logical3D shape; downstream-format changes
                # still require full-model measurement before selection.
                return output.squeeze(orient)
            return run
        with torch.inference_mode(), torch.autocast('npu', dtype=torch.float16):
            for name in ('native_1d', 'hw', 'wh', 'hw_half', 'wh_half', 'hw_pack', 'wh_pack', 'hw_pack_input3', 'wh_pack_input3'):
                record = dict(name=name, passed=False)
                result['modes'].append(record)
                try:
                    call = build(name)
                    first = call().float().cpu()
                    expected = packet['output'].float()
                    record.update(max_error=float((first-expected).abs().max()), exact=torch.equal(first, expected),
                                  actual_shape=list(first.shape))
                    if not record['exact']:
                        record['reason'] = 'arithmetic output differs; no timing promotion'
                        save()
                        continue
                    for _ in range(5):
                        call()
                    torch.npu.synchronize()
                    samples = []
                    for _ in range(3):
                        torch.npu.synchronize()
                        start = time.perf_counter()
                        for _ in range(args.repeats):
                            call()
                        torch.npu.synchronize()
                        samples.append((time.perf_counter()-start)/args.repeats)
                    record.update(passed=True, completion_inclusive_seconds_per_call=samples,
                                  note='batched-dispatch operator screen; real encoder dependency/format costs remain to be measured')
                except (RuntimeError, NotImplementedError, ValueError) as error:
                    record['error'] = repr(error)
                save()
                print('CONV_LAYOUT', name, record, flush=True)
        result['status'] = 'complete'
        save()


if __name__ == '__main__':
    main()
