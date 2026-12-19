#!/usr/bin/env python3
"""Exact-output screen of alternative full-eleven-tap FSMN equations."""
import argparse
import hashlib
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
    ap.add_argument('--modes',nargs='+',choices=['native','bmm_fp16','bmm_fp16_contiguous','bmm_fp32','cpu_fp32','cpu_fp16','seq_forward','seq_reverse'],
                    default=['native','bmm_fp16','bmm_fp16_contiguous','bmm_fp32','cpu_fp32','cpu_fp16'])
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'source.py').write_text(Path(__file__).read_text())
    import torch
    import torch_npu
    from benchmark_caibinghao_nano import exclusive_npu_lock
    from tsasr_f210.device import accelerator
    report = dict(status='running', modes=[], scope='operator diagnostic only; exact-output gate before timing',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest())
    def save():
        (args.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')):
        accelerator('npu:0')
        packet = torch.load(args.fixture, map_location='cpu', weights_only=False)
        value = packet['input'].to('npu:0')
        weight = packet['weight'].to('npu:0')
        expected = packet['output']
        report['fixture_metadata'] = packet['metadata']
        report['expected_dtype'] = str(expected.dtype)
        if value.shape[0] != 1:
            raise ValueError('Diagnostic fixture must be original batch1')
        half_weight = weight.half()
        tap_weights = half_weight.float().permute(2,0,1).contiguous()
        cpu_weight = half_weight.float().cpu()
        def build(name):
            if name == 'native':
                return lambda: torch.nn.functional.conv1d(value, weight, groups=512)
            def run():
                with torch.autocast('npu', enabled=False):
                    typed = value.half()
                    if name.startswith('seq_'):
                        source=typed.float()
                        length=source.shape[-1]-10
                        output=torch.zeros((*source.shape[:-1],length),device=source.device,dtype=torch.float32)
                        taps=range(11) if name=='seq_forward' else reversed(range(11))
                        for tap in taps:
                            output=torch.addcmul(output,source[...,tap:tap+length],tap_weights[tap,:,0][None,:,None])
                        return output.half()
                    if name.startswith('cpu'):
                        host = typed.cpu()
                        host_weight = cpu_weight.half() if name.endswith('fp16') else cpu_weight
                        host = host if name.endswith('fp16') else host.float()
                        return torch.nn.functional.conv1d(host, host_weight, groups=512).half().to(value.device)
                    pieces = typed.unfold(-1,11,1).squeeze(0)
                    right = half_weight.squeeze(1).unsqueeze(-1)
                    if name.endswith('contiguous'):
                        pieces = pieces.contiguous()
                    if name == 'bmm_fp32':
                        pieces, right = pieces.float(), right.float()
                    return torch.bmm(pieces, right).squeeze(-1).unsqueeze(0).half()
            return run
        with torch.inference_mode(), torch.autocast('npu',dtype=torch.float16):
            for name in args.modes:
                row = dict(name=name, passed=False)
                report['modes'].append(row)
                try:
                    call = build(name)
                    actual = call().cpu()
                    row.update(exact=torch.equal(actual,expected), actual_dtype=str(actual.dtype),
                               max_error=float((actual.float()-expected.float()).abs().max()),
                               unequal_elements=int((actual!=expected).sum()), elements=expected.numel())
                    if row['exact']:
                        for _ in range(5):
                            call()
                        torch.npu.synchronize()
                        timings=[]
                        for _ in range(3):
                            started=time.perf_counter()
                            for _ in range(args.repeats):
                                call()
                            torch.npu.synchronize()
                            timings.append((time.perf_counter()-started)/args.repeats)
                        row.update(passed=True,completion_inclusive_seconds_per_call=timings)
                except (RuntimeError,NotImplementedError,ValueError) as error:
                    row['error']=repr(error)
                save()
                print('FSMN_MATH',name,row,flush=True)
        report['status']='complete'
        save()


if __name__=='__main__':
    main()
