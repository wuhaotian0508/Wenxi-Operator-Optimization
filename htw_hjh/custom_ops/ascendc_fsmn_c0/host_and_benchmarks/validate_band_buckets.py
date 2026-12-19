#!/usr/bin/env python3
"""Validate new Band bucket outputs/states for all six original DAE layers."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate', type=Path, required=True)
    ap.add_argument('--base', type=Path, default=ROOT/'output/parallel_v2/band256_validation_final/manifest.band256.validated.e8b0268145be4cc0a15ba196a4ee6882.json')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batches',nargs='+',type=int,default=[107,128,207,224,286,288])
    args = ap.parse_args()
    if not args.batches or any(batch<1 or batch>384 for batch in args.batches):
        ap.error('validation batches must be in1..384')
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from benchmark_caibinghao_nano import exclusive_npu_lock
    from tsasr_f210.device import accelerator
    from tsasr_f210.om_lstm import LstmKernelPool, OmLSTM
    report = dict(status='running', rows=[], checkpoint=str(ROOT.parent/'model/dae/checkpoints/v6b_multisegment_s800_epoch1.pt'),
                  atol=.003, scope='all six original Band layers; output/hidden/cell; new versus validated adaptive pool and exact repeats')
    def save():
        (args.output/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')):
        accelerator('npu:0')
        base = LstmKernelPool(args.base)
        candidate = LstmKernelPool(args.candidate, allow_unvalidated=True)
        try:
            state = torch.load(report['checkpoint'], map_location='cpu', weights_only=True)
            state = state.get('models', [state])[0]
            generator = torch.Generator(device='cpu').manual_seed(20261118)
            with torch.inference_mode():
                for index in range(6):
                    prefix = f'separator.separation.{index}.band_comm.rnn.'
                    weights = {k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
                    if not weights:
                        raise ValueError('Original layer missing: '+prefix)
                    cpu = torch.nn.LSTM(128, 256, batch_first=True, bidirectional=True).eval()
                    cpu.load_state_dict(weights, strict=True)
                    original = copy.deepcopy(cpu).to('npu:0')
                    a, b = OmLSTM(original, base, 'band').eval(), OmLSTM(original, candidate, 'band').eval()
                    for batch in args.batches:
                        value = torch.randn((batch, 32, 128), generator=generator)*.2
                        device_value = value.to('npu:0')
                        def host(layer):
                            out, (hidden, cell) = layer(device_value)
                            return tuple(x.float().cpu() for x in (out, hidden, cell))
                        baseline, first, second = host(a), host(b), host(b)
                        finite = all(bool(torch.isfinite(x).all()) for x in (*baseline, *first, *second))
                        errors = [float((x-y).abs().max()) for x,y in zip(first, baseline)]
                        repeat = all(torch.equal(x,y) for x,y in zip(first, second))
                        cpu_error = None
                        if index == 0 and batch == 107:
                            out, (hidden, cell) = cpu(value)
                            cpu_error = [float((x-y).abs().max()) for x,y in zip(first, (out, hidden, cell))]
                        passed = finite and repeat and max(errors) < .003 and (cpu_error is None or max(cpu_error) < .003)
                        record = dict(layer=index, batch=batch, finite=finite, repeat_exact=repeat,
                                      max_abs_errors=errors, cpu_max_abs_errors=cpu_error, passed=passed,
                                      selected_batch=candidate.select('band', batch, 32)[0]['batch'])
                        report['rows'].append(record)
                        save()
                        print('BAND_VALIDATION', index, batch, passed, errors, flush=True)
                        if not passed:
                            raise AssertionError('New Band bucket failed numerical gate')
            report['status'] = 'passed'
            save()
            spec = json.loads(args.candidate.read_text())
            spec.update(validation_status='passed', study_only=True, deployment_eligible=False,
                        validation=dict(scope=report['scope'], report=str((args.output/'results.json').resolve()),
                                        report_sha256=hashlib.sha256((args.output/'results.json').read_bytes()).hexdigest()),
                        full_pipeline_validation_status='not_run', full_dae_pcm_validation_status='not_run')
            (args.output/'manifest.numeric_validated.json').write_text(json.dumps(spec, indent=2)+'\n')
        except BaseException as error:
            report.update(status='failed', error=repr(error))
            save()
            raise
        finally:
            candidate.close()
            base.close()


if __name__ == '__main__':
    main()
