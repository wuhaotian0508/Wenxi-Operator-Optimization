#!/usr/bin/env python3
"""Exact original-output layout and optional generic OM convolution screen."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixture',type=Path,required=True)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--repeats',type=int,default=30)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'source.py').write_text(Path(__file__).read_text())
    import torch
    import torch_npu
    from benchmark_caibinghao_nano import exclusive_npu_lock
    from tsasr_f210.device import accelerator
    from tsasr_f210.acl_model import OmModel
    from fsmn_sequential import sequential_cross_correlation
    report=dict(status='waiting_for_lock',quality=[],modes=[],promotion='none',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                scope='operator completion wall; real encoder/Pipeline still required')
    def save():
        (args.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')):
        accelerator('npu:0')
        packet=torch.load(args.fixture,map_location='cpu',weights_only=False)
        source=packet['input'].to('npu:0');native_weight=packet['weight'].to('npu:0')
        weights=packet['weight'].half().float().permute(2,0,1).contiguous().to('npu:0')
        expected=packet['output'].half().cpu()
        graph=None
        if args.manifest:
            spec=json.loads(args.manifest.read_text())
            binary=Path(spec['om'])
            if hashlib.sha256(binary.read_bytes()).hexdigest()!=spec['om_sha256']:
                raise ValueError('OM changed')
            graph=OmModel(binary,manage_runtime=False)
            report['manifest']=str(args.manifest.resolve())
        def layout(value):
            # Mirror the original Conv2d->Conv1d representation, rather than
            # asking a3D NC1HWC0 cast to guess its fourth logical dimension.
            return torch_npu.npu_format_cast(value.unsqueeze(-2),3).squeeze(-2)
        def call(mode,x=source,w=weights):
            if mode=='native':
                return torch.nn.functional.conv1d(x,native_weight,groups=native_weight.shape[0])
            with torch.autocast('npu',enabled=False):
                value=x.half()
                result=(graph.run_tensors([value,w])[0] if mode.startswith('om') else
                        sequential_cross_correlation(value,w))
                return layout(result) if mode.endswith('format3') else result
        modes=['native','sequential_nd','sequential_format3']+(['om_nd','om_format3'] if graph else [])
        try:
            with torch.inference_mode(),torch.autocast('npu',dtype=torch.float16):
                for mode in modes:
                    row=dict(name=mode,passed=False);report['modes'].append(row)
                    try:
                        result=call(mode)
                        row['output_format']=torch_npu.get_npu_format(result)
                        actual=result.cpu()
                        row.update(exact=torch.equal(actual,expected),
                                   max_error=float((actual.float()-expected.float()).abs().max()))
                        if not row['exact']:
                            row['reason']='exact original-output gate failed';save();continue
                        if mode.startswith('om'):
                            for variant in ('negative_weights','scaled_input'):
                                host_x=packet['input'].half()
                                host_w=packet['weight'].half().float().permute(2,0,1).contiguous()
                                if variant=='negative_weights':host_w=-host_w
                                else:host_x=(host_x.float()*.5+.03125).half()
                                target=sequential_cross_correlation(host_x,host_w)
                                output=call(mode,host_x.to('npu:0'),host_w.to('npu:0')).cpu()
                                check=dict(mode=mode,variant=variant,exact=torch.equal(output,target),
                                           max_error=float((output.float()-target.float()).abs().max()))
                                report['quality'].append(check);save()
                                if not check['exact']:
                                    raise AssertionError('Runtime-input/weight numerical gate failed')
                        for _ in range(5):call(mode)
                        torch.npu.synchronize();times=[]
                        for _ in range(3):
                            start=time.perf_counter()
                            for _ in range(args.repeats):call(mode)
                            torch.npu.synchronize()
                            times.append((time.perf_counter()-start)/args.repeats)
                        row.update(passed=True,completion_inclusive_seconds_per_call=times)
                    except (RuntimeError,NotImplementedError,ValueError,AssertionError) as error:
                        row['error']=repr(error)
                    save();print('FSMN_OM_LAYOUT',row,flush=True)
                report['status']='complete';save()
        except BaseException as error:
            report.update(status='failed',error=repr(error));save();raise
        finally:
            if graph:graph.close()


if __name__=='__main__':
    main()
