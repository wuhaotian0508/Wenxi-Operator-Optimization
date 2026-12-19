#!/usr/bin/env python3
"""Gate a private FSMN C0 operator against real/native outputs before timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--fixture',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--repeats',type=int,default=30)
    args=ap.parse_args();spec=json.loads(args.manifest.read_text())
    # OPP discovery occurs during framework initialization, before any device use.
    prior=os.environ.get('ASCEND_CUSTOM_OPP_PATH','')
    os.environ['ASCEND_CUSTOM_OPP_PATH']=spec['vendor_dir']+(':'+prior if prior else '')
    library=Path(spec['library'])
    if hashlib.sha256(library.read_bytes()).hexdigest()!=spec['library_sha256']:
        raise ValueError('Extension hash differs from manifest')
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(status='waiting_for_lock',manifest=str(args.manifest.resolve()),quality=[],timings=[],
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                launch_blocking=os.environ.get('ASCEND_LAUNCH_BLOCKING','0'),
                fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),promotion='none')
    def save():
        (args.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    import torch
    import torch_npu
    from benchmark_caibinghao_nano import exclusive_npu_lock
    from tsasr_f210.device import accelerator
    from fsmn_sequential import sequential_cross_correlation
    with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')):
        try:
            accelerator('npu:0');torch.ops.load_library(str(library))
            packet=torch.load(args.fixture,map_location='cpu',weights_only=False)
            source=packet['input'].half();native_weights=packet['weight'].half()
            weights=native_weights.float().permute(2,0,1).contiguous()
            device_weights=weights.to('npu:0');device_native=native_weights.to('npu:0')
            indices={}
            def call(x,w=device_weights):
                frames=x.shape[-1]-10;aligned=(frames+15)//16*16
                if frames not in indices:
                    index=(torch.arange(16)[:,None]*(frames+10)+
                           torch.arange(aligned).clamp(max=frames-1)[None,:])*4
                    indices[frames]=index.flatten().int().to('npu:0')
                return torch.ops.f210_edge_fsmn.fsmn_c0(x,w,indices[frames])
            def check(label,x,w=weights,fixture_output=None):
                dx=torch_npu.npu_format_cast(x.to('npu:0'),2)
                dw=w.to('npu:0');native=w.permute(1,2,0).contiguous().half().to('npu:0')
                with torch.inference_mode(),torch.autocast('npu',enabled=False):
                    expected=torch.nn.functional.conv1d(dx,native,groups=512).cpu()
                    actual_device=call(dx,dw);fmt=torch_npu.get_npu_format(actual_device)
                    actual=actual_device.cpu()
                    repeat=call(dx,dw).cpu()
                sequential=sequential_cross_correlation(x,w)
                row=dict(label=label,frames=x.shape[-1]-10,output_format=fmt,
                         native_exact=torch.equal(actual,expected),repeat_exact=torch.equal(actual,repeat),
                         sequential_exact=torch.equal(actual,sequential),
                         finite=bool(torch.isfinite(actual).all()),
                         max_error=float((actual.float()-expected.float()).abs().max()))
                if fixture_output is not None:
                    row['saved_fixture_exact']=torch.equal(actual,fixture_output.half())
                row['passed']=all([row['native_exact'],row['repeat_exact'],row['sequential_exact'],row['finite'],fmt==3,
                                   row.get('saved_fixture_exact',True)])
                report['quality'].append(row);save();print('FSMN_C0_QUALITY',row,flush=True)
                if not row['passed']:
                    torch.save(dict(input=x,weights=w,actual=actual,native=expected,sequential=sequential),args.output/'failed_case.pt')
                    raise AssertionError('Exact finite/native-layout gate failed')
                return dx
            report['status']='validating';save()
            dx=check('real_fixture',source,fixture_output=packet['output'].cpu())
            check('negative_runtime_weights',source,-weights)
            check('changed_runtime_input',(source.float()*.5+.03125).half())
            for frames in (1,7,16,31,64,73,87,128,175,349,400,448):
                length=frames+10
                extended=source.repeat(1,1,(length+source.shape[-1]-1)//source.shape[-1])[...,:length].contiguous()
                check('length_'+str(frames),extended)
            # Sparse, asymmetric channel/tap values catch coordinate/layout mistakes.
            impulse=torch.zeros((1,512,41),dtype=torch.float16)
            impulse[0,torch.arange(512),torch.arange(512)%41]=torch.linspace(-1,1,512).half()
            check('asymmetric_impulses',impulse)
            report['status']='timing';save()
            if report['launch_blocking']=='1':
                report.update(status='complete',all_exact=True,timing_excluded='synchronous debug launch enabled');save();return
            def sequential_c0():
                output=sequential_cross_correlation(dx,device_weights)
                return torch_npu.npu_format_cast(output.unsqueeze(-2),3).squeeze(-2)
            with torch.inference_mode(),torch.autocast('npu',enabled=False):
                for name,operation in [('native',lambda:torch.nn.functional.conv1d(dx,device_native,groups=512)),
                                       ('sequential_format3',sequential_c0),('fused_format3',lambda:call(dx))]:
                    for _ in range(5):operation()
                    torch.npu.synchronize();times=[]
                    for _ in range(3):
                        start=time.perf_counter()
                        for _ in range(args.repeats):operation()
                        torch.npu.synchronize();times.append((time.perf_counter()-start)/args.repeats)
                    row=dict(mode=name,seconds_per_call=times);report['timings'].append(row);save()
                    row['measurement']='queued calls with one completion fence per batch; amortized diagnostic'
                    single=[]
                    for _ in range(args.repeats):
                        torch.npu.synchronize();start=time.perf_counter();operation();torch.npu.synchronize()
                        single.append(time.perf_counter()-start)
                    row['single_call_completion_wall_seconds']=single;save()
                    print('FSMN_C0_TIMING',row,flush=True)
            report.update(status='complete',all_exact=True);save()
        except BaseException as error:
            report.update(status='failed',error=repr(error));save();raise


if __name__=='__main__':main()
