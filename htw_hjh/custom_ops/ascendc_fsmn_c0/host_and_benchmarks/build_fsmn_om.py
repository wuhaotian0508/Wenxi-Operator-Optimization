#!/usr/bin/env python3
"""CPU-only static OM screen of the proven eleven-tap FP32 accumulation.

Shapes, half operands and tap count come from the captured real convolution.
Weights remain runtime inputs, allowing all70 layers to share one graph.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fixture',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--timeout',type=int,default=600)
    args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='waiting_for_lock',npu_inference_run=False,device_validation_status='pending',
                source_sha256=sha(__file__),fixture_sha256=sha(args.fixture),source=str(args.fixture.resolve()))
    def save():
        (out/'build_status.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    with Path('/tmp/f210_npu_benchmark.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        process=None
        try:
            os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
            import numpy as np
            import onnx
            import torch
            from fsmn_sequential import sequential_cross_correlation
            if sys.version_info[:2]>(3,10) or int(np.__version__.split('.')[0])>=2:
                raise ValueError('Use existing CANN-compatible Python<=3.10 and NumPy<2')
            budget=max(1,min(len(os.sched_getaffinity(0)),int((os.cpu_count() or 1)*.8)))
            if not 1<=args.workers<=budget:
                raise ValueError('Compiler workers exceed available CPU budget')
            packet=torch.load(args.fixture,map_location='cpu',weights_only=False)
            value=packet['input'].half().contiguous()
            weights=packet['weight'].half().float().permute(2,0,1).contiguous()
            expected=packet['output'].half().contiguous()
            if (value.ndim!=3 or weights.shape!=(11,value.shape[1],1)
                    or value.shape[-1]-10!=expected.shape[-1]):
                raise ValueError('Captured original convolution contract differs')
            class Network(torch.nn.Module):
                def forward(self,value,tap_weights):
                    return sequential_cross_correlation(value,tap_weights)
            network=Network().eval()
            with torch.inference_mode():
                actual=network(value,weights)
            if not torch.equal(actual,expected):
                raise AssertionError('CPU sequential equation must exactly match captured original output')
            report.update(status='exporting',input_shapes=[list(value.shape),list(weights.shape)],
                          output_shape=list(expected.shape),input_dtype=['float16','float32'],output_dtype='float16',
                          accumulation='float32 original tap order0..10',opset=14,
                          shape_evidence=packet['metadata'],cpu_reference_exact=True,
                          equation_source_sha256=sha(Path(__file__).with_name('fsmn_sequential.py')))
            (out/'source.py').write_text(Path(__file__).read_text())
            onnx_path=out/'fsmn.onnx'
            with torch.inference_mode():
                torch.onnx.export(network,(value,weights),str(onnx_path),input_names=['value','tap_weights'],
                                  output_names=['output'],opset_version=14)
            model=onnx.load(str(onnx_path));onnx.checker.check_model(model)
            keep=[node.name for node in model.graph.node if node.op_type in ('Cast','Mul','Add')]
            (out/'keep_dtype.cfg').write_text('\n'.join(keep)+'\n')
            np.savez(out/'reference.npz',value=value.numpy(),tap_weights=weights.numpy(),output=expected.numpy())
            import importlib.util
            if importlib.util.find_spec('onnxruntime'):
                import onnxruntime as ort
                options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
                session=ort.InferenceSession(str(onnx_path),sess_options=options,providers=['CPUExecutionProvider'])
                ort_output=session.run(None,dict(value=value.numpy(),tap_weights=weights.numpy()))[0]
                report['onnx_cpu_max_error']=float(np.max(np.abs(ort_output.astype(np.float32)-expected.numpy().astype(np.float32))))
                report['onnx_cpu_exact']=bool(np.array_equal(ort_output,expected.numpy()))
                if not report['onnx_cpu_exact']:
                    raise AssertionError('Exported ONNX changed original accumulation result')
            else:
                report['onnx_cpu_exact']=None
                report['onnx_cpu_status']='runtime unavailable; direct original-PyTorch versus OM device gate still required'
            command=['atc','--model='+str(onnx_path),'--framework=5','--output='+str(out/'fsmn'),
                     '--soc_version=Ascend310B1','--input_format=ND','--precision_mode=allow_fp32_to_fp16',
                     '--keep_dtype='+str(out/'keep_dtype.cfg'),'--log=error']
            environment=os.environ.copy()
            environment.update(TE_PARALLEL_COMPILER=str(args.workers),MAX_COMPILE_CORE_NUMBER=str(args.workers),
                               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            report.update(status='compiling',command=command,onnx_sha256=sha(onnx_path),
                          keep_dtype_sha256=sha(out/'keep_dtype.cfg'),started_wall=time.time(),
                          compiler_workers_requested=args.workers);save()
            with (out/'atc.log').open('w') as log:
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=environment,cwd=out,start_new_session=True)
                report['atc_process_group']=process.pid;save()
                code=process.wait(timeout=args.timeout)
            if code:
                raise subprocess.CalledProcessError(code,command)
            binary=out/'fsmn.om'
            if not binary.is_file() or not binary.stat().st_size:
                raise ValueError('Compiler returned no OM')
            report.update(status='compiled',finished_wall=time.time(),om_sha256=sha(binary));save()
            manifest=dict(validation_status='pending',device_validation_status='pending',study_only=True,
                          deployment_eligible=False,om=str(binary),om_sha256=report['om_sha256'],
                          input_shapes=report['input_shapes'],input_dtype=report['input_dtype'],output_shape=report['output_shape'],output_dtype='float16',
                          accumulation=report['accumulation'],fixture_sha256=report['fixture_sha256'])
            (out/'manifest.UNVALIDATED.json').write_text(json.dumps(manifest,indent=2)+'\n')
        except BaseException as error:
            report.update(status='failed',error=repr(error),finished_wall=time.time());save();raise
        finally:
            if process is not None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                if process.poll() is None:
                    try:process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL);process.wait()
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass


if __name__=='__main__':
    main()
