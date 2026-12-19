#!/usr/bin/env python3
"""Export generic original-weight LSTM buckets and compile for Ascend310B1.

CPU-only. New manifests remain UNVALIDATED until a separate numerical run.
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

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', type=Path, default=ROOT/'output/parallel_v2/band256_validation_final/manifest.band256.validated.e8b0268145be4cc0a15ba196a4ee6882.json')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batches', nargs='+', type=int, default=[128, 224, 288])
    ap.add_argument('--timeout', type=float, default=600.)
    ap.add_argument('--compile-workers', type=int, default=1,
                    help='CPU graph/operator compilation parallelism; only used outside inference measurements')
    ap.add_argument('--batch-alignment',type=int,choices=[16,32],default=32,
                    help='explicit experimental bucket grid, not an assertion about measured wasted compute')
    args = ap.parse_args()
    if not 1 <= args.compile_workers <= max(1, min(32, int((os.cpu_count() or 1)*.8))):
        ap.error('compile workers must fit the board CPU budget')
    # CPU compilation also perturbs inference measurements on this board.
    # Keep coordinated NPU benchmark owners out until compilation finishes.
    compile_lock = open('/tmp/f210_npu_benchmark.lock', 'a+')
    fcntl.flock(compile_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = args.base.resolve()
    spec = json.loads(base.read_text())
    if spec.get('validation_status') != 'passed' or spec.get('io') != 'tensor' or spec.get('dtype') != 'fp32':
        ap.error('validated original tensor-IO FP32 contract required')
    for role in ('temporal', 'band'):
        for entry in [spec[role], *spec.get('buckets', {}).get(role, [])]:
            p = Path(entry['path'])
            entry['path'] = str((base.parent/p).resolve() if not p.is_absolute() else p)
    original = Path(spec['band']['path']).read_bytes()
    if b'--soc_version=Ascend310B1' not in original or b'--precision_mode=allow_fp32_to_fp16' not in original:
        raise ValueError('Original Band384 compilation provenance differs')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0', TE_PARALLEL_COMPILER=str(args.compile_workers),
               MAX_COMPILE_CORE_NUMBER=str(args.compile_workers),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    report = dict(status='running', source=str(base), source_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
                  npu_inference_run=False, builds=[], requested_compile_workers=args.compile_workers,
                  cpu_cores=os.cpu_count(), actual_worker_count=None,
                  batch_alignment=args.batch_alignment,
                  environment_reference='CANN8.5 envref_07_0016 and envref_07_0020')
    def save():
        (out/'builds.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    for batch in args.batches:
        if batch <= 0 or batch > 384 or batch % args.batch_alignment:
            raise ValueError('explicit positive Band bucket<=384 must fit the requested grid')
        stem = out/('band_'+str(batch))
        subprocess.run([sys.executable, str(ROOT.parent/'scripts/export_f210_lstm_kernel.py'),
                        '--sequence-lengths', '--batch', str(batch), '--steps', '32',
                        '--output', str(stem)+'.onnx'], cwd=ROOT.parent, env=env, check=True)
        command = ['atc', '--model='+str(stem)+'.onnx', '--framework=5', '--output='+str(stem),
                   '--soc_version=Ascend310B1', '--input_format=ND',
                   '--precision_mode=allow_fp32_to_fp16', '--log=error']
        record = dict(batch=batch, steps=32, command=command, status='compiling')
        report['builds'].append(record)
        save()
        start = time.perf_counter()
        with (out/('band_'+str(batch)+'.log')).open('w') as log:
            child = subprocess.Popen(command, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = child.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                record.update(status='timeout', seconds=time.perf_counter()-start)
                report['status'] = 'failed'
                save()
                raise RuntimeError('Band compile timeout: '+str(batch))
        binary = Path(str(stem)+'.om')
        record.update(seconds=time.perf_counter()-start, exit_code=code)
        if code or not binary.is_file():
            record['status'] = report['status'] = 'failed'
            save()
            raise RuntimeError('ATC failed for Band '+str(batch))
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        record.update(status='compiled', path=str(binary), sha256=digest)
        spec.setdefault('buckets', {}).setdefault('band', []).append(dict(path=str(binary), batch=batch, steps=32, sha256=digest))
        save()
        print('BUILT', batch, record['seconds'], flush=True)
    for key in ('validation','pipeline_validation','full_dae_pcm_validation'):
        spec.pop(key,None)
    spec.update(validation_status='not_run', study_only=True, deployment_eligible=False,
                full_pipeline_validation_status='not_run',full_dae_pcm_validation_status='not_run',
                source_manifest=str(base), source_manifest_sha256=report['source_sha256'],
                note='Additional Band buckets '+str(args.batches)+'; original runtime weights, precision flags and fallback retained; numerical and PCM validation pending.')
    (out/'manifest.UNVALIDATED.json').write_text(json.dumps(spec, indent=2)+'\n')
    report['status'] = 'compiled'
    save()
    compile_lock.close()


if __name__ == '__main__':
    main()
