#!/usr/bin/env python3
"""Build a private310B custom operator package and matching Torch extension."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import sysconfig
import time

HERE=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=HERE/'ascendc_fsmn'
    report=dict(status='waiting_for_lock',npu_inference_run=False,device_validation_status='pending',commands=[],
                source_sha256={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()})
    def save():
        (out/'build_status.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(command,name):
        report['commands'].append(command);save()
        with (out/(name+'.log')).open('w') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=os.environ.copy())
            try:
                code=process.wait(timeout=900)
                if code:raise subprocess.CalledProcessError(code,command)
            finally:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                if process.poll() is None:
                    try:process.wait(timeout=3)
                    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
    save()
    with Path('/tmp/f210_npu_benchmark.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            budget=max(1,min(len(os.sched_getaffinity(0)),int((os.cpu_count() or 1)*.8)))
            if not 1<=args.workers<=budget:raise ValueError('Compiler worker budget exceeded')
            cann=os.environ.get('ASCEND_HOME_PATH')
            if not cann:raise ValueError('Source existing CANN environment first')
            os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD='0',MAX_JOBS=str(args.workers),
                              TE_PARALLEL_COMPILER=str(args.workers),MAX_COMPILE_CORE_NUMBER=str(args.workers))
            report.update(status='building_sdk_package',started_wall=time.time(),cann=cann,workers=args.workers);save()
            shutil.copytree(source,out/'source')
            run(['cmake','-S',str(out/'source'),'-B',str(out/'sdk_build'),'-DASCEND_CANN_PACKAGE_PATH='+cann,
                 '-DCMAKE_BUILD_TYPE=Release'],'configure')
            # CANN deliberately excludes device binary compilation from the
            # default/package targets; create the binaries before CPack stages them.
            run(['cmake','--build',str(out/'sdk_build'),'--target','binary','--parallel',str(args.workers)],'binary')
            run(['cmake','--build',str(out/'sdk_build'),'--target','package','--parallel',str(args.workers)],'package')
            vendors=[p for p in (out/'sdk_build').rglob('f210_edge_fsmn') if (p/'op_impl').is_dir() and (p/'op_proto').is_dir()]
            if not vendors:raise ValueError('Packaged private vendor not found; inspect package.log')
            runtime=out/'runtime/f210_edge_fsmn';runtime.parent.mkdir()
            shutil.copytree(vendors[0],runtime)
            report.update(status='building_torch_extension',vendor_dir=str(runtime));save()
            import torch
            import torch_npu
            from torch.utils.cpp_extension import include_paths, library_paths
            npu_root=Path(torch_npu.__file__).resolve().parent
            extension_dir=out/'extension';extension_dir.mkdir()
            # This is a single translation unit; use the installed compiler
            # directly rather than adding a Ninja dependency to the environment.
            library=extension_dir/'f210_edge_fsmn_native.so'
            includes=include_paths()+[str(npu_root/'include'),str(Path(cann)/'include'),sysconfig.get_paths()['include']]
            libdirs=library_paths()+[str(npu_root/'lib')]
            run(['c++','-shared','-fPIC','-O2','-std=c++17',
                 '-D_GLIBCXX_USE_CXX11_ABI='+str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
                 *['-I'+p for p in includes],str(out/'source/extension.cpp'),'-o',str(library),
                 *['-L'+p for p in libdirs],'-ltorch','-ltorch_cpu','-ltorch_python','-lc10','-ltorch_npu',
                 *['-Wl,-rpath,'+p for p in libdirs]],'extension')
            torch.ops.load_library(str(library))
            report.update(status='built',finished_wall=time.time(),library=str(library),
                          library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),torch=torch.__version__);save()
            manifest={key:report[key] for key in ('vendor_dir','library','library_sha256','source_sha256','torch')}
            manifest['vendor_sha256']={str(p.relative_to(runtime)):hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in runtime.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
            manifest.update(validation_status='pending',study_only=True,deployment_eligible=False)
            (out/'manifest.UNVALIDATED.json').write_text(json.dumps(manifest,indent=2)+'\n')
        except BaseException as error:
            report.update(status='failed',error=repr(error),finished_wall=time.time());save();raise


if __name__=='__main__':main()
