#!/usr/bin/env python3
"""Full F210 benchmark with selectable Nano beam and presence scheduling."""
import argparse
import functools
import json
import os
from pathlib import Path
import sys
import time
import traceback
import tempfile
import shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--device',default='npu:0')
    p.add_argument('--runs',type=int,default=1)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--component',choices=['all','dae','nano','presence'],default='all')
    p.add_argument('--audio',default='examples/command.wav')
    p.add_argument('--lstm-backend',choices=['native','ort','om'],default='native')
    p.add_argument('--lstm-manifest',default='output/f210/lstm_manifest.json')
    p.add_argument('--interactive',action='store_true',help='Keep Nano resident and retry after operator adapter changes')
    p.add_argument('--profile-dae',action='store_true')
    p.add_argument('--beams',type=int,choices=(1,4),default=4,
                   help='Nano generation beam count')
    p.add_argument('--presence-parallel',choices=('serial','cpu_npu','npu_streams','auto'),
                   default='serial', help='Presence component scheduling mode')
    p.add_argument('--output',default='output/f210/native_probe.json')
    a=p.parse_args()
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    report=dict(device=a.device,scope='original complete F210' if a.component == 'all' else f'F210 {a.component} component only',threshold=.59,beams=a.beams,
                presence_parallel=a.presence_parallel,
                enrollment='examples/wake.wav',recognition='examples/command.wav',wake_text='你好科慕',stages=[],results=[])
    model=None
    import torch
    torch.set_num_threads(a.threads)
    try:
        torch.set_num_interop_threads(int(os.environ.get('TSASR_INTEROP_THREADS', '1')))
    except RuntimeError:
        pass
    from tsasr_f210 import F210TSASR,F210ModelPaths
    from tsasr_f210.model import _seed_model_construction

    def sync():
        kind=a.device.split(':')[0]
        if kind in {'npu','cuda'}: getattr(torch,kind).synchronize()

    def instrument(name):
        original=getattr(F210TSASR,name)
        @functools.wraps(original)
        def measured(self,*args,**kwargs):
            print('START '+name,flush=True)
            started=time.perf_counter()
            try:
                result=original(self,*args,**kwargs)
                sync()
                status='ok'
                return result
            except BaseException:
                status='error'
                raise
            finally:
                row=dict(stage=name,seconds=time.perf_counter()-started,status=status)
                report['stages'].append(row)
                print(json.dumps(row),flush=True)
        setattr(F210TSASR,name,measured)

    for name in ['_load_dae','_load_persona','_load_nano','_extract','_persona_probability',
                 '_campplus_scores','_redimnet_2s_score','_presence','_transcribe']:
        instrument(name)
    try:
        start=time.perf_counter()
        if a.component == 'all':
            model=F210TSASR(F210ModelPaths.from_root(Path('model')),device=a.device,
                            nano_num_beams=a.beams, presence_parallel=a.presence_parallel)
        else:
            from tsasr_f210.device import accelerator
            from tsasr_f210.model import _read_vocab
            _seed_model_construction()
            model=F210TSASR.__new__(F210TSASR)
            model.paths=F210ModelPaths.from_root(Path('model'))
            model.accelerator=accelerator(a.device)
            model.device=torch.device(a.device)
            model._scratch=tempfile.TemporaryDirectory()
            model.vocab=_read_vocab(model.paths.phoneme_vocab)
            if a.component == 'dae':
                model.dae=model._load_dae()
            elif a.component == 'nano':
                model.nano_wrapper=model._load_nano()
            else:
                from persona.campplus import CampPlusEncoder
                from persona.redimnet import ReDimNetEncoder
                model.persona=model._load_persona()
                model.campplus=CampPlusEncoder(model.paths.campplus_checkpoint).to(model.device).eval()
                model.redimnet=ReDimNetEncoder(model.paths.redimnet_checkpoint).to(model.device).eval()
                model.calibrator=json.loads(model.paths.calibrator.read_text())
                model.cal_mean=torch.tensor(model.calibrator['mean'])
                model.cal_std=torch.tensor(model.calibrator['std'])
                model.cal_weight=torch.tensor(model.calibrator['weight'])
                model.cal_bias=float(model.calibrator['bias'])
                if model.device.type == 'npu':
                    from tsasr_f210.npu_spectral import adapt_presence_models
                    adapt_presence_models(model.persona,model.campplus,model.redimnet)
                    if os.environ.get('TSASR_REDIM_MANIFEST'):
                        from tsasr_f210.om_redim import OmRedimEncoder
                        model.redimnet = OmRedimEncoder(model.redimnet, os.environ['TSASR_REDIM_MANIFEST'], model.paths.redimnet_checkpoint)
        report['load_seconds']=time.perf_counter()-start
        if a.interactive:
            if a.component != 'nano':
                raise ValueError('Interactive probing currently requires --component nano')
            import importlib
            import tsasr_f210.npu_ops as operations
            full_mode=False
            print('RESIDENT READY: enter run, full, or quit',flush=True)
            for command in sys.stdin:
                if command.strip() == 'quit':
                    break
                if command.strip() in {'flat','unflat'}:
                    count=operations.set_flatten_linear(model.nano_wrapper.model,command.strip() == 'flat')
                    print('Linear flatten: '+str(command.strip() == 'flat')+' count='+str(count),flush=True)
                    continue
                if command.strip() == 'full':
                    try:
                        full=F210TSASR(model.paths,device=a.device,_nano_wrapper=model.nano_wrapper,
                                       nano_num_beams=a.beams, presence_parallel=a.presence_parallel)
                        from tsasr_f210.om_lstm import replace_lstm
                        full._om_lstm_pool=replace_lstm(full.dae,a.lstm_manifest)
                        model.close()
                        model=full
                        full_mode=True
                        report['scope']='original complete F210'
                        print(f'FULL F210 READY: original model, NPU OM LSTM, beam {a.beams}',flush=True)
                    except Exception:
                        traceback.print_exc()
                    continue
                if command.strip() != 'run':
                    continue
                try:
                    importlib.reload(operations).adapt_beam_search(model.nano_wrapper.model.llm)
                    _seed_model_construction()
                    sync();started=time.perf_counter()
                    result=(model.infer(Path('examples/wake.wav'),Path('examples/command.wav'),'你好科慕')
                            if full_mode else model._transcribe(Path(a.audio), num_beams=a.beams))
                    sync()
                    row=dict(seconds=time.perf_counter()-started,result=result,status='passed')
                except Exception as error:
                    traceback.print_exc()
                    row=dict(status='failed',error=str(error))
                report['results'].append(row)
                target.write_text(json.dumps(report,ensure_ascii=False,indent=2))
                print(json.dumps(row,ensure_ascii=False),flush=True)
                print('RESIDENT READY: enter run or quit',flush=True)
            report['status']='interactive_completed'
            return
        report['lstm_backend']=a.lstm_backend
        if a.lstm_backend == 'ort':
            if a.component == 'nano':
                raise ValueError('Nano component has no F210 separator LSTM')
            from tsasr_f210.ort_lstm import replace_lstm
            report['ort_lstm_count']=replace_lstm(model.dae)
            print('Explicit CPU ONNX Runtime LSTM count: '+str(report['ort_lstm_count']),flush=True)
        elif a.lstm_backend == 'om':
            if a.device.split(':')[0] != 'npu' or a.component == 'nano':
                raise ValueError('OM LSTM requires an NPU DAE/full benchmark')
            from tsasr_f210.om_lstm import replace_lstm
            if not hasattr(model,'_om_lstm_pool'):
                model._om_lstm_pool=replace_lstm(model.dae,a.lstm_manifest)
            print('NPU OM LSTM layers: 12',flush=True)
        if a.profile_dae:
            def phase(holder,name,label):
                original=getattr(holder,name)
                @functools.wraps(original)
                def measured(*args,**kwargs):
                    sync();started=time.perf_counter()
                    result=original(*args,**kwargs)
                    sync()
                    row=dict(stage=label,seconds=time.perf_counter()-started,status='ok')
                    report['stages'].append(row)
                    print(json.dumps(row),flush=True)
                    return result
                setattr(holder,name,measured)
            for name in ['forward_stft','forward_subband_feature','forward_asr_encoder','forward_mask','forward_istft']:
                phase(model.dae,name,'dae.'+name)
            phase(model.dae.separator,'forward','dae.separator')
        for index in range(a.runs):
            _seed_model_construction()
            if a.device.startswith("npu"):
                torch.npu.manual_seed_all(torch.initial_seed())
            sync();start=time.perf_counter()
            if a.component == 'all':
                result=model.infer(Path('examples/wake.wav'),Path('examples/command.wav'),'你好科慕')
            elif a.component == 'nano':
                result=model._transcribe(Path(a.audio), num_beams=a.beams)
            elif a.component == 'presence':
                enrollment=Path('output/f210/cpu_dae_enroll_A_listen.wav')
                extracted=Path('output/f210/cpu_dae_command_B_listen.wav')
                persona=model._persona_probability(Path('examples/command.wav'),extracted,enrollment)
                camp=model._campplus_scores(enrollment,extracted)
                redim=model._redimnet_2s_score(enrollment,extracted)
                result=model._presence(redim,camp,persona)
            else:
                result=model._extract(Path('examples/wake.wav'),Path('examples/command.wav'),'你好科慕')
                for item in result[:2]:
                    saved=target.parent / (target.stem + '_' + item.name)
                    shutil.copyfile(item,saved)
                result=[str(item) if isinstance(item,Path) else item for item in result]
            sync()
            row=dict(iteration=index,seconds=time.perf_counter()-start,result=result)
            report['results'].append(row)
            print(json.dumps(row,ensure_ascii=False),flush=True)
        report['status']='passed'
    except BaseException as error:
        report.update(status='failed',error=str(error),traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if model is not None: model.close()
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    if report['status']!='passed': raise SystemExit(1)


if __name__=='__main__': main()
