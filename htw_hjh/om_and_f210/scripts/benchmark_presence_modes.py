#!/usr/bin/env python3
"""Warm, counterbalanced F210 scheduling and enrollment timing experiments."""
import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


def summary(values):
    import numpy as np
    return dict(count=len(values), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), mean=statistics.mean(values))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--full-runs', type=int, default=3)
    p.add_argument('--output', default='output/f210/presence_hot.json')
    p.add_argument('--serve', action='store_true')
    p.add_argument('--resume-enrollment', action='store_true')
    a = p.parse_args()
    if a.runs < 1 or a.full_runs < 1:
        p.error('--runs and --full-runs must be positive')
    import numpy as np
    import soundfile as sf
    import torch
    from tsasr_f210 import F210ModelPaths, F210TSASR
    from tsasr_f210.model import _seed_model_construction
    from voice_assistant.backend import ResidentBackend
    from run_test import _atomic_json_dump, _proc_metrics, _npu_health
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    modes = ['serial', 'cpu_npu', 'npu_streams']
    report = dict(status='running', measurement='two warmups per mode, rotated order; synchronized boundaries',
                  threads=2, beam=4, health=_npu_health(), presence=[], full=[], enrollment=[], negative=[], errors=[])
    model = backend = None
    def save():
        _atomic_json_dump(report, a.output)
    def seed():
        _seed_model_construction()
        torch.npu.manual_seed_all(torch.initial_seed())
    def measure(fn):
        torch.npu.synchronize()
        start, cpu = time.perf_counter(), time.process_time()
        result = fn()
        torch.npu.synchronize()
        return result, dict(seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu,
                            npu_memory_mb=torch.npu.memory_allocated()/2**20, process=_proc_metrics())
    def compare(features, reference):
        left, right = np.asarray(features, dtype=float), np.asarray(reference, dtype=float)
        return dict(max_abs_error=float(np.max(np.abs(left-right))),
                    equivalent=bool(np.allclose(left, right, atol=5e-5, rtol=5e-5)))
    def pcm(path):
        from tsasr_f210.model import _load_dae_audio
        audio = _load_dae_audio(path, target_rms=0).numpy()
        return np.clip(audio * 32768, -32768, 32767).astype('<i2').tobytes()
    wake, command = ROOT/'examples/wake.wav', ROOT/'examples/command.wav'
    try:
        model = F210TSASR(F210ModelPaths.from_root(ROOT/'model'), device='npu:0',
                          nano_num_beams=4, presence_parallel='serial')
        if a.resume_enrollment:
            report = json.loads(Path(a.output).read_text())
            report.update(status='running', enrollment=[], negative=[])
            report.pop('error', None)
            report.pop('traceback', None)
            selected = report['selected_presence']
            model.presence_parallel = selected
            seed()
            model.infer(wake, command, '你好科慕')
        else:
            # Separate once: every presence variant receives identical PCM and RNG.
            seed()
            enroll, extracted, *_ = model._extract(wake, command, '你好科慕')
            reference = None
            for mode in modes:
                model.presence_parallel = mode
                for _ in range(2):
                    seed()
                    try:
                        model._presence_scores(enroll, command, extracted)
                    except Exception as exc:
                        report['errors'].append(dict(mode=mode, phase='warmup', error=str(exc)))
                        break
            disabled = {row['mode'] for row in report['errors']}
            for i in range(a.runs):
                for mode in modes[i % 3:] + modes[:i % 3]:
                    if mode in disabled:
                        continue
                    model.presence_parallel = mode
                    seed()
                    values, metrics = measure(lambda: model._presence_scores(enroll, command, extracted))
                    probability, features = model._presence(*values)
                    if reference is None:
                        reference = features
                    row = dict(iteration=i, mode=mode, features=features, probability=probability,
                               accepted=probability >= model.threshold, **metrics, **compare(features, reference),
                               schedule=model._last_presence_schedule)
                    report['presence'].append(row)
                    print('presence', mode, round(metrics['seconds'], 4), row['equivalent'], flush=True)
                    save()
            # Warm the complete model in each supported mode before measuring it.
            for mode in modes:
                if mode not in disabled:
                    model.presence_parallel = mode
                    for _ in range(2):
                        seed()
                        model.infer(wake, command, '你好科慕')
            full_reference = None
            for i in range(a.full_runs):
                for mode in modes[i % 3:] + modes[:i % 3]:
                    if mode in disabled:
                        continue
                    model.presence_parallel = mode
                    seed()
                    result, metrics = measure(lambda: model.infer(wake, command, '你好科慕'))
                    features = list(result['presence_features'].values())
                    if full_reference is None:
                        full_reference = result
                    same = compare(features, list(full_reference['presence_features'].values()))
                    row = dict(iteration=i, mode=mode, output=result['output'], accepted=result['accepted'],
                               output_equal=result['output']==full_reference['output'], **metrics, **same)
                    report['full'].append(row)
                    print('full', mode, round(metrics['seconds'],4), row['output'], flush=True)
                    save()
            report['presence_summary'] = {m:summary([r['seconds'] for r in report['presence'] if r['mode']==m]) for m in modes if m not in disabled}
            report['full_summary'] = {m:summary([r['seconds'] for r in report['full'] if r['mode']==m]) for m in modes if m not in disabled}
            baseline = report['full_summary']['serial']['median']
            winners = [m for m in modes if m not in disabled and m != 'serial'
                       and report['full_summary'][m]['median'] <= baseline*.95
                       and report['full_summary'][m]['p95'] <= report['full_summary']['serial']['p95']
                       and all(r['equivalent'] and r['output_equal'] for r in report['full'] if r['mode']==m)
                       and all(r['equivalent'] for r in report['presence'] if r['mode']==m)]
            selected = min(winners, key=lambda m:report['full_summary'][m]['median']) if winners else 'serial'
            report['selected_presence'] = selected
            model.presence_parallel = selected
        backend = ResidentBackend(ROOT/'model', full_f210=True, full_model=model)
        wp, cp = pcm(wake), pcm(command)
        # PCM reference uses the same path/conversion as the resident assistant.
        seed()
        expected = backend.transcribe(cp, enrollment=wp, wake_word='你好科慕')
        expected_features = list(backend.last_f210_result['presence_features'].values())
        # Warm CTC and enrollment work on identical PCM before timing.
        backend.transcribe(wp, wake=True)
        backend.prepare_enrollment(wp, '你好科慕')
        backend.enrollment_future.result()
        backend.enrollment_future = None
        model._prepared_enrollment = None
        for i in range(3):
            order = ['none', 'confirmed', 'speculative']
            for strategy in order[i:]+order[:i]:
                model._prepared_enrollment = None
                seed()
                start = time.perf_counter()
                if strategy == 'speculative':
                    backend.prepare_enrollment(wp, '你好科慕')
                wake_text, wake_metrics = measure(lambda:backend.transcribe(wp, wake=True))
                if strategy == 'confirmed':
                    backend.prepare_enrollment(wp, '你好科慕')
                # User speech time is fixed, and starts after wake recognition.
                time.sleep(len(cp)/32000)
                text, metrics = measure(lambda:backend.transcribe(cp, enrollment=wp, wake_word='你好科慕'))
                features = list(backend.last_f210_result['presence_features'].values())
                row = dict(iteration=i, strategy=strategy, wake_text=wake_text,
                           wake_seconds=wake_metrics['seconds'], post_utterance_seconds=metrics['seconds'],
                           total_seconds=time.perf_counter()-start, output_equal=text==expected,
                           **compare(features,expected_features), prefetch=dict(backend.prefetch_status), **metrics)
                report['enrollment'].append(row)
                print('enrollment',strategy, round(row['post_utterance_seconds'],3),row['equivalent'],flush=True)
                save()
        # Non-wake command audio: speculative work is wasted, count all completion cost.
        for i in range(3):
            for strategy in (['ctc_only','speculative'] if i%2==0 else ['speculative','ctc_only']):
                seed()
                cpu, start = time.process_time(), time.perf_counter()
                if strategy == 'speculative':
                    backend.prepare_enrollment(cp, '你好科慕')
                text, metrics = measure(lambda:backend.transcribe(cp,wake=True))
                if backend.enrollment_future is not None:
                    backend.enrollment_future.result()
                    backend.enrollment_future = None
                torch.npu.synchronize()
                model._prepared_enrollment = None
                row = dict(iteration=i,strategy=strategy,wake_text=text,ctc_seconds=metrics['seconds'],
                           total_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu)
                report['negative'].append(row)
                save()
        report['enrollment_summary']={s:summary([r['post_utterance_seconds'] for r in report['enrollment'] if r['strategy']==s]) for s in ['none','confirmed','speculative']}
        report['negative_summary']={s:summary([r['total_seconds'] for r in report['negative'] if r['strategy']==s]) for s in ['ctc_only','speculative']}
        report['selected_enrollment']='confirmed'
        report['status']='passed'
        save()
        print(json.dumps({k:v for k,v in report.items() if k.endswith('summary') or k.startswith('selected')},ensure_ascii=False), flush=True)
        if a.serve:
            # Preserve the measured model; no extra initialization or compilation.
            backend.speculative_enrollment = False
            import run_assistant
            (ROOT/'output/assistant/service.pid').write_text(str(os.getpid())+'\n')
            sys.argv=['run_assistant.py','--full-f210','--audio-device','usb','--wake-word','你好科慕','--threshold','0.003']
            run_assistant.main(backend_instance=backend,skip_warmup=True)
    except BaseException as exc:
        if not isinstance(exc, KeyboardInterrupt) or report['status'] != 'passed':
            report.update(status='failed',error=str(exc),traceback=traceback.format_exc())
            save()
            raise
    finally:
        if backend is not None:
            backend.close()
        elif model is not None:
            model.close()

if __name__=='__main__':
    main()
