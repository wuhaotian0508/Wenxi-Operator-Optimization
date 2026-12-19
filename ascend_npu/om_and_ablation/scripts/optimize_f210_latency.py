#!/usr/bin/env python3
"""Benchmark the complete original F210, then optionally serve the warmed model."""
import argparse
import json
import os
import signal
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--replace-assistant', action='store_true',
                        help='After validation, stop the tracked assistant and hand over the warmed model')
    parser.add_argument('--output', default='output/f210/resident_latency.json')
    parser.add_argument('--compare-to', help='Require a measured gain against a previous complete F210 report')
    parser.add_argument('--lstm-manifest', default='output/f210/lstm_manifest_tensor.json')
    parser.add_argument('--beams', type=int, choices=(1, 4), default=4)
    parser.add_argument('--presence-parallel', choices=('serial', 'cpu_npu', 'npu_streams', 'auto'), default='serial')
    args, assistant_args = parser.parse_known_args()
    if args.replace_assistant and not args.serve:
        parser.error('--replace-assistant requires --serve')
    import torch
    import numpy as np
    import soundfile as sf
    from tsasr_f210 import F210TSASR, F210ModelPaths
    from tsasr_f210.model import _seed_model_construction
    from voice_assistant.backend import ResidentBackend
    torch.set_num_threads(2)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(scope='original complete F210', threshold=.59, beams=args.beams,
                  presence_parallel=args.presence_parallel,
                  wake_text='你好科慕', baseline=[], overlap=[],
                  lstm_manifest=args.lstm_manifest,
                  redim_manifest=os.environ.get('TSASR_REDIM_MANIFEST'),
                  prefetch_presence=os.environ.get('TSASR_PREFETCH_PRESENCE') == '1')
    def read_pcm(path):
        from tsasr_f210.model import _load_dae_audio
        audio = _load_dae_audio(Path(path), target_rms=0).numpy()
        pcm = np.clip(audio * 32768, -32768, 32767).astype('<i2')
        return np.ascontiguousarray(pcm).tobytes()
    wake, command = read_pcm('examples/wake.wav'), read_pcm('examples/command.wav')
    duration = len(command) / 32000
    model = F210TSASR(F210ModelPaths.from_root(Path('model')), device='npu:0',
                     lstm_manifest=Path(args.lstm_manifest), nano_num_beams=args.beams,
                     presence_parallel=args.presence_parallel)
    backend = None
    try:
        for index in range(2):
            _seed_model_construction()
            torch.npu.synchronize()
            started = time.perf_counter()
            result = model.infer(Path('examples/wake.wav'), Path('examples/command.wav'), '你好科慕')
            torch.npu.synchronize()
            row = dict(iteration=index, seconds=time.perf_counter()-started, result=result)
            report['baseline'].append(row)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if result['output'] != '打开客厅的空调':
                raise RuntimeError('Complete F210 reference command did not match')
        backend = ResidentBackend('model', full_f210=True, full_model=model)
        # Compare prefetch on identical PCM input, including every presence
        # feature, rather than comparing only the final recognized sentence.
        captured = {}
        original_infer = model.infer
        def observed_infer(*values, **kwargs):
            result = original_infer(*values, **kwargs)
            captured['result'] = result
            return result
        model.infer = observed_infer
        _seed_model_construction()
        started = time.perf_counter()
        reference_text = backend.transcribe(command, enrollment=wake, wake_word='你好科慕')
        pcm_reference = captured['result']
        report['pcm_reference'] = dict(seconds=time.perf_counter()-started, result=pcm_reference)
        if reference_text != '打开客厅的空调':
            raise RuntimeError('PCM reference command did not match')
        for index in range(2):
            backend.prepare_enrollment(wake, '你好科慕')
            # Simulate the user recording this exact command while enrollment runs.
            time.sleep(duration)
            started = time.perf_counter()
            text = backend.transcribe(command, enrollment=wake, wake_word='你好科慕')
            torch.npu.synchronize()
            row = dict(iteration=index, post_utterance_seconds=time.perf_counter()-started,
                       simulated_recording_overlap_seconds=duration, text=text,
                       result=captured['result'])
            np.testing.assert_allclose(
                list(row['result']['presence_features'].values()),
                list(pcm_reference['presence_features'].values()), atol=5e-5, rtol=5e-5)
            report['overlap'].append(row)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if text != '打开客厅的空调':
                raise RuntimeError('Prefetched F210 command did not match')
        model.infer = original_infer
        if args.compare_to:
            previous = json.loads(Path(args.compare_to).read_text())
            if previous.get('status') != 'passed' or previous.get('scope') != report['scope']:
                raise RuntimeError('Comparison requires a validated complete F210 report')
            old_seconds = float(np.mean([row['post_utterance_seconds'] for row in previous['overlap']]))
            new_seconds = float(np.mean([row['post_utterance_seconds'] for row in report['overlap']]))
            report['comparison'] = dict(previous_report=args.compare_to, previous_seconds=old_seconds,
                                        candidate_seconds=new_seconds, speedup=old_seconds/new_seconds)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            if new_seconds >= old_seconds * .98:
                raise RuntimeError('Candidate did not demonstrate a 2% full-chain latency reduction')
        report['status'] = 'passed'
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        if args.serve:
            if args.replace_assistant:
                pid_path = Path('output/assistant/service.pid')
                old_pid = int(pid_path.read_text().strip())
                cmdline_path = Path(f'/proc/{old_pid}/cmdline')
                cmdline = cmdline_path.read_bytes() if cmdline_path.exists() else b''
                if cmdline:
                    if old_pid == os.getpid() or not any(name in cmdline for name in [
                            b'scripts/optimize_f210_latency.py', b'scripts/run_assistant.py',
                            b'scripts/benchmark_presence_modes.py']):
                        raise RuntimeError('Tracked PID is not the previous assistant')
                    print(f'Validated; handing over from assistant {old_pid}', flush=True)
                    os.kill(old_pid, signal.SIGTERM)
                    deadline = time.monotonic() + 30
                    while cmdline_path.exists() and cmdline_path.read_bytes():
                        if time.monotonic() >= deadline:
                            raise RuntimeError('Previous assistant did not stop; refusing duplicate microphone/OLED')
                        time.sleep(.2)
                pid_path.write_text(str(os.getpid()) + '\n')
            import run_assistant
            sys.argv = ['run_assistant.py', '--full-f210', *assistant_args]
            run_assistant.main(backend_instance=backend, skip_warmup=True)
    finally:
        if backend is not None:
            backend.close()
        else:
            model.close()


if __name__ == '__main__':
    main()
