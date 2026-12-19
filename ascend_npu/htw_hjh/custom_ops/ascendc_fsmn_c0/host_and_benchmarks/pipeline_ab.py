#!/usr/bin/env python3
"""Real-clock fixed-suite PCM A/B; one resident complete F210 service."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--fixtures', type=Path, default=ROOT/'benchmarks/component_baseline_v1/manifest.json')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--cases', nargs='+', choices=['short', 'middle', 'long', 'negative'],
                    default=['short', 'middle', 'long', 'negative'])
    ap.add_argument('--max-timing-attempts', type=int, default=3,
                    help='invalid clock/transport trials are preserved, excluded and retried with unchanged limits')
    ap.add_argument('--quality-manifest', type=Path, help='run a separate resident ASR rounding regression before READY')
    ap.add_argument('--combine-fsmn-vector', action='store_true', help='enable Nano vector only if additional resident regression passes')
    ap.add_argument('--nano-candidate',choices=['original','sequential','c0'],default='original')
    ap.add_argument('--nano-c0-manifest',type=Path,help='private AscendC C0 manifest, only for --nano-candidate c0')
    ap.add_argument('--dae-policy',choices=['ab','fine','baseline'],default='ab',
                    help='hold both arms on one DAE policy to isolate an additional Nano change')
    args = ap.parse_args()
    if args.max_timing_attempts < 1 or args.repeats < 1:
        ap.error('positive repeat and timing-attempt counts required')
    if args.nano_candidate in ('sequential','c0') and (not args.quality_manifest or args.combine_fsmn_vector):
        ap.error('Exact Nano candidates require a broader quality manifest and their own separate experiment')
    if (args.nano_candidate=='c0') != bool(args.nano_c0_manifest):
        ap.error('C0 candidate and its manifest must be supplied together')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import soundfile as sf
    from benchmark_pcm_service import Events, run_case
    from benchmark_caibinghao_nano import exclusive_npu_lock
    # Load quality metrics directly to avoid initializing torch/NPU in the controller.
    import importlib.util
    metric_spec = importlib.util.spec_from_file_location('fixed_component_scores', ROOT/'src/tsasr_f210/component_scores.py')
    metrics = importlib.util.module_from_spec(metric_spec)
    metric_spec.loader.exec_module(metrics)
    fixed = json.loads(args.fixtures.read_text())
    cases = []
    for fixture in fixed['cases']:
        if fixture['name'] not in args.cases:
            continue
        for spec in fixture['assets'].values():
            if hashlib.sha256(Path(spec['path']).read_bytes()).hexdigest() != spec['file_sha256']:
                raise ValueError('Frozen input changed: '+spec['path'])
        wake, rate = sf.read(fixture['wake_mix'], dtype='int16')
        raw, raw_rate = sf.read(fixture['raw'], dtype='int16')
        if rate != 16000 or raw_rate != 16000 or wake.ndim != 1 or raw.ndim != 1:
            raise ValueError('Exact PCM replay requires original mono16k WAVs')
        pcm = np.concatenate([np.zeros(4000, dtype=np.int16), wake, np.zeros(16000, dtype=np.int16),
                              raw, np.zeros(24000, dtype=np.int16)])
        value = pcm.astype(np.float64)/32767.
        # Existing microphone writer multiplies by32767 and truncates. Move one
        # FP64 ULP away from zero so the original PCM16 integers survive exactly.
        audio = np.nextafter(value, np.where(value < 0, -np.inf, np.inf))
        replay = (np.clip(audio, -1, 1)*32767).astype('<i2')
        if not np.array_equal(replay, pcm):
            raise ValueError('Existing PCM writer cannot replay these samples exactly')
        cases.append(dict(fixture=fixture, name=fixture['name'], audio=audio, wake_word=fixed['wake_word'],
                          reference=fixture['reference'], vad='energy',
                          command_end=.25+len(wake)/16000+1+len(raw)/16000,
                          source_pcm_sha256=hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest()))
    scratch = out/'scratch'
    scratch.mkdir()
    # CANN's multiprocessing.Manager creates AF_UNIX sockets under TMPDIR.
    # The artifact path is too long for those sockets; keep runtime temp short.
    runtime_temp = tempfile.TemporaryDirectory(prefix='edgepcm_', dir='/tmp')
    runtime_tmpdir = Path(runtime_temp.name)
    fifo = out/'input.fifo'
    os.mkfifo(fifo, 0o600)
    fd = os.open(fifo, os.O_RDWR)
    command = ['bash', str(Path(__file__).with_name('pipeline_server.sh')),
        '--device', 'npu:0', '--mode', 'streaming', '--beams', '4',
        '--scheduler-policy', 'stage_v2', '--max-npu-concurrency', '2',
        '--stream-first-chunk-seconds', '2', '--stream-chunk-seconds', '3',
        '--reuse-dae-cue', '--speculative-enrollment', '--presence-precompute',
        '--nano-prepack', '--nano-encoder-prepack', '--nano-pack-projections',
        '--nano-joint-rope', '--nano-grouped-attention', '--nano-beam-backend', 'shared',
        '--lstm-manifest', str(args.manifest.resolve()), '--trace-output', str(out/'service.trace.json'), '--no-warmup']
    environment = os.environ.copy()
    environment.update(TMPDIR=str(runtime_tmpdir), TSASR_SCRATCH_DIR=str(scratch),
                       TORCH_DEVICE_BACKEND_AUTOLOAD='0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    if args.quality_manifest:
        environment.update(TSASR_EDGE_QUALITY_MANIFEST=str(args.quality_manifest.resolve()),
                           TSASR_EDGE_QUALITY_OUTPUT=str(out/'additional_asr_quality'),
                           TSASR_EDGE_QUALITY_CANDIDATE=args.nano_candidate if args.nano_candidate!='original' else 'vector')
    if args.nano_c0_manifest:
        environment['TSASR_EDGE_FSMN_C0_MANIFEST']=str(args.nano_c0_manifest.resolve())
    report = dict(status='loading', command=command, rows=[], warmup=[], pairs=[], invalid_rows=[],
                  cases=args.cases, timing_limits=dict(max_capture_lateness_seconds=.1, max_transport_backlog_frames=10),
                  nano_candidate_requested=args.nano_candidate,dae_policy=args.dae_policy,
                  fixture_manifest_sha256=hashlib.sha256(args.fixtures.read_bytes()).hexdigest(),
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  scope=f'real20ms PCM clock, real wake/VAD, no stop/flush; DAE policy={args.dae_policy}; Nano candidate={args.nano_candidate}',
                  private_runtime_tmpdir=str(runtime_tmpdir))
    if args.nano_c0_manifest:
        report['nano_c0_manifest_sha256']=hashlib.sha256(args.nano_c0_manifest.read_bytes()).hexdigest()
        report['nano_c0_manifest']=str(args.nano_c0_manifest.resolve())
    (out/'source').mkdir()
    report['source_sha256'] = {}
    for source in [Path(__file__), Path(__file__).with_name('pipeline_service.py'), Path(__file__).with_name('pipeline_server.sh'),
                   Path(__file__).with_name('system_benchmark.py'),
                   Path(__file__).with_name('check_diagnostic_dispatch.py'),
                   Path(__file__).with_name('fsmn_vector.py'),Path(__file__).with_name('fsmn_sequential.py'),Path(__file__).with_name('fsmn_c0.py'),Path(__file__).with_name('quality_regression.py'),
                   ROOT/'src/tsasr_f210/model.py',ROOT/'src/tsasr_f210/om_lstm.py',ROOT/'src/tsasr_f210/acl_model.py',
                   ROOT/'src/tsasr_f210/benchmark_capture.py',
                   ROOT/'stream_server.py', ROOT/'pipeline.py', ROOT/'stream_protocol.py',ROOT/'parallel_v2_benchmark.py']:
        report['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copyfile(source, out/'source'/source.name)
    def save():
        (out/'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    save()
    with exclusive_npu_lock(Path('/tmp/f210_npu_benchmark.lock')):
        with (out/'diagnostic_preflight.log').open('w') as preflight_log:
            subprocess.run([sys.executable,str(Path(__file__).with_name('check_diagnostic_dispatch.py')),
                            '--output',str(out/'diagnostic_preflight.json')],cwd=ROOT,env=environment,
                           stdout=preflight_log,stderr=subprocess.STDOUT,check=True,timeout=120)
        report['diagnostic_preflight']=json.loads((out/'diagnostic_preflight.json').read_text())
        if report['diagnostic_preflight']['status']!='passed':raise AssertionError('Real diagnostic dispatch preflight failed')
        save()
        with (out/'events.jsonl').open('w') as output, (out/'model.log').open('w') as error:
            child = subprocess.Popen(command, stdin=fd, stdout=output, stderr=error,
                                     cwd=ROOT, env=environment, start_new_session=True)
        os.close(fd)
        sink = None
        try:
            events = Events(out/'events.jsonl', child.pid)
            deadline = time.perf_counter()+1200
            ready = None
            while time.perf_counter() < deadline:
                if child.poll() is not None:
                    raise RuntimeError('Dedicated service exited during startup; inspect model.log')
                event = events.read(.2)
                if event and event[0].get('event') == 'READY':
                    ready = event[0]
                    break
            if ready is None:
                raise TimeoutError('Dedicated service did not become READY')
            nn_validated = False
            quality_result = out/'additional_asr_quality/results.json'
            if quality_result.exists():
                nn_validated = json.loads(quality_result.read_text()).get('status') == 'passed'
            report['nn_candidate_validated'] = nn_validated
            report['combined_nn_enabled'] = (args.combine_fsmn_vector or args.nano_candidate in ('sequential','c0')) and nn_validated
            if args.nano_candidate in ('sequential','c0') and not nn_validated:
                raise AssertionError('Broader exact gate failed; no candidate Pipeline benchmark allowed')
            sink = fifo.open('w', buffering=1)
            def request(payload, response='diagnostic_result'):
                payload = dict(payload, request_id=uuid.uuid4().hex)
                sink.write(json.dumps(payload)+'\n')
                sink.flush()
                return events.wait(response, 180, request_id=payload['request_id'])[0]
            def controls(**kw):
                return request(dict(event='diagnostic', kind='parallel_v2', experiment='controls', **kw))
            controls(begin_cpu_rng=True, capture_raw_tokens=True)
            report.update(status='running', service_pid=child.pid, ready=ready)
            save()
            def invoke(case, arm, repeat, warm=False, attempt=0):
                use_candidate = arm == 'fine' and (args.combine_fsmn_vector or args.nano_candidate in ('sequential','c0')) and nn_validated
                band_policy=('band256' if args.dae_policy=='fine' else 'band384' if args.dae_policy=='baseline' else
                             'band384' if arm=='baseline' else 'band256')
                policy = controls(band_policy=band_policy, cpu_rng_seed=20261117,
                                  environment=dict(TSASR_EDGE_FSMN_VECTOR_SELECTED='1' if use_candidate else '0'))
                started = time.perf_counter()
                row = run_case(events, sink, case)
                row.update(arm=arm, repeat=repeat, policy=policy, nano_vector=use_candidate and args.combine_fsmn_vector,
                           nano_candidate=args.nano_candidate if use_candidate else 'original',
                           attempt=attempt, controller_wall_seconds=time.perf_counter()-started)
                result = row.get('result')
                if not result or row['errors'] or not row['wake_verified']:
                    raise AssertionError('Real PCM request failed: '+json.dumps(row['errors']))
                row['scores'] = metrics.fixture_scores(case['fixture'], result)
                if result['accepted']:
                    expected_kind=args.nano_candidate if use_candidate and args.nano_candidate!='original' else 'vector' if use_candidate else 'original'
                    observed_kind=result.get('benchmark_nano_quality',{}).get('experimental_encoder')
                    if observed_kind!=expected_kind:
                        report['candidate_binding_failure']=dict(expected=expected_kind,observed=observed_kind,row=row)
                        save()
                        raise AssertionError('Runtime encoder binding evidence missing or incorrect')
                    if expected_kind in ('sequential','c0') and result['benchmark_nano_quality'].get('experimental_encoder_calls')!=70:
                        report['candidate_call_failure']=row
                        save()
                        raise AssertionError('Expected exactly70 candidate convolution calls in real encoder')
                if result['accepted'] != case['fixture']['expected_accept'] or result['output'] != case['fixture']['expected_output']:
                    report['quality_failure'] = row
                    save()
                    raise AssertionError('Real pipeline transcript/rejection changed')
                row['timing_valid'] = (row['capture_max_lateness_seconds'] <= .1
                                       and row['max_transport_backlog_frames'] <= 10)
                if result['endpoint_detection']['command_endpoint'] < case['command_end']-.1:
                    raise AssertionError('Premature endpoint relative to complete source command')
                session = next(runtime_tmpdir.glob('asr_online_*/'+row['session_id']), None)
                if session is None:
                    session = next(scratch.glob('asr_online_*/'+row['session_id']), None)
                if session is None:
                    raise FileNotFoundError('Session PCM artifacts missing')
                destination = out/('warmup' if warm else 'measure')/case['name']/str(repeat)/(arm if attempt == 0 else arm+'_retry'+str(attempt))
                shutil.copytree(session, destination)
                row['pcm'] = {}
                b_relative = ('stream/stream_command_B.wav' if (destination/'stream/stream_command_B.wav').exists()
                              else 'command_B_listen.wav')
                row['b_path_kind'] = 'streamed' if b_relative.startswith('stream/') else 'original_full_fallback'
                if not warm and case['name'] != 'short' and not result.get('streamed_dae'):
                    raise AssertionError('Expected real streaming DAE on this measured command')
                for label, relative in [('a', 'enroll_A_listen.wav'), ('b', b_relative)]:
                    value, sample_rate = sf.read(destination/relative, dtype='int16')
                    row['pcm'][label] = dict(samples=len(value), rate=sample_rate,
                        sha256=hashlib.sha256(value.astype('<i2').tobytes()).hexdigest())
                request(dict(event='status'), 'status')
                drain_started=time.perf_counter()
                execution=controls()
                before_calls=policy.get('encoder_calls_total')
                after_calls=execution.get('encoder_calls_total')
                row['encoder_execution']=dict(
                    selected=execution.get('experimental_encoder_selected','original'),
                    calls=None if before_calls is None or after_calls is None else after_calls-before_calls,
                    fallback_calls=execution.get('encoder_fallback_calls_total',0)-policy.get('encoder_fallback_calls_total',0),
                    post_result_drain_control_seconds=time.perf_counter()-drain_started)
                if args.nano_candidate=='c0':
                    actual=row['encoder_execution']['calls']
                    expected=70 if use_candidate and result['accepted'] else 0 if not use_candidate else None
                    if (expected is not None and actual!=expected) or (expected is None and actual not in (0,70)) or row['encoder_execution']['fallback_calls']:
                        report['candidate_counter_failure']=row;save()
                        raise AssertionError('Direct completed-branch encoder counters differ from selected path')
                report[('warmup' if warm else 'rows') if row['timing_valid'] else 'invalid_rows'].append(row)
                save()
                print('PCM_ROW' if row['timing_valid'] else 'PCM_INVALID_TIMING', case['name'], arm, repeat,
                      row['detected_endpoint_to_result_seconds'], 'attempt', attempt, flush=True)
                return row
            def valid_invoke(case, arm, repeat, warm=False):
                for attempt in range(args.max_timing_attempts):
                    row = invoke(case, arm, repeat, warm, attempt)
                    if row['timing_valid']:
                        return row
                raise AssertionError('Microphone/transport timing remained invalid after preserved retries')
            for case in cases:
                for arm in ('baseline', 'fine'):
                    valid_invoke(case, arm, -1, True)
                for repeat in range(args.repeats):
                    pair = {arm:valid_invoke(case, arm, repeat) for arm in
                            (('baseline', 'fine') if repeat % 2 == 0 else ('fine', 'baseline'))}
                    same_pcm = pair['baseline']['pcm'] == pair['fine']['pcm']
                    baseline_result, fine_result = pair['baseline']['result'], pair['fine']['result']
                    baseline_tokens = baseline_result.get('benchmark_nano_quality', {}).get('raw_token_ids')
                    fine_tokens = fine_result.get('benchmark_nano_quality', {}).get('raw_token_ids')
                    same_tokens = (baseline_tokens is not None and baseline_tokens == fine_tokens
                                   if baseline_result['accepted'] else None)
                    report['pairs'].append(dict(case=case['name'], repeat=repeat, pcm_identical=same_pcm,
                        raw_tokens_identical=same_tokens,
                        endpoint_saved_seconds=pair['baseline']['detected_endpoint_to_result_seconds']-pair['fine']['detected_endpoint_to_result_seconds']))
                    save()
                    if not same_pcm:
                        raise AssertionError('Complete pipeline A/B PCM differs')
                    if baseline_result['accepted'] and not same_tokens:
                        raise AssertionError('Complete pipeline A/B raw tokens differ or capture missing')
            report['status'] = 'complete'
            save()
        except BaseException as error:
            report.update(status='failed', error=repr(error))
            save()
            raise
        finally:
            if sink is not None:
                try:
                    sink.write(json.dumps(dict(event='shutdown'))+'\n')
                    sink.flush()
                except (BrokenPipeError, OSError):
                    pass
                sink.close()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # Only the dedicated service started above is terminated.
                import signal
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
            runtime_temp.cleanup()


if __name__ == '__main__':
    main()
