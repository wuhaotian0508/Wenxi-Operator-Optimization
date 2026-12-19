#!/usr/bin/env python3
"""Play the local wake/command case through USB speaker into the live assistant."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import unicodedata


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--wake', default='examples/wake.wav')
    p.add_argument('--command', default='examples/command.wav')
    p.add_argument('--play-device', default='plughw:CARD=Device,DEV=0')
    p.add_argument('--events', default='output/assistant/events.jsonl')
    p.add_argument('--expected', default='打开客厅的空调')
    p.add_argument('--wait-before-command', type=float, default=10)
    p.add_argument('--timeout', type=float, default=30)
    p.add_argument('--output', default='output/assistant/audio_case_result.json')
    a = p.parse_args()
    if a.wait_before_command < 0 or a.timeout <= 0:
        p.error('invalid timing')
    for path in (a.wake, a.command):
        if not Path(path).is_file(): p.error(f'Audio missing: {path}')
    started_ns = time.time_ns()

    def wait_event(name, since_ns):
        deadline = time.monotonic()+a.timeout
        while time.monotonic() < deadline:
            for line in Path(a.events).read_text().splitlines():
                try: event = json.loads(line)
                except json.JSONDecodeError: continue
                if event.get('time_ns', 0) >= since_ns and event.get('event') == name:
                    print(json.dumps(event, ensure_ascii=False), flush=True)
                    return event
            time.sleep(.2)
        raise TimeoutError(f'No {name} event in {a.timeout}s; inspect live input/VAD/volume')

    def play(path):
        print('Playing '+path, flush=True)
        subprocess.run(['aplay', '-q', '-D', a.play_device, path], check=True)

    play(a.wake)
    wake = wait_event('wake', started_ns)
    time.sleep(a.wait_before_command)
    status = json.loads((Path(a.events).parent/'status.json').read_text())
    during_wait = []
    for line in Path(a.events).read_text().splitlines():
        try: event = json.loads(line)
        except json.JSONDecodeError: continue
        if event.get('time_ns', 0) > wake['time_ns'] and event.get('event') in {'recording_started', 'result'}:
            during_wait.append(event)
    if during_wait and a.wait_before_command > 0:
        raise RuntimeError('Speech/noise triggered during the intended silence; waiting test is inconclusive: '+str(during_wait))
    if a.wait_before_command > 0 and status['state'] != 'command':
        raise RuntimeError('Assistant stopped waiting for command: '+str(status))
    print(f'Still waiting after {a.wait_before_command}s of silence', flush=True)
    command_started_ns = time.time_ns()
    play(a.command)
    recording = wait_event('recording_started', command_started_ns)
    result = wait_event('result', recording['time_ns'])
    displayed = wait_event('response_displayed', result['time_ns'])
    report = dict(wake=wake, wait_before_command=a.wait_before_command, command_started_ns=command_started_ns, recording=recording, result=result, displayed=displayed,
                  expected=a.expected, passed=normalize(result['text'])==normalize(a.expected))
    Path(a.output).write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if not report['passed']: raise AssertionError(report)
    print('Local audio case passed', flush=True)


if __name__ == '__main__': main()
