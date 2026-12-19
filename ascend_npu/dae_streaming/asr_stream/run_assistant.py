#!/usr/bin/env python3
"""Resident microphone -> wake phrase -> endpointed command -> OLED text."""
import argparse
import json
from pathlib import Path
import queue
import signal
import sys
import time
import wave
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


def main(backend_instance=None, skip_warmup=False):
    def shutdown(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, shutdown)
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--wake-word', default=None)
    p.add_argument('--wake-alias', action='append', default=[])
    p.add_argument('--audio-device', default='usb', help='usb (wait for real USB microphone), auto, or an explicit ALSA device')
    p.add_argument('--display', choices=['oled', 'console'], default='oled')
    p.add_argument('--font')
    p.add_argument('--spi-bus', type=int, default=0)
    p.add_argument('--spi-device', type=int, default=0)
    p.add_argument('--gpio-dc', type=int, default=25)
    p.add_argument('--gpio-reset', type=int, default=2)
    p.add_argument('--device', default='npu:0')
    p.add_argument('--model-root', default='model')
    p.add_argument('--command-decoder', choices=['llm', 'ctc'], default=None)
    p.add_argument('--packed-qwen', action=argparse.BooleanOptionalAction, default=None, help='Pack Qwen projections; default uses validated benchmark selection')
    p.add_argument('--full-f210', action='store_true', help='Complete original F210: conditioned separation, all speaker checks, Nano LoRA and beam 4')
    p.add_argument('--threshold', type=float, default=.002)
    p.add_argument('--runtime-config', default='output/assistant/runtime.json', help='Hot-reload threshold and wake aliases without reloading model')
    p.add_argument('--wake-silence-ms', type=int, default=350)
    p.add_argument('--command-silence-ms', type=int, default=700)
    p.add_argument('--command-timeout', type=float, default=0, help='Wait for command speech indefinitely when 0')
    p.add_argument('--vad', choices=['webrtc', 'energy'], default='webrtc')
    p.add_argument('--result-seconds', type=float, default=6)
    p.add_argument('--warmup-audio', default='examples/command.wav')
    p.add_argument('--self-test', action='store_true', help='Load/warm model and transcribe warmup audio, without live microphone')
    p.add_argument('--save-audio', action='store_true', help='Save wake and command WAVs for debugging')
    p.add_argument('--output', default='output/assistant')
    a = p.parse_args()
    if a.command_decoder is None:
        a.command_decoder = 'llm'
        try:
            saved = json.loads(Path(a.runtime_config).read_text())
            if not a.full_f210:
                a.command_decoder = saved.get('command_decoder', 'llm')
        except (OSError, ValueError):
            pass
    if a.command_decoder not in {'llm', 'ctc'}:
        p.error('command_decoder must be llm or ctc')
    wake_word = a.wake_word if a.wake_word is not None else input('唤醒词 [你好科慕]: ').strip() or '你好科慕'
    if not wake_word.strip():
        p.error('wake word cannot be empty')
    if not 0 < a.threshold < 1 or min(a.wake_silence_ms, a.command_silence_ms) < 20 or (a.command_timeout < 0 or a.result_seconds <= 0):
        p.error('invalid VAD threshold or timing')
    from voice_assistant.display import ConsoleDisplay, OledDisplay
    from voice_assistant.core import Assistant, Segmenter
    from voice_assistant.capture import AlsaCapture, resolve_audio_device
    display = ConsoleDisplay() if a.display == 'console' else OledDisplay(
        a.font, a.spi_bus, a.spi_device, a.gpio_dc, a.gpio_reset)
    capture = backend = None
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)

    def event(name, **fields):
        pcm = fields.pop('pcm', None)
        stamp = time.time_ns()
        if pcm is not None and a.save_audio:
            path = output/f'{name}-{stamp}.wav'
            with wave.open(str(path), 'wb') as file:
                file.setnchannels(1); file.setsampwidth(2); file.setframerate(16000)
                file.writeframes(pcm)
            fields['audio'] = str(path)
        row = json.dumps(dict(event=name, time_ns=stamp, **fields), ensure_ascii=False)
        print(row, flush=True)
        with (output/'events.jsonl').open('a') as file:
            file.write(row+'\n')
    try:
        display.show('LOADING')
        # Do not validate the wrong board sound card when a USB module is requested.
        initial_device = resolve_audio_device(a.audio_device) if not a.self_test else None
        if initial_device:
            capture = AlsaCapture(initial_device)
            capture.get(timeout=3)
            capture.close()
            capture = None
        from voice_assistant.backend import ResidentBackend
        if backend_instance is None:
            use_packed = bool(a.packed_qwen)
            selection = output/'latency_optimization.json'
            if a.packed_qwen is None and not a.full_f210 and selection.is_file():
                try:
                    tested = json.loads(selection.read_text())
                    use_packed = tested.get('selected') == 'packed' and tested.get('identical_texts') is True
                except (ValueError, OSError):
                    pass
            backend = ResidentBackend(a.model_root, a.device, a.command_decoder, a.full_f210, pack_qwen=use_packed)
        else:
            backend = backend_instance
        if not skip_warmup:
            backend.warmup(a.warmup_audio)
        if a.self_test:
            display.show('AST READY')
            event('self_test_passed', backend='F210' if a.full_f210 else 'Nano', decoder=a.command_decoder)
            return
        def connect_microphone():
            missing_shown = False
            while True:
                device = resolve_audio_device(a.audio_device)
                if device is None:
                    if not missing_shown:
                        display.show('USB MIC MISSING')
                        event('microphone_missing', requested=a.audio_device)
                        missing_shown = True
                    time.sleep(1)
                    continue
                stream = AlsaCapture(device)
                try:
                    stream.get(timeout=3)
                except Exception:
                    stream.close()
                    raise
                event('microphone_connected', device=device, source_rate=48000, model_rate=16000)
                return stream

        # No loading-time audio enters the assistant; READY requires the intended input.
        capture = connect_microphone()
        assistant = Assistant(backend, display, wake_word, a.wake_alias,
                              a.command_timeout, a.result_seconds, event)
        detector = None
        if a.vad == 'webrtc':
            import webrtcvad
            vad = webrtcvad.Vad(2)
            detector = lambda pcm: vad.is_speech(pcm, 16000)
        segmenter = Segmenter(a.threshold, a.wake_silence_ms, speech_detector=detector)
        assistant.ready()
        last_state = assistant.state
        meter_start, meter_peak, meter_frames, meter_voiced = time.monotonic(), 0.0, 0, 0
        config_mtime = None
        while True:
            now = time.monotonic()
            # Process buffered command audio before judging wall-clock timeout.
            if capture.frames.empty() and not (assistant.state == 'command' and segmenter.frames):
                assistant.tick(now)
            if hasattr(display, 'tick'):
                display.tick(now)
            try:
                pcm, timestamp = capture.get()
            except queue.Empty:
                continue
            except RuntimeError as error:
                event('microphone_disconnected', message=str(error))
                capture.close()
                display.show('MIC RECONNECT')
                capture = connect_microphone()
                segmenter.reset()
                assistant.ready()
                last_state = assistant.state
                continue
            if assistant.state != last_state:
                if {assistant.state, last_state} != {'wake', 'result'}:
                    segmenter.reset()
                last_state = assistant.state
            segmenter.silence_ms = a.command_silence_ms if assistant.state == 'command' else a.wake_silence_ms
            utterance = segmenter.feed(pcm, timestamp)
            if assistant.state == 'command' and utterance is None:
                push = getattr(backend, 'push_stream', None)
                if push is not None:
                    push(pcm)
            if segmenter.voiced >= segmenter.min_ms:
                assistant.recording()
            meter_peak = max(meter_peak, segmenter.last_rms)
            meter_frames += 1
            meter_voiced += int(segmenter.last_rms >= segmenter.threshold)
            if now - meter_start >= 2:
                status = dict(state=assistant.state, rms=segmenter.last_rms, peak_rms=meter_peak,
                              threshold=segmenter.threshold, frames=meter_frames, voiced_frames=meter_voiced)
                (output/'status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2))
                event('audio_level', **status)
                meter_start, meter_peak, meter_frames, meter_voiced = now, 0.0, 0, 0
                config = Path(a.runtime_config)
                if config.exists() and config.stat().st_mtime_ns != config_mtime:
                    try:
                        settings = json.loads(config.read_text())
                        threshold = float(settings.get('threshold', segmenter.threshold))
                        if not 0 < threshold < 1:
                            raise ValueError('threshold must be between 0 and 1')
                        configured_decoder = settings.get('command_decoder', backend.command_decoder)
                        if configured_decoder not in {'llm', 'ctc'}:
                            raise ValueError('command_decoder must be llm or ctc')
                        if a.full_f210 and configured_decoder != 'llm':
                            raise ValueError('full F210 does not support CTC command mode')
                        configured_word = settings.get('wake_word', wake_word)
                        if not isinstance(configured_word, str) or not configured_word.strip():
                            raise ValueError('wake_word must be a nonempty string')
                        aliases = settings.get('wake_aliases', [configured_word, *a.wake_alias])
                        if not isinstance(aliases, list) or not all(isinstance(x, str) and x.strip() for x in aliases):
                            raise ValueError('wake_aliases must be a list of nonempty strings')
                        from voice_assistant.core import normalized
                        backend.command_decoder = configured_decoder
                        segmenter.threshold = threshold
                        wake_word = configured_word
                        assistant.wake_word = configured_word
                        assistant.aliases = [normalized(x) for x in [configured_word, *aliases]]
                        config_mtime = config.stat().st_mtime_ns
                        event('config_updated', threshold=threshold, aliases=aliases, wake_word=configured_word, command_decoder=configured_decoder)
                    except (ValueError, TypeError, OSError) as error:
                        event('config_error', message=str(error))
            if utterance is not None:
                assistant.accept(utterance)
    except KeyboardInterrupt:
        event('stopped')
        display.show('STOPPED')
    except Exception as error:
        event('error', message=str(error))
        display.show('ERROR / CHECK LOG')
        raise
    finally:
        if capture:
            capture.close()
        if backend:
            backend.close()
        display.close()


if __name__ == '__main__':
    main()
