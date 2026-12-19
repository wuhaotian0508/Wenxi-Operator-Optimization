import struct
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from voice_assistant.core import Assistant, Segmenter, Utterance


class Backend:
    def __init__(self):
        self.calls = []
    def transcribe(self, pcm, **kwargs):
        self.calls.append((pcm, kwargs))
        return '嗨科慕' if kwargs.get('wake') else '打开客厅的空调'


class Display:
    def __init__(self):
        self.texts = []
        self.flashes = 0
    def show(self, text): self.texts.append(text)
    def flash(self): self.flashes += 1


class AssistantTests(unittest.TestCase):
    def test_wake_starts_enrollment_before_command(self):
        backend, display = Backend(), Display()
        prepared = []
        order = []
        backend.prepare_enrollment = lambda pcm, word: (order.append('dae'), prepared.append((pcm, word)))
        original_transcribe = backend.transcribe
        def transcribe(*args, **kwargs):
            order.append('wake_ctc' if kwargs.get('wake') else 'command')
            return original_transcribe(*args, **kwargs)
        backend.transcribe = transcribe
        assistant = Assistant(backend, display, '嗨科慕', ['嗨科慕'])
        assistant.ready()
        assistant.accept(Utterance(b'wake', 0, 1))
        self.assertEqual(prepared, [(b'wake', '嗨科慕')])
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(order[:2], ['wake_ctc', 'dae'])

    def test_speculative_enrollment_starts_before_wake_decode(self):
        backend, display = Backend(), Display()
        order = []
        backend.speculative_enrollment = True
        backend.prepare_enrollment = lambda *args: order.append('dae')
        original = backend.transcribe
        def transcribe(*args, **kwargs):
            order.append('ctc')
            return original(*args, **kwargs)
        backend.transcribe = transcribe
        Assistant(backend, display, '嗨科慕').accept(Utterance(b'wake', 0, 1))
        self.assertEqual(order, ['dae', 'ctc'])

    def test_wake_command_enrollment_and_timeout(self):
        backend, display = Backend(), Display()
        assistant = Assistant(backend, display, '嗨Colmo', ['嗨科慕'], command_timeout=8)
        assistant.ready()
        assistant.accept(Utterance(b'wake', 0, 1))
        self.assertEqual(assistant.state, 'command')
        self.assertEqual(display.flashes, 1)
        assistant.accept(Utterance(b'command', 1, 2))
        self.assertEqual(backend.calls[-1][1]['enrollment'], b'wake')
        self.assertEqual(display.texts[-1], '打开客厅的空调')
        assistant.tick(assistant.deadline + 1)
        self.assertEqual(display.texts[-1], 'AST READY')
        assistant.accept(Utterance(b'wake', 3, 4))
        assistant.tick(assistant.deadline + 1)
        self.assertEqual(assistant.state, 'wake')
        self.assertIsNone(assistant.wake_audio)

    def test_waits_for_speech_then_complete_silence(self):
        import time
        backend, display = Backend(), Display()
        assistant = Assistant(backend, display, '你好小天', ['嗨科慕'])
        assistant.accept(Utterance(b'wake', 0, 1))
        assistant.tick(time.monotonic() + 3600)
        self.assertEqual(assistant.state, 'command')
        self.assertIsNone(assistant.deadline)
        segmenter = Segmenter(silence_ms=700)
        voice = struct.pack('<320h', *([2000]*320))
        quiet = b'\0'*640
        # Waiting silence must never call the command model.
        for i in range(100):
            self.assertIsNone(segmenter.feed(quiet, i*.02))
        self.assertEqual(len(backend.calls), 1)
        # A 20-second command must not be forcibly submitted at 15 seconds.
        for i in range(1000):
            self.assertIsNone(segmenter.feed(voice, 2+i*.02))
            if segmenter.voiced >= segmenter.min_ms:
                assistant.recording()
        self.assertEqual(display.texts[-1], 'RECORDING')
        self.assertEqual(len(backend.calls), 1)
        for i in range(34):
            self.assertIsNone(segmenter.feed(quiet, 22+i*.02))
        utterance = segmenter.feed(quiet, 22.68)
        self.assertIsNotNone(utterance)
        assistant.accept(utterance)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(display.texts[-1], '打开客厅的空调')

    def test_short_pause_is_one_command(self):
        segmenter = Segmenter(silence_ms=700)
        voice = struct.pack('<320h', *([2000]*320))
        quiet = b'\0'*640
        events = []
        for index, pcm in enumerate([voice]*20 + [quiet]*20 + [voice]*20 + [quiet]*35):
            utterance = segmenter.feed(pcm, index*.02)
            if utterance: events.append(utterance)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].pcm.count(voice), 40)

    def test_speech_detector_rejects_loud_noise(self):
        segmenter = Segmenter(speech_detector=lambda pcm: False)
        noise = struct.pack('<320h', *([3000]*320))
        for i in range(100):
            self.assertIsNone(segmenter.feed(noise, i*.02))
        self.assertFalse(segmenter.frames)

    def test_recording_clears_optional_wait_timeout(self):
        import time
        assistant = Assistant(Backend(), Display(), '嗨科慕', command_timeout=1)
        assistant.accept(Utterance(b'wake', 0, 1))
        assistant.recording()
        assistant.tick(time.monotonic()+100)
        self.assertEqual(assistant.state, 'command')

    def test_wake_while_result_is_displayed(self):
        backend, display = Backend(), Display()
        assistant = Assistant(backend, display, '嗨Colmo', ['嗨科慕'])
        assistant.ready()
        assistant.accept(Utterance(b'wake', 0, 1))
        assistant.accept(Utterance(b'command', 1, 2))
        assistant.accept(Utterance(b'next wake', 2, 3))
        self.assertEqual(assistant.state, 'command')
        self.assertEqual(assistant.wake_audio, b'next wake')

    def test_noise_rejection_and_two_utterances(self):
        segmenter = Segmenter(silence_ms=100)
        voice = struct.pack('<320h', *([2000]*320))
        quiet = b'\0'*640
        events = []
        frames = [quiet]*10 + [voice]*3 + [quiet]*7 + [voice]*12 + [quiet]*7 + [voice]*15 + [quiet]*7
        for index, pcm in enumerate(frames):
            event = segmenter.feed(pcm, index*.02)
            if event: events.append(event)
        self.assertEqual(len(events), 2)
        self.assertLess(events[0].ended, events[1].ended)
        self.assertIn(voice, events[0].pcm)

    def test_response_latency_includes_endpoint_and_display(self):
        import time
        events = []
        assistant = Assistant(Backend(), Display(), '嗨科慕',
                              event=lambda name, **fields: events.append((name, fields)))
        assistant.accept(Utterance(b'wake', 0, 1))
        assistant.accept(Utterance(b'command', 1, 2, speech_ended=time.monotonic()-.7))
        measured = next(fields for name, fields in events if name == 'response_displayed')
        self.assertGreaterEqual(measured['endpoint_seconds'], .7)
        self.assertGreaterEqual(measured['end_to_end_seconds'], measured['endpoint_seconds'])
        self.assertGreaterEqual(measured['result_display_seconds'], 0)
        self.assertGreaterEqual(measured['inference_seconds'], 0)

    def test_no_command_before_wake(self):
        backend, display = Backend(), Display()
        assistant = Assistant(backend, display, 'not a matching phrase')
        assistant.accept(Utterance(b'noise', 0, 1))
        self.assertEqual(assistant.state, 'wake')
        self.assertFalse(any('enrollment' in kwargs for _, kwargs in backend.calls))

    def test_full_f210_rejection_displays_notarget(self):
        class RejectBackend(Backend):
            def __init__(self):
                super().__init__()
                self.last_f210_result = None

            def transcribe(self, pcm, **kwargs):
                self.calls.append((pcm, kwargs))
                if kwargs.get('wake'):
                    return '你好科慕'
                self.last_f210_result = {
                    'output': 'NULL', 'accepted': False,
                    'presence_probability': 0.2,
                }
                return 'NULL'

        backend, display = RejectBackend(), Display()
        events = []
        assistant = Assistant(backend, display, '你好科慕',
                              event=lambda name, **fields: events.append((name, fields)))
        assistant.accept(Utterance(b'wake', 0, 1))
        assistant.accept(Utterance(b'command', 1, 2))
        self.assertEqual(display.texts[-1], 'No Target')
        result = next(fields for name, fields in events if name == 'result')
        self.assertEqual(result['text'], 'NULL')
        self.assertEqual(result['display_text'], 'No Target')
        self.assertFalse(result['accepted'])




class InputSelectionTests(unittest.TestCase):
    def test_usb_does_not_fall_back_to_board(self):
        import tempfile
        from voice_assistant.capture import resolve_audio_device
        with tempfile.TemporaryDirectory() as d:
            card = Path(d)/'card0'
            (card/'pcm1c').mkdir(parents=True)
            (card/'id').write_text('ascend310b')
            self.assertIsNone(resolve_audio_device('usb', d))
            self.assertEqual(resolve_audio_device('auto', d), 'plughw:0,1')
            usb = Path(d)/'card1'
            (usb/'pcm0c').mkdir(parents=True)
            (usb/'usbid').write_text('1234:5678')
            (usb/'id').write_text('USBAudio')
            self.assertEqual(resolve_audio_device('usb', d), 'plughw:CARD=USBAudio,DEV=0')
            self.assertEqual(resolve_audio_device('hw:2,0', d), 'hw:2,0')


if __name__ == '__main__': unittest.main()


class EnrollmentSchedulingTests(unittest.TestCase):
    def test_non_wake_does_not_submit_dae_by_default(self):
        backend, display = Backend(), Display()
        submitted = []
        backend.prepare_enrollment = lambda *args: submitted.append(args)
        backend.transcribe = lambda *args, **kwargs: '打开空调'
        Assistant(backend, display, '你好科慕').accept(Utterance(b'noise', 0, 1))
        self.assertEqual(submitted, [])
