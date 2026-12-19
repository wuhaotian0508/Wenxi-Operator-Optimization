"""Hardware-independent utterance segmentation and assistant state machine."""
from collections import deque
from dataclasses import dataclass
import array
import math
import time
import unicodedata


def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())


@dataclass
class Utterance:
    pcm: bytes
    started: float
    ended: float
    speech_ended: float | None = None


class Segmenter:
    """16 kHz mono s16le, fixed 20 ms frames, RMS endpoint detection."""
    def __init__(self, threshold=0.012, silence_ms=700, min_ms=180, max_seconds=None, speech_detector=None):
        self.threshold = threshold
        self.silence_ms = silence_ms
        self.min_ms = min_ms
        self.max_seconds = max_seconds
        self.speech_detector = speech_detector
        self.reset()

    def reset(self):
        self.preroll = deque(maxlen=10)
        self.frames = []
        self.silence = self.voiced = 0
        self.started = None
        self.last_voice_end = None
        self.last_rms = 0.0

    def retained_frames(self):
        # Keep up to 100 ms of trailing silence in the model input.
        trim = max(0, self.silence // 20 - 5)
        return self.frames[:-trim] if trim else self.frames

    def feed(self, pcm, timestamp):
        samples = array.array('h', pcm)
        rms = math.sqrt(sum(x*x for x in samples)/max(1, len(samples)))/32768
        self.last_rms = rms
        speech = self.speech_detector(pcm) if self.speech_detector is not None else True
        voiced = rms >= self.threshold and speech
        if not self.frames:
            if not voiced:
                self.preroll.append((pcm, timestamp))
                return None
            self.started = self.preroll[0][1] if self.preroll else timestamp
            self.frames = [f for f, _ in self.preroll]
            self.preroll.clear()
        if voiced:
            self.last_voice_end = timestamp + .02
        self.frames.append(pcm)
        self.voiced += 20 if voiced else 0
        self.silence = 0 if voiced else self.silence + 20
        if self.silence >= self.silence_ms or (self.max_seconds is not None and len(self.frames)*0.02 >= self.max_seconds):
            utterance = Utterance(b''.join(self.retained_frames()), self.started, timestamp + .02, self.last_voice_end)
            valid = self.voiced >= self.min_ms
            self.reset()
            return utterance if valid else None
        return None


class Assistant:
    def __init__(self, backend, display, wake_word, aliases=(), command_timeout=0, result_seconds=4,
                 event=lambda *a, **k: None):
        self.backend, self.display = backend, display
        self.wake_word = wake_word
        self.aliases = [normalized(w) for w in (wake_word, *aliases) if normalized(w)]
        if not self.aliases:
            raise ValueError('wake word must not be empty')
        self.command_timeout, self.result_seconds = command_timeout, result_seconds
        self.event = event
        self.state = 'wake'
        self.wake_audio = None
        self.deadline = None
        self.recording_active = False

    def ready(self):
        self.state, self.deadline, self.wake_audio = 'wake', None, None
        self.recording_active = False
        self.display.show('AST READY')
        self.event('ready', wake_word=self.wake_word)

    def tick(self, now):
        if self.state == 'command' and self.deadline is not None and now >= self.deadline:
            self.event('command_timeout')
            self.ready()
        elif self.state == 'result' and now >= self.deadline:
            self.ready()

    def recording(self):
        if self.state == 'command' and not self.recording_active:
            self.recording_active = True
            # The optional waiting timeout applies only before speech begins.
            self.deadline = None
            self.display.show('RECORDING')
            self.event('recording_started')

    def accept(self, utterance):
        if self.state in {'wake', 'result'}:
            # Confirmation-first avoids separating every non-wake utterance.
            # Speculative execution is an opt-in board experiment.
            prepare = getattr(self.backend, 'prepare_enrollment', None)
            speculative = getattr(self.backend, 'speculative_enrollment', False)
            if prepare is not None and speculative:
                prepare(utterance.pcm, self.wake_word)
                self.event('enrollment_prefetch_started', pcm=utterance.pcm)
            text = self.backend.transcribe(utterance.pcm, wake=True)
            self.event('wake_candidate', text=text)
            if any(word in normalized(text) for word in self.aliases):
                self.wake_audio = utterance.pcm
                if prepare is not None and not speculative:
                    prepare(self.wake_audio, self.wake_word)
                self.state = 'command'
                self.recording_active = False
                self.deadline = time.monotonic() + self.command_timeout if self.command_timeout > 0 else None
                self.display.flash()
                self.display.show('LISTENING')
                self.event('wake', text=text, pcm=utterance.pcm)
        elif self.state == 'command':
            processing_started = time.monotonic()
            self.display.show('RECOGNIZING')
            started = time.perf_counter()
            status_display_seconds = time.monotonic() - processing_started
            take = getattr(self.backend, 'take_streamed_b', None)
            text = self.backend.transcribe(utterance.pcm, wake=False,
                                           enrollment=self.wake_audio, wake_word=self.wake_word,
                                           b_path=take() if take is not None else None)
            inference_seconds = time.perf_counter()-started
            f210_result = getattr(self.backend, 'last_f210_result', None)
            rejected = text == 'NULL' and isinstance(f210_result, dict) and f210_result.get('accepted') is False
            display_text = 'No Target' if rejected else (text or 'NO SPEECH')
            self.event('result', text=text, display_text=display_text,
                       accepted=f210_result.get('accepted') if isinstance(f210_result, dict) else None,
                       presence_probability=f210_result.get('presence_probability') if isinstance(f210_result, dict) else None,
                       enrollment_prefetch=f210_result.get('enrollment_prefetch') if isinstance(f210_result, dict) else None,
                       seconds=inference_seconds, pcm=utterance.pcm)
            display_started = time.monotonic()
            self.display.show(display_text)
            displayed = time.monotonic()
            self.event('response_displayed', text=text, display_text=display_text,
                       inference_seconds=inference_seconds,
                       status_display_seconds=status_display_seconds,
                       result_display_seconds=displayed-display_started,
                       endpoint_seconds=processing_started-utterance.speech_ended if utterance.speech_ended is not None else None,
                       end_to_end_seconds=displayed-utterance.speech_ended if utterance.speech_ended is not None else None)
            self.state = 'result'
            self.deadline = time.monotonic() + self.result_seconds
