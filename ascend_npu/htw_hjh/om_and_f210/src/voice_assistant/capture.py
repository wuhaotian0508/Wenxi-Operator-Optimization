"""Continuous ALSA capture in a producer thread, independent of inference latency."""
import queue
import subprocess
import threading
import time


class AlsaCapture:
    def __init__(self, device, seconds=30):
        self.frames = queue.Queue(maxsize=int(seconds/.02))
        self.error = None
        self.stop = threading.Event()
        self.process = subprocess.Popen(['arecord', '-q', '-D', device, '-t', 'raw',
            '-f', 'S16_LE', '-r', '48000', '-c', '1'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            import numpy as np
            import soxr
            # This board's codec has a fixed 48 kHz clock even when ALSA accepts 16 kHz.
            resampler = soxr.ResampleStream(48000, 16000, 1, dtype='int16', quality='MQ')
            pending = bytearray()
            while not self.stop.is_set():
                pcm = self.process.stdout.read(1920)  # 20 ms of real 48 kHz audio
                if len(pcm) != 1920:
                    error = self.process.stderr.read().decode(errors='replace')
                    raise RuntimeError('Microphone capture stopped: ' + error.strip())
                pending.extend(resampler.resample_chunk(np.frombuffer(pcm, dtype='<i2')).astype('<i2').tobytes())
                while len(pending) >= 640:
                    timestamp = time.monotonic() - len(pending)/32000
                    frame = bytes(pending[:640])
                    del pending[:640]
                    try:
                        self.frames.put_nowait((frame, timestamp))
                    except queue.Full:
                        raise RuntimeError('Audio queue overflow; speech would be lost. Use faster decoder or reduce background speech.')
        except Exception as error:
            if not self.stop.is_set():
                self.error = error

    def get(self, timeout=.1):
        if self.error is not None:
            raise self.error
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            if self.error is not None:
                raise self.error
            raise

    def close(self):
        self.stop.set()
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.thread.join(timeout=2)
        self.process.stdout.close()
        self.process.stderr.close()


def resolve_audio_device(spec, proc_root='/proc/asound'):
    """Select an actual USB capture card, never silently substitute board noise."""
    if spec not in {'usb', 'auto'}:
        return spec
    from pathlib import Path
    root = Path(proc_root)
    devices = []
    for card in sorted(root.glob('card[0-9]*')):
        if not (card/'usbid').is_file():
            continue
        for capture in sorted(card.glob('pcm*c')):
            device = capture.name[3:-1]
            if device.isdigit():
                devices.append(f'plughw:CARD={(card/"id").read_text().strip()},DEV={device}')
    if len(devices) > 1:
        raise RuntimeError('Multiple USB capture devices; select one with --audio-device: '+', '.join(devices))
    if devices:
        return devices[0]
    return 'plughw:0,1' if spec == 'auto' else None
