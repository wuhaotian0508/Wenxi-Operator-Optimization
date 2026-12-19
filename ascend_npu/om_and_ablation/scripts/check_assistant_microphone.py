#!/usr/bin/env python3
"""Measure real microphone levels on OLED without loading the model."""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from voice_assistant.capture import AlsaCapture
from voice_assistant.core import Segmenter
from voice_assistant.display import OledDisplay

capture = display = None
try:
    display = OledDisplay()
    capture = AlsaCapture('plughw:0,1')
    segmenter = Segmenter(threshold=.002)
    started, next_show, peak, frames, voiced = time.monotonic(), 0, 0, 0, 0
    while time.monotonic()-started < 15:
        pcm, stamp = capture.get(timeout=3)
        segmenter.feed(pcm, stamp)
        rms = segmenter.last_rms
        peak, frames, voiced = max(peak, rms), frames+1, voiced+int(rms >= .002)
        if time.monotonic() >= next_show:
            display.show(f'MIC {rms:.4f}')
            print(json.dumps(dict(rms=rms, peak=peak, threshold=.002)), flush=True)
            next_show = time.monotonic()+.25
    print(json.dumps(dict(summary=True, peak_rms=peak, frames=frames, voiced_frames=voiced)), flush=True)
finally:
    if capture: capture.close()
    if display:
        display.show('LOADING')
        display.close()
