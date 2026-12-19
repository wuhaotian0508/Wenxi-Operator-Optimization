import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch import nn
from tsasr_f210.model import F210TSASR
from persona.model import PersonaTSEPresenceGate


class EnrollmentPrefetchTest(unittest.TestCase):
    def test_prefetch_preserves_rng_and_is_consumed_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'wake.wav'
            sf.write(path, np.zeros(400, np.float32), 16000)
            model = F210TSASR.__new__(F210TSASR)
            model.device = torch.device('cpu')
            prepared, random_values = [], []
            def separate(wake, text):
                prepared.append(text)
                torch.rand(4)
                return dict(waveform=torch.zeros(1, 400), path=wake,
                            ids=[1], missing=[], rng_state=torch.get_rng_state())
            def dae(command, enrollment, condition):
                random_values.append(torch.rand(3))
                return command, None
            model._separate_enrollment = separate
            model._condition = lambda waveform, text: ({}, [1], [])
            model._listen_file = lambda name, waveform: Path(directory) / name
            model.dae = dae
            torch.manual_seed(20260904)
            model._extract(path, path, '你好科慕')
            expected = random_values[-1]
            model.prepare_enrollment(path, '你好科慕')
            count = len(prepared)
            torch.rand(100)  # Work between prefetch and command must not alter dither.
            model._extract(path, path, '你好科慕')
            self.assertEqual(len(prepared), count)
            torch.testing.assert_close(random_values[-1], expected, rtol=0, atol=0)
            model._extract(path, path, '你好科慕')
            self.assertEqual(len(prepared), count + 1)
            model.prepare_enrollment(path, '你好科慕')
            count = len(prepared)
            sf.write(path, np.ones(400, np.float32) * .1, 16000)
            model._extract(path, path, '你好科慕')
            self.assertEqual(len(prepared), count + 1)

    def test_cached_wavlm_enrollment_features_are_equivalent(self):
        class Frontend(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, waveform, lengths):
                self.calls += 1
                features = waveform[:, :4].unsqueeze(-1).expand(-1, 4, 768)
                return features, None, torch.full(
                    (waveform.shape[0],), 4, dtype=torch.long,
                    device=waveform.device,
                )

        torch.manual_seed(7)
        gate = PersonaTSEPresenceGate.__new__(PersonaTSEPresenceGate)
        nn.Module.__init__(gate)
        gate.branches = 'raw_tse'
        gate.enrollment_reduction = 'max'
        gate.topk = 5
        gate.wavlm_frontend = Frontend()
        gate.shared_projection = nn.Linear(768, 128)
        gate.score_projection = nn.Sequential(nn.Linear(2, 128), nn.ReLU())
        gate.pooling = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        # Use the real pooling/classifier modules to exercise the cached branch.
        from persona.wavlm import AttentiveStatisticsPooling
        gate.pooling = AttentiveStatisticsPooling(128, 64)
        gate.summary_score = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        gate.classifier = nn.Sequential(nn.Linear(257, 128), nn.ReLU(),
                                        nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        gate.eval()
        mixture = torch.randn(1, 8)
        extracted = torch.randn(1, 8)
        lengths = torch.tensor([8])
        enrollment = torch.randn(1, 8)
        enrollment_lengths = torch.tensor([8])

        uncached = gate(mixture, extracted, lengths, enrollment, enrollment_lengths)
        self.assertEqual(gate.wavlm_frontend.calls, 2)
        cached_features, _, cached_lengths = gate.wavlm_frontend(enrollment, enrollment_lengths)
        gate.wavlm_frontend.calls = 0
        cached = gate(
            mixture, extracted, lengths, enrollment, enrollment_lengths,
            enrollment_features=cached_features,
            enrollment_feature_lengths=cached_lengths,
        )
        self.assertEqual(gate.wavlm_frontend.calls, 1)
        torch.testing.assert_close(uncached, cached, rtol=0, atol=0)


class BackendPrefetchTest(unittest.TestCase):
    def test_preparation_is_async_and_published_after_completion(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from types import SimpleNamespace
        from voice_assistant.backend import ResidentBackend
        started, release = Event(), Event()
        def prepare(path, text):
            started.set()
            if not release.wait(5):
                raise RuntimeError('test worker timed out')
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as pool:
            backend = ResidentBackend.__new__(ResidentBackend)
            backend.device = 'cpu'
            backend.scratch = SimpleNamespace(name=directory)
            backend.full = SimpleNamespace(prepare_enrollment=prepare)
            backend.enrollment_future = None
            backend.enrollment_worker = pool
            backend.prefetch_status = {}
            try:
                backend.prepare_enrollment(b'\x00\x00' * 400, '你好科慕')
                self.assertTrue(started.wait(3))
                self.assertFalse(backend.enrollment_future.done())
                self.assertEqual(backend.prefetch_status['state'], 'running')
            finally:
                release.set()
            backend.enrollment_future.result(timeout=3)
            self.assertEqual(backend.prefetch_status['state'], 'ready')
