import unittest
from pathlib import Path
from types import SimpleNamespace
import torch

from tsasr_f210.model import F210TSASR


class PresenceParallelTest(unittest.TestCase):
    def _model(self, mode):
        model = F210TSASR.__new__(F210TSASR)
        model.device = torch.device('cpu')
        model.presence_parallel = mode
        model._persona_probability = lambda raw, extracted, enrollment: 0.9
        model._campplus_scores = lambda enrollment, extracted: [0.1, 0.2, 0.3]
        model._redimnet_2s_score = lambda enrollment, extracted: 0.4
        return model

    def test_parallel_matches_serial_values(self):
        enrollment = Path('enrollment.wav')
        command = Path('command.wav')
        extracted = Path('extracted.wav')
        serial = self._model('serial')._presence_scores(enrollment, command, extracted)
        parallel_model = self._model('cpu_npu')
        parallel = parallel_model._presence_scores(enrollment, command, extracted)
        self.assertEqual(serial, parallel)
        self.assertEqual(set(parallel_model._last_presence_schedule['tasks']),
                         {'persona', 'campplus', 'redimnet'})

    def test_auto_is_serial_on_npu(self):
        model = self._model('auto')
        model.device = SimpleNamespace(type='npu')
        self.assertEqual(model._presence_mode(), 'serial')

    def test_parallel_tasks_overlap_with_inference_mode(self):
        from threading import Barrier
        barrier = Barrier(3, timeout=5)
        model = self._model('cpu_npu')
        def arrive(value):
            self.assertTrue(torch.is_inference_mode_enabled())
            barrier.wait()  # A serial scheduler cannot reach all three arrivals.
            return value
        model._persona_probability = lambda *args: arrive(.9)
        model._campplus_scores = lambda *args: arrive([.1, .2, .3])
        model._redimnet_2s_score = lambda *args: arrive(.4)
        self.assertEqual(model._presence_scores(Path('e'), Path('c'), Path('x')),
                         (.4, [.1, .2, .3], .9))
