import unittest
from types import SimpleNamespace
from pathlib import Path
import torch
from torch import nn
from transformers.generation.utils import GenerationMixin
from tsasr_f210.npu_ops import adapt_beam_search


class BeamAdapterTest(unittest.TestCase):
    def test_same_topk_sequences_and_beam_indices(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        original = SimpleNamespace(_gather_beams=GenerationMixin._gather_beams)
        adapted = SimpleNamespace(_check_early_stop_heuristic=GenerationMixin._check_early_stop_heuristic)
        adapt_beam_search(adapted)
        arguments = dict(accumulated_log_probs=torch.randn(2, 4 * 23),
            running_sequences=torch.randint(0, 23, (2, 4, 12)),
            running_beam_indices=torch.zeros(2, 4, 12, dtype=torch.long),
            cur_len=3, decoder_prompt_len=1, do_sample=False,
            beams_to_keep=8, num_beams=4, vocab_size=23, batch_size=2)
        expected = GenerationMixin._get_top_k_continuations(original, **arguments)
        actual = adapted._get_top_k_continuations(**arguments)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_transcribe_passes_selected_beam_without_bookkeeping(self):
        from tsasr_f210.model import F210TSASR

        class LLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))
                self.config = SimpleNamespace(pad_token_id=0, eos_token_id=1)
                self.seen = []

            def generate(self, **kwargs):
                self.seen.append(kwargs['num_beams'])
                return torch.tensor([[1]])

        class Nano:
            def __init__(self):
                self.llm = LLM()

            def get_prompt(self, *_args):
                return ''

            def generate_chatml(self, *_args):
                return {}

            def inference_prepare(self, *_args, **_kwargs):
                return (torch.zeros(1, 1, 2), None,
                        {'attention_mask': torch.ones(1, 1, dtype=torch.long)}, None, None)

        class Tokenizer:
            def batch_decode(self, *_args, **_kwargs):
                return ['测试']

        model = F210TSASR.__new__(F210TSASR)
        model.device = torch.device('cpu')
        model.nano_num_beams = 4
        model.nano_wrapper = SimpleNamespace(model=Nano(), kwargs={
            'tokenizer': Tokenizer(), 'frontend': object(), 'device': 'cpu'})
        self.assertEqual(model._transcribe(Path('dummy.wav'), num_beams=1), '测试')
        self.assertEqual(model.nano_wrapper.model.llm.seen, [1])
