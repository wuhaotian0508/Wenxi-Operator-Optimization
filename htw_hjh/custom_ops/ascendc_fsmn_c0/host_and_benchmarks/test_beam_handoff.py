"""CPU semantic checks for the actual HF helper contract; no NPU import."""
import unittest
from unittest.mock import patch

import torch
import transformers.utils
import transformers.utils.import_utils

# This test exercises CPU HF semantics. Do not initialize the optional NPU
# backend through Transformers' flash-attention availability checks.
with patch.object(transformers.utils, 'is_torch_npu_available', return_value=False), \
     patch.object(transformers.utils.import_utils, 'is_torch_npu_available', return_value=False):
    from transformers import Qwen3Config, Qwen3ForCausalLM

from beam_handoff import beam_handoff


class BeamHandoffTests(unittest.TestCase):
    def model(self, seed):
        torch.random.default_generator.manual_seed(seed)
        return Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, head_dim=4, eos_token_id=[2, 3], pad_token_id=0,
            attention_dropout=0.)).eval()

    def test_full_hf_search_scores_cache_and_sequences(self):
        for seed in range(4):
            model = self.model(seed)
            kw = dict(input_ids=torch.tensor([[4, 8, 5]]), attention_mask=torch.ones(1, 3, dtype=torch.long),
                      num_beams=4, max_new_tokens=8, do_sample=False, early_stopping=True,
                      return_dict_in_generate=True, output_scores=True)
            with torch.inference_mode():
                original = model.generate(**kw)
                with beam_handoff(model, enabled=True) as state:
                    candidate = model.generate(**kw)
            self.assertTrue(torch.equal(original.sequences, candidate.sequences))
            self.assertTrue(torch.equal(original.sequences_scores, candidate.sequences_scores))
            self.assertTrue(torch.equal(original.beam_indices, candidate.beam_indices))
            self.assertEqual(len(original.scores), len(candidate.scores))
            for a, b in zip(original.scores, candidate.scores):
                self.assertTrue(torch.equal(a, b))
            for a, b in zip(original.past_key_values.layers, candidate.past_key_values.layers):
                self.assertTrue(torch.equal(a.keys, b.keys))
                self.assertTrue(torch.equal(a.values, b.values))
            self.assertGreater(state['iterations'], 0)
            self.assertEqual(state['iterations'], state['cpu_stop_checks'])

    def test_restore_instance_overrides_on_failure(self):
        model = self.model(10)
        original = model._get_top_k_continuations
        model._get_top_k_continuations = original
        before = {k:v for k,v in model.__dict__.items() if k.startswith('_get_') or k.startswith('_check_')}
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with beam_handoff(model, enabled=True):
                raise RuntimeError('injected')
        after = {k:v for k,v in model.__dict__.items() if k.startswith('_get_') or k.startswith('_check_')}
        self.assertEqual(before, after)
        self.assertNotIn('_update_finished_beams', model.__dict__)
        self.assertNotIn('_beam_search_has_unfinished_sequences', model.__dict__)

    def test_changed_helper_is_rejected_before_mutation(self):
        model = self.model(12)
        class Changed(type(model)):
            @staticmethod
            def _beam_search_has_unfinished_sequences(*a, **kw):
                return True
        model.__class__ = Changed
        with self.assertRaisesRegex(ValueError, 'source changed'):
            with beam_handoff(model, enabled=True):
                self.fail('must not enter')
        self.assertNotIn('_get_top_k_continuations', model.__dict__)


if __name__ == '__main__':
    unittest.main()
