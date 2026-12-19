"""Request-local reuse of the tiny CPU beam bookkeeping already used on 310B.

The vocabulary log-softmax/top-k, network, KV and HF search stay unchanged.
Only the existing small helper transfers are reused within one iteration.
Uses the installed HF helpers themselves; their reviewed source hashes form
the compatibility contract. No process-wide torch functions are replaced.
"""
from contextlib import contextmanager
import hashlib
import inspect

import torch


NAMES = ('_get_running_beams_for_next_iteration', '_update_finished_beams',
         '_check_early_stop_heuristic', '_beam_search_has_unfinished_sequences')


def helper_hashes(decoder):
    return {name: hashlib.sha256(inspect.getsource(getattr(type(decoder), name)).encode()).hexdigest()
            for name in NAMES}


@contextmanager
def beam_handoff(decoder, *, enabled=False):
    """Bind under exclusive Nano ownership, outside the optional NanoProfile.

    HF 4.57.6's reviewed helpers don't mutate their tensor arguments. Their
    outputs are copied to NPU by the existing 310B adaptation. Keep the CPU
    source of those transfers and reuse it for the next helper in THIS step.
    Clear the map before every top-k continuation, before its slice writes.
    Strong references prevent id reuse. Never cache logits/vocabulary tensors.
    """
    state = dict(enabled=enabled, d2h_copies=0, d2h_hits=0, h2d_copies=0,
                 cpu_stop_checks=0, iterations=0)
    if not enabled:
        yield state
        return
    from transformers import __version__
    if __version__ != '4.57.6':
        raise ValueError('Beam handoff requires reviewed HF 4.57.6 helpers')
    expected = {
        '_get_running_beams_for_next_iteration': 'd5e1907d4c1ebaf5382f94328d7a36316d1e7864b87d36d422e91f712a9a7842',
        '_update_finished_beams': '3ac21a100521605cb75e83b3daf70aecdda04b3ebd8d6316126289088a53039b',
        '_check_early_stop_heuristic': '2bb7763432fc31a025ad7f7480e2aa8def9d68eefec6e9885674bd52c380c710',
        '_beam_search_has_unfinished_sequences': '68532f56b80fbd8741c47d67fe88e4a953364f139d5b8b0bd25dee4ffaec2672',
    }
    if helper_hashes(decoder) != expected:
        raise ValueError('HF helper source changed; review mutation/transfer contract first')
    originals = {name:getattr(type(decoder), name).__get__(decoder, type(decoder))
                 if name in NAMES[:2] else getattr(type(decoder), name) for name in NAMES}
    saved, copies = [], {}
    def patch(name, value):
        saved.append((name, name in decoder.__dict__, decoder.__dict__.get(name)))
        setattr(decoder, name, value)
    def cpu(value):
        if not isinstance(value, torch.Tensor) or value.device.type == 'cpu':
            return value
        previous = copies.get(id(value))
        if previous is not None and previous[0] is value:
            state['d2h_hits'] += 1
            return previous[1]
        state['d2h_copies'] += 1
        result = value.cpu()
        copies[id(value)] = (value, result)
        return result
    def device(value, target):
        state['h2d_copies'] += 1
        result = value.to(target)
        copies[id(result)] = (result, value)
        return result
    topk = decoder._get_top_k_continuations
    def continuations(*a, **kw):
        copies.clear()
        state['iterations'] += 1
        return topk(*a, **kw)
    def wrap(name):
        original = originals[name]
        def call(*a, **kw):
            tensors = [v for v in (*a, *kw.values()) if isinstance(v, torch.Tensor)]
            target = tensors[0].device
            result = original(*[cpu(v) for v in a], **{k:cpu(v) for k,v in kw.items()})
            if name == '_beam_search_has_unfinished_sequences':
                state['cpu_stop_checks'] += 1
                return result
            if isinstance(result, tuple):
                return tuple(device(v, target) for v in result)
            return device(result, target)
        return call
    try:
        patch('_get_top_k_continuations', continuations)
        for name in NAMES:
            patch(name, wrap(name))
        yield state
    finally:
        copies.clear()
        for name, existed, value in reversed(saved):
            if existed:
                setattr(decoder, name, value)
            else:
                decoder.__dict__.pop(name, None)
