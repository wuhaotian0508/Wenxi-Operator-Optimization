"""Request-local B1/beam4 dispatch reduction; HF search/cache remain unchanged.

The existing 310B adaptation keeps top-k on the original device and performs
integer division/remainder on CPU. This candidate retains exactly that path,
but transfers the two tiny integer arrays together and omits B1 zero offsets.
It never moves the vocabulary scores to CPU or maintains a second beam state.
No model or device runtime is initialized by this module.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
import functools
import inspect
import threading

import torch

_active = ContextVar('f210_nano_beam_candidate', default=None)
_lock = threading.Lock()
_MARKER = '_f210_b1_beam_candidate'
_TOPK_ARGUMENTS = ('accumulated_log_probs', 'running_sequences', 'running_beam_indices',
                   'cur_len', 'decoder_prompt_len', 'do_sample', 'beams_to_keep',
                   'num_beams', 'vocab_size', 'batch_size')


@dataclass
class BeamCandidateState:
    decoder: object
    span_factory: object = None
    optimized_topk_calls: int = 0
    zero_offset_gathers: int = 0
    packed_integer_transfers: int = 0
    fallbacks: list = field(default_factory=list)

    def span(self, name):
        return self.span_factory(name) if self.span_factory is not None else nullcontext()


def _state(decoder):
    value = _active.get()
    return value if value is not None and value.decoder is decoder else None


def nano_beam_candidate_active(decoder):
    return _state(decoder) is not None


def _install(decoder):
    with _lock:
        if getattr(decoder, _MARKER, None) is not None:
            return
        original_gather = decoder._gather_beams
        original_topk = decoder._get_top_k_continuations
        parameters = tuple(inspect.signature(original_topk).parameters)
        if parameters != _TOPK_ARGUMENTS:
            raise ValueError('Installed HF/adapted top-k helper contract changed')

        @functools.wraps(original_gather)
        def gather(tensor, indices):
            state = _state(decoder)
            if (state is None or tensor.ndim < 2 or indices.ndim != 2 or
                    tensor.shape[0] != 1 or indices.shape[0] != 1 or
                    indices.dtype != torch.int64 or indices.device != tensor.device):
                return original_gather(tensor, indices)
            state.zero_offset_gathers += 1
            # batch_offset is identically zero for B1. Keep the same
            # index_select operation already validated by the 310B adaptation.
            selected = tensor.reshape(tensor.shape[1], *tensor.shape[2:]).index_select(
                0, indices.reshape(-1))
            return selected.reshape(1, indices.shape[1], *tensor.shape[2:])

        @functools.wraps(original_topk)
        def topk(accumulated_log_probs, running_sequences, running_beam_indices,
                 cur_len, decoder_prompt_len, do_sample, beams_to_keep,
                 num_beams, vocab_size, batch_size):
            state = _state(decoder)
            if (state is None or batch_size != 1 or num_beams != 4 or do_sample):
                if state is not None:
                    state.fallbacks.append('non-B1/beam4 deterministic helper')
                return original_topk(
                    accumulated_log_probs, running_sequences, running_beam_indices,
                    cur_len, decoder_prompt_len, do_sample, beams_to_keep,
                    num_beams, vocab_size, batch_size)
            state.optimized_topk_calls += 1
            with state.span('beam_candidate_topk_dispatch'):
                scores, indices = torch.topk(accumulated_log_probs, k=beams_to_keep)
            with state.span('beam_candidate_d2h_copy_and_wait'):
                selected = indices.cpu()
            # The old path performs two transfers of [B,K] int64 arrays. A
            # single contiguous [2,B,K] copy followed by views preserves bits.
            packed = torch.stack((selected // vocab_size, selected % vocab_size), dim=0)
            with state.span('beam_candidate_h2d_copy_and_dispatch'):
                packed = packed.to(indices.device)
            state.packed_integer_transfers += 1
            beam, tokens = packed.unbind(0)
            beam_indices = decoder._gather_beams(running_beam_indices, beam)
            sequences = decoder._gather_beams(running_sequences, beam)
            sequences[:, :, cur_len] = tokens
            # B1's global batch offset is exactly zero; keep original beam IDs.
            beam_indices[:, :, cur_len - decoder_prompt_len] = beam
            return scores, sequences, beam_indices

        saved = [(name, name in decoder.__dict__, decoder.__dict__.get(name))
                 for name in ('_gather_beams', '_get_top_k_continuations')]
        try:
            decoder._gather_beams = gather
            decoder._get_top_k_continuations = topk
            setattr(decoder, _MARKER, True)
        except BaseException:
            for name, existed, value in reversed(saved):
                if existed:
                    setattr(decoder, name, value)
                else:
                    delattr(decoder, name)
            raise


@contextmanager
def bind_nano_beam_candidate(decoder, *, span_factory=None):
    """Enable only in this request; bind outside _transcribe's NanoProfile.

    No process-wide defaults or HF generate arguments change. Outside this
    context the installed inert dispatchers call the exact retained helpers.
    The caller owns the normal Nano instance lock; no new lock is held during
    decode. Optional span_factory may be the existing profile_span function.
    """
    if _active.get() is not None:
        raise RuntimeError('Nested beam candidate bindings are unsupported')
    _install(decoder)
    state = BeamCandidateState(decoder, span_factory)
    token = _active.set(state)
    try:
        yield state
    finally:
        _active.reset(token)
