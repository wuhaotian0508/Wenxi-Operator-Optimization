"""Opt-in, once-per-utterance raw token capture for paired board validation.

No per-token profiler or synchronization. Negative-session captures are private
and are never exposed by the Result Gate. Disabled unless explicitly installed.
"""
from contextvars import ContextVar
import threading
_active=ContextVar('f210_benchmark_capture',default=None)

def install(model):
    if getattr(model,'_benchmark_capture_installed',False):return
    local=threading.local();model._benchmark_nano_local=local
    original_transcribe=model._transcribe
    original_generate=model.nano_wrapper.model.llm.generate
    def generate(*args,**kwargs):
        output=original_generate(*args,**kwargs)
        record=_active.get()
        if record is not None:record['raw_token_ids']=output.detach().cpu().tolist()
        return output
    def transcribe(*args,**kwargs):
        record=dict(session_id=kwargs.get('session_id'),raw_token_ids=None)
        local.record=None
        token=_active.set(record)
        try:
            result=original_transcribe(*args,**kwargs)
            local.record=record
            return result
        finally:_active.reset(token)
    model.nano_wrapper.model.llm.generate=generate
    model._transcribe=transcribe
    model._benchmark_capture_installed=True
