"""Context-local leases on neural forwards; CPU spectral work stays outside."""
from contextvars import ContextVar
from contextlib import contextmanager
import functools, threading
_active=ContextVar('presence_phase',default=None)
_lock=threading.Lock()

@contextmanager
def bind_presence_stages(model,session_id,lease_factory):
    with _lock:
        marker=getattr(model,'_presence_stage_hooks',None) or object()
        targets=[]
        camp=getattr(getattr(model,'campplus',None),'model',None)
        if camp is not None:targets.append((camp,'forward','presence_cam_forward','compute'))
        redim=getattr(model,'redimnet',None)
        graphs=getattr(redim,'graphs',None)
        # Discover newly applied batch graphs as well as their original B1 fallback.
        batch_graph=getattr(redim,'graph',None)
        if batch_graph is not None:targets.append((batch_graph,'run_tensors','presence_redim_batch_om','om'))
        if graphs is None and batch_graph is not None:graphs=getattr(getattr(redim,'original',None),'graphs',None)
        if graphs is not None:
            targets.extend((graph,'run_tensors','presence_redim_om_'+str(frames),'om') for frames,graph in graphs.items())
        elif redim is not None:targets.append((redim,'forward','presence_redim_forward','compute'))
        persona=getattr(model,'persona',None)
        if persona is not None:targets.append((persona,'forward','presence_persona_forward','compute'))
        installed=[]
        try:
            for owner,name,stage,resource in targets:
                state=dict(getattr(owner,'_presence_phase_dispatch',{}))
                if state.get(name) is marker:continue
                original=getattr(owner,name);existed=name in owner.__dict__;prior=owner.__dict__.get(name)
                @functools.wraps(original)
                def call(*args,_original=original,_stage=stage,_resource=resource,**kwargs):
                    binding=_active.get()
                    if binding is None or binding[0] is not marker:return _original(*args,**kwargs)
                    with binding[1](_stage,resource=_resource,priority=10):return _original(*args,**kwargs)
                installed.append((owner,name,existed,prior,getattr(owner,'_presence_phase_dispatch',None)))
                setattr(owner,name,call);state[name]=marker;owner._presence_phase_dispatch=state
            model._presence_stage_hooks=marker
        except BaseException:
            for owner,name,existed,prior,state in reversed(installed):
                if existed:setattr(owner,name,prior)
                else:owner.__dict__.pop(name,None)
                if state is None:owner.__dict__.pop('_presence_phase_dispatch',None)
                else:owner._presence_phase_dispatch=state
            raise
    token=_active.set((marker,lease_factory))
    try:yield
    finally:_active.reset(token)
