"""Priority-based resource leases scoped to B-final work, not the whole session."""
from concurrent.futures import CancelledError
from contextlib import contextmanager
import itertools, threading, time

class PhaseBudget:
    def __init__(self, *, compute=1, om=1, transfer=1, trace=None, session_id='', cancel_event=None, completion_fence=None):
        self.completion_fence=completion_fence
        self.capacity=dict(compute=int(compute),om=int(om),transfer=int(transfer))
        if any(n<1 for n in self.capacity.values()):raise ValueError('resource budgets must be positive')
        self.active=dict.fromkeys(self.capacity,0)
        self.peak=dict.fromkeys(self.capacity,0)
        self.cv=threading.Condition();self.queue=[];self.counter=itertools.count()
        self.waiting_info={};self.inflight={}
        self.trace=trace;self.session_id=session_id;self.cancel_event=cancel_event;self.rows=[]
    def _needs(self,resource):
        if resource=='om':return ('compute','om')
        if resource in self.capacity:return (resource,)
        raise ValueError('unknown phase resource '+str(resource))
    def _fits(self,needs):return all(self.active[k]<self.capacity[k] for k in needs)
    @contextmanager
    def lease(self,stage,*,resource='compute',priority=10,cancel_event=None):
        needs=self._needs(resource);queued=time.perf_counter();cancel=cancel_event or self.cancel_event
        token=(int(priority),next(self.counter),needs)
        with self.cv:
            self.queue.append(token)
            self.waiting_info[token[1]]=dict(stage=stage,resource=resource,priority=priority,ready_time=queued)
            try:
                while True:
                    if cancel is not None and cancel.is_set():raise CancelledError('cancelled while waiting for phase lease')
                    eligible=[x for x in self.queue if self._fits(x[2])]
                    if eligible and min(eligible,key=lambda x:x[:2]) is token:
                        self.queue.remove(token)
                        info=self.waiting_info.pop(token[1])
                        self.inflight[token[1]]=dict(info,start_time=time.perf_counter())
                        for k in needs:
                            self.active[k]+=1;self.peak[k]=max(self.peak[k],self.active[k])
                        break
                    self.cv.wait(.02)
            except BaseException:
                self.queue.remove(token);self.waiting_info.pop(token[1],None);self.cv.notify_all();raise
        started=time.perf_counter();cpu=time.thread_time()
        try:
            if self.trace:self.trace.record(stage+'.phase_queue',queued,started,session_id=self.session_id,resource=resource)
            yield
        finally:
            sync_started=time.perf_counter()
            fence_error=None
            try:
                if self.completion_fence is not None:self.completion_fence(stage,resource)
            except BaseException as error:
                fence_error=error
            finished=time.perf_counter()
            row=dict(stage=stage,resource=resource,priority=priority,ready_time=queued,start_time=started,
                     finish_time=finished,queue_wait_seconds=started-queued,wall_seconds=finished-started,
                     thread_cpu_seconds=time.thread_time()-cpu,
                     completion_wait_seconds=finished-sync_started,
                     device_execution_seconds=None,note='Host lease/submission interval; not a pure device event')
            if self.trace:self.trace.record(stage+'.phase_execution',started,finished,session_id=self.session_id,resource=resource)
            with self.cv:
                self.rows.append(row)
                self.inflight.pop(token[1],None)
                for k in needs:self.active[k]-=1
                self.cv.notify_all()
            if fence_error is not None:raise fence_error
    def snapshot(self):
        with self.cv:return dict(session_id=self.session_id,capacity=dict(self.capacity),active=dict(self.active),
            running_leases=[dict(v) for v in self.inflight.values()],
            queued_leases=[dict(v) for v in self.waiting_info.values()],
            peak_host_leases=dict(self.peak),stages=list(self.rows))
