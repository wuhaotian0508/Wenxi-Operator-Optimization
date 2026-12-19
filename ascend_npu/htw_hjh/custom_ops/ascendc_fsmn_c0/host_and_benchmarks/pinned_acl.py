"""Opt-in ReDim transport: unchanged B1 OM, pinned copies on one ACL stream."""
from contextlib import contextmanager
import ctypes
import threading


class PinnedGraph:
    def __init__(self,graph):
        self.graph=graph;self.acl=graph.acl;self.stream=None;self.host=[];self.closed=False
        self.lock=threading.RLock();self.calls=0
        from tsasr_f210.acl_model import check
        self.check=check
        if len(graph.in_buffers)!=1 or len(graph.out_buffers)!=1:
            raise ValueError('ReDim single-input/output contract required')
        if self.acl.mdl.get_input_data_type(graph.desc,0)!=0 or self.acl.mdl.get_output_data_type(graph.desc,0)!=0:
            raise ValueError('Original FP32 ReDim tensor IO required')
        dimensions,code=self.acl.mdl.get_output_dims(graph.desc,0);check(code,'pinned output dimensions')
        self.shape=tuple(dimensions['dims'])
        dimensions,code=self.acl.mdl.get_input_dims(graph.desc,0);check(code,'pinned input dimensions')
        self.input_shape=tuple(dimensions['dims'])
        if not self.input_shape or self.input_shape[0]!=1:raise ValueError('Only the validated original B1 graph is supported')
        self.context,code=self.acl.rt.get_context();check(code,'pinned context')
        try:
            self.stream,code=self.acl.rt.create_stream();check(code,'pinned create stream')
            for _,size,_ in (graph.in_buffers[0],graph.out_buffers[0]):
                pointer,code=self.acl.rt.malloc_host(size);check(code,'pinned malloc host');self.host.append(pointer)
        except BaseException:
            self.close();raise

    def run_tensors(self,tensors):
        import numpy as np
        import torch
        if len(tensors)!=1 or tensors[0].device.type!='npu' or tensors[0].dtype!=torch.float32 or not tensors[0].is_contiguous():
            raise ValueError('Original contiguous FP32 NPU feature tensor required')
        if tuple(tensors[0].shape)!=self.input_shape:raise ValueError('Pinned ReDim feature shape differs from original graph')
        with self.lock:
            context,code=self.acl.rt.get_context();self.check(code,'pinned current context')
            if context!=self.context:raise ValueError('ReDim caller uses a different ACL context')
            # PyTorch completes the producing stream for this logical read.
            # No device-wide fence is inserted before submitting the ACL model.
            array=tensors[0].detach().cpu().contiguous().numpy()
            src,size,_=self.graph.in_buffers[0];dst,out_size,_=self.graph.out_buffers[0]
            if array.nbytes!=size:raise ValueError('Pinned input byte contract differs')
            output=np.empty(self.shape,dtype=np.float32)
            if output.nbytes!=out_size:raise ValueError('Pinned output byte contract differs')
            ctypes.memmove(self.host[0],array.ctypes.data,size)
            self.check(self.acl.rt.memcpy_async(src,size,self.host[0],size,1,self.stream),'pinned H2D')
            self.check(self.acl.mdl.execute_async(self.graph.model_id,self.graph.inputs,self.graph.outputs,self.stream),'pinned model execute')
            self.check(self.acl.rt.memcpy_async(self.host[1],out_size,dst,out_size,2,self.stream),'pinned D2H')
            self.check(self.acl.rt.synchronize_stream(self.stream),'pinned completion')
            ctypes.memmove(output.ctypes.data,self.host[1],out_size)
            self.calls+=1
            return [torch.from_numpy(output).to(tensors[0].device)]

    def close(self):
        if self.closed:return
        if self.stream is not None:
            self.check(self.acl.rt.synchronize_stream(self.stream),'pinned close completion')
        for pointer in self.host:self.check(self.acl.rt.free_host(pointer),'pinned free host')
        if self.stream is not None:self.check(self.acl.rt.destroy_stream(self.stream),'pinned destroy stream')
        self.closed=True


class PinnedReDim:
    def __init__(self,model):
        graphs=getattr(model.redimnet,'graphs',None)
        if not graphs:raise ValueError('Existing original ReDim OM graphs required')
        self.items=[]
        try:
            for graph in graphs.values():self.items.append((graph,PinnedGraph(graph)))
        except BaseException:
            self.close();raise
        self.metadata=dict(graphs=len(self.items),network='original B1 OM unchanged',input='original FP32 features',
                           copy='pinned H2D, model and pinned D2H on one owned ACL stream',
                           output='original FP32 NPU embedding',numeric_gate='all5features and probability<=1e-6; same decision',
                           frontend_changed=False,target_cache=False,window_count_changed=False)

    @property
    def calls(self):return sum(adapter.calls for _,adapter in self.items)

    @contextmanager
    def bind(self,enabled=False):
        saved=[]
        try:
            if enabled:
                for graph,adapter in self.items:
                    saved.append((graph,'run_tensors' in graph.__dict__,graph.__dict__.get('run_tensors')))
                    graph.run_tensors=adapter.run_tensors
            yield
        finally:
            for graph,existed,original in reversed(saved):
                if existed:graph.run_tensors=original
                else:graph.__dict__.pop('run_tensors',None)

    def close(self):
        for _,adapter in self.items:adapter.close()
