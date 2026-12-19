"""Instance-scoped ACL synchronization experiment with a pinned original body.

Only the existing pre-execute device synchronization becomes current-stream
synchronization. Allocation, byte checks, ACL execution, completion wait,
descriptor lifetimes and cleanup are copied unchanged from the pinned method.
No torch API or process-wide OM class is monkeypatched.

Queue-drain behavior was checked against Ascend/pytorch v2.6.0,
torch_npu/csrc/core/npu/NPUStream.cpp, NPUStream::stream/synchronize:
https://github.com/Ascend/pytorch/blob/v2.6.0/torch_npu/csrc/core/npu/NPUStream.cpp
The board still requires queued-input and complete inference validation.
"""
from contextlib import contextmanager
import hashlib
import inspect
import textwrap
from types import MethodType


ORIGINAL_SHA256 = '996c7c2645ae6c00acae0a8a3cec282cfc8a3baaadf1587c3faded25cf561c63'


class OmCurrentStreamSync:
    def __init__(self, graphs):
        from tsasr_f210.acl_model import OmModel
        original = OmModel.run_tensors
        source = inspect.getsource(original)
        if hashlib.sha256(source.encode()).hexdigest() != ORIGINAL_SHA256:
            raise ValueError('OM adapter changed; re-review before stream synchronization experiment')
        before = 'torch.npu.synchronize(tensors[0].device)'
        after = 'torch.npu.current_stream(tensors[0].device).synchronize()'
        if source.count(before) != 1:
            raise ValueError('Expected one original pre-execute synchronization')
        candidate = textwrap.dedent(source.replace(before,after))
        namespace = dict(original.__globals__)
        exec(compile(candidate,__file__,'exec'),namespace)
        self.forward = namespace['run_tensors']
        self.graphs = list({id(graph):graph for graph in graphs}.values())
        if any(type(graph) is not OmModel for graph in self.graphs):
            raise ValueError('Only original resident OM graph instances supported')
        self.metadata = dict(original_method_sha256=ORIGINAL_SHA256,
                             change=dict(before=before,after=after),graphs=len(self.graphs),
                             candidate_body_sha256=hashlib.sha256(candidate.encode()).hexdigest())

    @contextmanager
    def bind(self, enabled=False):
        replaced=[]
        try:
            if enabled:
                for graph in self.graphs:
                    replaced.append((graph,'run_tensors' in graph.__dict__,graph.__dict__.get('run_tensors')))
                    graph.run_tensors=MethodType(self.forward,graph)
            yield
        finally:
            for graph,existed,original in reversed(replaced):
                if existed:
                    graph.run_tensors=original
                else:
                    del graph.run_tensors
