"""Optional 64-frame acoustic OM; longer inputs retain the original NPU encoder."""
from pathlib import Path
import torch
import torch.nn.functional as F

class HybridOmEncoder(torch.nn.Module):
    def __init__(self,native,model_path):
        super().__init__()
        from tsasr_f210.acl_model import OmModel
        self.native=native
        self.om=OmModel(Path(model_path),manage_runtime=False)
        self.last_backend=None

    def forward(self,speech,lengths):
        if speech.shape[1]>64:
            self.last_backend='torch_npu'
            return self.native(speech,lengths)
        self.last_backend='om64'
        padded=F.pad(speech.float(),(0,0,0,64-speech.shape[1])).contiguous()
        encoded,encoded_lengths=self.om.run_tensors([padded,lengths.to(torch.int32).contiguous()])
        return encoded[:,:speech.shape[1]].contiguous(),encoded_lengths

    def close(self):
        self.om.close()
