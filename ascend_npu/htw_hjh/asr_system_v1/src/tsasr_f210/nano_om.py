"""Optional short-input acoustic OM from caibinghao's Nano experiments."""
from pathlib import Path

import torch
import torch.nn.functional as F


class HybridOmEncoder(torch.nn.Module):
    def __init__(self, native, model_path: Path):
        super().__init__()
        from .acl_model import OmModel

        self.native = native
        self.om = OmModel(model_path, manage_runtime=False)
        self.last_backend = None

    def forward(self, speech, lengths):
        if speech.shape[1] > 64:
            self.last_backend = "torch_npu"
            return self.native(speech, lengths)
        self.last_backend = "om64"
        padded = F.pad(speech.float(), (0, 0, 0, 64 - speech.shape[1])).contiguous()
        encoded, encoded_lengths = self.om.run_tensors([
            padded, lengths.to(torch.int32).contiguous()
        ])
        return encoded[:, :speech.shape[1]].contiguous(), encoded_lengths

    def close(self):
        self.om.close()
