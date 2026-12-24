import torch
import torch.nn as nn
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Diagnostic: return the pure-torch reference so we can see the NPU
        # golden values. Compare against my interleaved/planar Triton kernels.
        return torch.view_as_real(torch.exp(x))
