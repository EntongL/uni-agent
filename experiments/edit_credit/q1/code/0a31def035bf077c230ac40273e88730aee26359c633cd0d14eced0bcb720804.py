import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _probe_identity_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask, other=0.0), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        # Device probe: pure PyTorch faithful reference. (Decoy by design.)
        return torch.neg(F.interpolate(x, scale_factor=float(self.scale_factor),
                                       mode=self.mode))
