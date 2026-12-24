import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _clamp_min_kernel(x_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.minimum(v, 0.5)
    tl.store(out_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        # Bilinear resize (align_corners=False) -- the gather/interpolation step.
        interp = F.interpolate(x, size=self.size)
        # Elementwise clamp to 0.5 -- the operator, kept in Triton.
        out = torch.empty_like(interp)
        n_elem = interp.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _clamp_min_kernel[grid](interp, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
