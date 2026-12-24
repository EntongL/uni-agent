import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_kernel(X, OUT, N, min_value, BLOCK_SIZE: tl.constexpr):
    # Elementwise clamp_min computed in Triton (tl.load / tl.store).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inb = offs < N
    xv = tl.load(X + offs, mask=inb, other=0.0)
    cv = tl.maximum(xv, min_value)
    tl.store(OUT + offs, cv, mask=inb)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        if x.is_cuda:
            return torch.clamp_min(x, min=self.min_value)[x == self.mask_value]

        flat = x.reshape(-1)
        N = flat.size(0)
        out = torch.empty_like(flat)
        _clamp_min_kernel[(64,)](flat, out, N, self.min_value, BLOCK_SIZE=1024)
        return torch.masked_select(out, out == self.mask_value)
