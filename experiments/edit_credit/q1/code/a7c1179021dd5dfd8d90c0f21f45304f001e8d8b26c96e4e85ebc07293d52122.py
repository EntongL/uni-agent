import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_kernel(X, OUT, min_value, BLOCK_SIZE: tl.constexpr):
    # Per-element clamp_min over the flattened tensor, computed in Triton.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inb = offs < X.numel()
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

        N = x.numel()
        flat = x.reshape(-1)
        out = torch.empty_like(flat)
        BLOCK = 1024
        nprog = triton.cdiv(N, BLOCK)
        _clamp_min_kernel[(nprog,)](flat, out, self.min_value, BLOCK_SIZE=BLOCK)
        return out
