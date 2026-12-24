import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_eq_masked_fill_kernel(X, Y, mask_value, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    cx = tl.cos(x)
    eq = (cx == mask_value)
    res = tl.where(eq, 0.0, cx)
    tl.store(Y + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty_like(x)
        x3 = x.contiguous()
        N = x3.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        mv = float(self.mask_value)
        _cos_eq_masked_fill_kernel[grid](x3, out, mv, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
