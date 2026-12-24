import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_eq_masked_fill_kernel(X, Y, MASK_VALUE, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask)
    cx = tl.cos(x)
    eq = cx == MASK_VALUE
    out = tl.where(eq, 0.0, cx)
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        mask_value = self.mask_value
        # mask_value may be a python scalar or 0-dim; keep as scalar for tl compare
        x_orig = x
        N = x_orig.numel()
        x_flat = x_orig.contiguous().view(-1)
        y = torch.empty_like(x_flat)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _cos_eq_masked_fill_kernel[grid](x_flat, y, mask_value, N, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(x_orig.shape)
