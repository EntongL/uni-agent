import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diag, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    i = offs // N
    j = offs % N
    in_mask = offs < M * N
    keep = in_mask & (j - i >= diag)
    val = tl.load(x_ptr + offs, mask=keep, other=0.0)
    res = tl.where(keep, val, 0.0)
    # torch.remainder: floored remainder, r = a - floor(a / d) * d
    r = res - tl.floor(res / 3.0) * 3.0
    tl.store(out_ptr + offs, r, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return out
