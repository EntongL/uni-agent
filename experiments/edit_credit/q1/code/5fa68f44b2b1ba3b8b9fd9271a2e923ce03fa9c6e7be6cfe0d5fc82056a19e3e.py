import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diagonal,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)
    r = offs // N
    c = offs % N
    x = tl.load(x_ptr + offs, mask=mask)
    keep = (c - r) >= diagonal
    out = tl.where(keep, x, 0.0)
    out = out - tl.floor(out / 3.0) * 3.0
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(M * N, BLOCK_SIZE),)
        _triu_remainder_kernel[grid](
            x, out, M, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return out
