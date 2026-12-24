import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_remainder_kernel(x_ptr, out_ptr, M, N, diag, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    r = offs // N
    c = offs % N
    mask = offs < M * N
    val = tl.load(x_ptr + offs, mask=mask)
    keep = (c >= r + diag) & mask
    res = tl.where(keep, val, 0.0)
    # torch.remainder(x, d) = x - d * floor(x / d)
    q = tl.floor(res / 3.0)
    res = res - 3.0 * q
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, diagonal):
        super().__init__()
        self.diagonal = diagonal

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        total = M * N
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _triu_remainder_kernel[grid](x, out, M, N, self.diagonal, BLOCK_SIZE=BLOCK_SIZE)
        return out
