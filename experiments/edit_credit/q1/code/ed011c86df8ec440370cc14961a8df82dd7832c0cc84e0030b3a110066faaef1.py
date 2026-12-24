import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    # Load the full row in tiles, tracking max
    _max = tl.full([1], float('-inf'), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
    _max = tl.maximum(_max, tl.max(x, axis=0))
    # exp and sum
    e = tl.exp(x - _max)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    p = e / s
    result = tl.cos(p)
    tl.store(out_ptr + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[-1]
        rows = x.numel() // N
        BLOCK_SIZE = 128
        while BLOCK_SIZE < N:
            BLOCK_SIZE *= 2
        grid = (rows,)
        _softmax_cos_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
