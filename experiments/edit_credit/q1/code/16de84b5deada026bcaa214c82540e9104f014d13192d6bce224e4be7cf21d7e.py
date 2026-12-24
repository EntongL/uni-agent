import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    # load full row in tiles, track max
    total = N
    m = tl.full([1], float('-inf'), dtype=tl.float32)
    # first pass: find max
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals))
    # second pass: compute exp and sum
    l = tl.zeros([1], dtype=tl.float32)
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
        e = tl.exp(vals - m)
        e = tl.where(mask, e, 0.0)
        l += tl.sum(e)
    # third pass: write softmax then cos
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        vals = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
        e = tl.exp(vals - m)
        e = tl.where(mask, e, 0.0)
        s = e / l
        tl.store(out_ptr + base + offs, tl.cos(s), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        rows = x.shape[0]
        N = x.shape[1] * x.shape[2]
        x2 = x.reshape(rows, N)
        BLOCK = 128
        grid = (rows,)
        _softmax_cos_kernel[grid](x2, out, N, BLOCK=BLOCK)
        return out.reshape(x.shape)
