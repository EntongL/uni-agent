import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_prod_128(x1_ptr, x2_ptr, out_ptr, N):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, 128)
    mask = offs < N
    d = tl.load(x1_ptr + base + offs, mask=mask, other=0.0) - \
        tl.load(x2_ptr + base + offs, mask=mask, other=0.0)
    vals = tl.where(mask, d, 1.0)
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    has_zero = tl.sum(tl.where(mask & (d == 0.0), 1, 0), axis=0)
    out = tl.where(has_zero > 0, 0.0, vals)
    tl.store(out_ptr + row, out)


@triton.jit
def _row_prod_1024(x1_ptr, x2_ptr, out_ptr, N):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, 1024)
    mask = offs < N
    d = tl.load(x1_ptr + base + offs, mask=mask, other=0.0) - \
        tl.load(x2_ptr + base + offs, mask=mask, other=0.0)
    vals = tl.where(mask, d, 1.0)
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    a, b = tl.split(vals); vals = a * b
    has_zero = tl.sum(tl.where(mask & (d == 0.0), 1, 0), axis=0)
    out = tl.where(has_zero > 0, 0.0, vals)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        M, N = x1.shape
        out = torch.empty((M,), device=x1.device, dtype=x1.dtype)
        if N <= 128:
            _row_prod_128[(M,)](x1, x2, out, N)
        else:
            _row_prod_1024[(M,)](x1, x2, out, N)
        return out
