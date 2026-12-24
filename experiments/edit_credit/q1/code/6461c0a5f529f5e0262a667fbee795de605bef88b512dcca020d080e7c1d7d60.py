import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_softmax_kernel(X, Out, N, exponent, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK
    offs = cols + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    if exponent == 2:
        p = x * x
    else:
        p = tl.math.powr(x, exponent)
    y = tl.exp(p)
    tl.store(Out + row * N + offs, y, mask=mask)


@triton.jit
def _row_sum_kernel(X, Sum, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    total = tl.zeros((), dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        total += tl.sum(tl.load(X + row * N + offs, mask=mask, other=0.0))
    tl.store(Sum + row, total)


@triton.jit
def _divide_kernel(X, Sum, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK
    offs = cols + tl.arange(0, BLOCK)
    mask = offs < N
    s = tl.load(Sum + row)
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    tl.store(Out + row * N + offs, x / s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, exponent):
        super().__init__()
        self.dim = dim
        self.exponent = exponent

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK = 128
        num_col_blocks = (cols + BLOCK - 1) // BLOCK
        tmp = torch.empty_like(x)
        sums = torch.empty(rows, device=x.device, dtype=x.dtype)
        _pow_softmax_kernel[(rows, num_col_blocks)](
            x, tmp, cols, self.exponent, BLOCK=BLOCK)
        _row_sum_kernel[(rows,)](tmp, sums, cols, BLOCK=BLOCK)
        _divide_kernel[(rows, num_col_blocks)](tmp, sums, out, cols, BLOCK=BLOCK)
        return out
