import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_fused(x_ptr, y_ptr,
                       d0, d1, d2,
                       dim_size,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # Decompose the linear row index back into (r0, r1, r2).
    r2 = row % d2
    row1 = row // d2
    r1 = row1 % d1
    r0 = row1 // d1

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim_size

    # Offset into x for element (r0, r1, r2, k) with k the softmax index.
    if dim_size == 1:
        base = r0 * d0 + r1 * d1 + r2 * d2
        xoff = base + offs
    elif dim_size == d1:
        base = r0 * d0 + r2 * d2
        xoff = base + offs * d1
    else:  # dim_size == d2
        base = r0 * d0 + r1 * d1 + r2 * d2
        xoff = base + offs

    x = tl.load(x_ptr + xoff, mask=mask, other=float("-inf"))

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    y = tl.cos(p)
    tl.store(y_ptr + xoff, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        d0, d1, d2 = x.shape
        dim_size = x.shape[self.dim]
        rows = x.numel() // dim_size
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(dim_size)
        _softmax_cos_fused[(rows,)](x, y, d0, d1, d2, dim_size,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return y
