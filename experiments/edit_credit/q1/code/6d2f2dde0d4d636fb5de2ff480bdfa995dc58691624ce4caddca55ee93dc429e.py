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
    # Each program handles one softmax vector: `dim_size` contiguous
    # elements at offset row * dim_size.
    base = row * dim_size

    # Map the outer index `row` to a linear offset using the strides of
    # the three dimensions with the softmax dim removed.  For a contiguous
    # (d0, d1, d2) tensor the three candidate (stride, extent) pairs are:
    #   dim0 removed -> (d1 * d2, d0)
    #   dim1 removed -> (d2,     d0 * d1)
    #   dim2 removed -> (1,      d0 * d1)
    if dim_size == d0:
        stride1 = d1 * d2
        extent1 = d0
        stride2 = 1
        extent2 = d1 * d2
    elif dim_size == d1:
        stride1 = d2
        extent1 = d0
        stride2 = d0 * d2
        extent2 = d1
    else:
        stride1 = 1
        extent1 = d0
        stride2 = d1
        extent2 = d1 * d2

    o2 = row % extent2
    o1 = row // extent2
    c1 = o1 % extent1
    c2 = o1 // extent1
    offset = base + c1 * stride1 + c2 * stride2

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim_size

    x = tl.load(x_ptr + offset + offs, mask=mask, other=float("-inf"))

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    y = tl.cos(p)
    tl.store(y_ptr + offset + offs, y, mask=mask)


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
