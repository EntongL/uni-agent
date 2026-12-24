import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(X, Y, dim_size,
                         stride_outer,
                         BLOCK_SIZE: tl.constexpr):
    # One program handles one outer row of length dim_size along the reduction
    # axis.  We compute softmax over that row (subtract max for numerical
    # stability, exp, normalise) and then average the softmax probabilities,
    # storing a single scalar per outer row.
    outer = tl.program_id(0)

    base = X + outer * stride_outer
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < dim_size

    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    p = e / s

    m = tl.sum(p, axis=0) / dim_size
    tl.store(Y + outer, m)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        x = x.contiguous()
        ndim = x.dim()

        # normalise dim into a positive axis
        ax = dim % ndim

        dim_size = x.shape[ax]
        outer_size = 1
        for i in range(ax):
            outer_size *= x.shape[i]

        # contiguous stride (elements) of the outer block = product of dims after ax
        stride_outer = 1
        for i in range(ax + 1, ndim):
            stride_outer *= x.shape[i]

        out = torch.empty((outer_size,), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(dim_size)
        grid = (outer_size,)
        _softmax_mean_kernel[grid](
            x, out, dim_size,
            stride_outer,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
