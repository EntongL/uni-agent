import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cat_kernel(
    x_ptr, out_ptr,
    N,                      # size of reduction dim
    outer,                  # number of elements before reduction dim (product of leading dims)
    inner,                  # number of elements after reduction dim (product of trailing dims)
    x_outer_stride,         # stride of x along the "outer" index
    x_inner_stride,         # stride of x along the "inner" index
    out_outer_stride,       # stride of out along the "outer" index
    out_inner_stride,       # stride of out along the "inner" index
    BLOCK_N: tl.constexpr,
):
    # Each program handles one (outer, inner) position.
    # x layout:  x[outer, n, inner] with x[outer] at outer*x_outer_stride,
    #            n at n*1 (reduction dim is contiguous), inner at inner*x_inner_stride.
    # out layout: out[outer, n', inner] where n' in [0, N], size N+1 along reduction dim.
    #   out[outer, 0, inner] = mean over n of x[outer, n, inner]
    #   out[outer, n+1, inner] = x[outer, n, inner]
    outer = tl.program_id(0)
    inner = tl.program_id(1)

    base = outer * x_outer_stride + inner * x_inner_stride
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    m = tl.sum(vals) / N

    obase = outer * out_outer_stride + inner * out_inner_stride
    tl.store(out_ptr + obase, m)
    tl.store(out_ptr + obase + 1 + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        N = shape[self.dim]
        outer = 1
        for i in range(self.dim):
            outer *= shape[i]
        inner = 1
        for i in range(self.dim + 1, len(shape)):
            inner *= shape[i]

        # x strides (contiguous): reduction dim stride = inner
        x_outer_stride = N * inner
        x_inner_stride = 1

        # out shape: same as x but reduction dim is N+1
        out_shape = list(shape)
        out_shape[self.dim] = N + 1
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        # out strides (contiguous): reduction dim stride = inner
        out_outer_stride = (N + 1) * inner
        out_inner_stride = 1

        grid = (outer, inner)
        _mean_cat_kernel[grid](
            x, out,
            N, outer, inner,
            x_outer_stride, x_inner_stride,
            out_outer_stride, out_inner_stride,
            BLOCK_N=triton.next_power_of_2(N),
        )
        return out
