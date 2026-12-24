import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cat_kernel(
    x_ptr, out_ptr,
    N,                      # size of reduction dim
    inner,                  # product of trailing dims (after reduction dim)
    BLOCK_N: tl.constexpr,
):
    # x contiguous: address = outer*(N*inner) + n*inner + inner_idx
    # out contiguous: address = outer*((N+1)*inner) + n'*inner + inner_idx
    # Each program handles one (outer, inner_idx) position.
    outer = tl.program_id(0)
    inner_idx = tl.program_id(1)

    xbase = outer * (N * inner) + inner_idx
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + xbase + offs * inner, mask=mask, other=0.0)
    m = tl.sum(vals) / N

    obase = outer * ((N + 1) * inner) + inner_idx
    tl.store(out_ptr + obase, m)
    tl.store(out_ptr + obase + (1 + offs) * inner, vals, mask=mask)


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

        out_shape = list(shape)
        out_shape[self.dim] = N + 1
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        grid = (outer, inner)
        _mean_cat_kernel[grid](
            x, out,
            N, inner,
            BLOCK_N=triton.next_power_of_2(N),
        )
        return out
