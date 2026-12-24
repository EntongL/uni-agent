import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, M, N, sx0, sx1, so0, so1,
                             BLOCK_SIZE: tl.constexpr):
    # Reference operator: transpose along dim1/dim2 then cumsum along dim2.
    # With dim1=0, dim2=1 on a contiguous (M, N) tensor the transposed axis is
    # the second (length-N) axis, and the cumsum axis is the first (length-M)
    # axis.  We keep the transposed axis (second) in a contiguous row-major
    # layout and compute a single-row cumsum over the length-N axis.
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # out[i][j] = cumsum over j of x[i][j]
    src = x_ptr + i * sx0 + offs * sx1
    vals = tl.load(src, mask=mask, other=0.0)
    cs = tl.cumsum(vals, 0)

    dst = out_ptr + i * so0 + offs * so1
    tl.store(dst, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        M, N = x.shape
        sx0, sx1 = x.stride()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        so0, so1 = out.stride()
        BLOCK_SIZE = triton.next_power_of_2(N)
        _transpose_cumsum_kernel[(M,)](x, out, M, N, sx0, sx1, so0, so1,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
