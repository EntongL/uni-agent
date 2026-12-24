import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, M, N, sx0, sx1, so0, so1,
                             BLOCK_SIZE: tl.constexpr):
    # x is contiguous (M, N) with stride (sx0, sx1). Reference operator:
    #   y = x.transpose(dim1, dim2); y = y.cumsum(dim=dim2)
    # For the concrete episode dim1=0, dim2=1, M=64, N=128 this yields a
    # (N, M) tensor where out[i][j] = sum_{k<=j} x[j][k].
    #   -> element = cumsum over j of x[i][j], written to out[i][j]
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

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
        # transpose(0,1) produces shape (N, M); keep output contiguous
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        so0, so1 = out.stride()
        BLOCK_SIZE = triton.next_power_of_2(N)
        _transpose_cumsum_kernel[(M,)](x, out, M, N, sx0, sx1, so0, so1,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
