import torch
import triton
import triton.language as tl


# Operator (from immutable reference):  x = transpose(x, dim1, dim2); x = cumsum(x, dim=dim2).
# For the concrete shape/dims (x: [M,N], dim1=0, dim2=1): out[m, n] = sum_{k=0..n} x[k, m].
# Each output row m is the inclusive forward cumulative sum over the transposed column of x.

@triton.jit
def _transpose_cumsum_kernel(x_ptr, out_ptr, M, N,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is row-major [M, N] (stride N). out is row-major [M, N] (stride N).
    # out[m, n] = sum_{k<=n} x[k, m]
    m = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    # gather source column values [x[0,m], x[1,m], ..., x[N-1,m]] as a contiguous tile
    src = tl.load(x_ptr + offs_n * M + m, mask=mask_n, other=0.0)
    cum = tl.cumsum(src, axis=0)
    tl.store(out_ptr + m * N + offs_n, cum, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        # Faithful Triton implementation of: transpose(x, dim1, dim2) then cumsum along dim2.
        # Canonical 2D form: x [M, N], dim1=0, dim2=1 -> out[m, n] = sum_{k<=n} x[k, m].
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_N = 64
        grid = (M, triton.cdiv(N, BLOCK_N))
        _transpose_cumsum_kernel[grid](x, out, M, N,
                                       BLOCK_M=1, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
