import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_row_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # One program per output row m (m indexes the transposed dim = x row index).
    # out[m, n] = sum_{k=0..n} x[k, m]
    m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    # gather contiguous output row [x[0,m], x[1,m], ..., x[N-1,m]]
    row = tl.load(x_ptr + offs_n * M + m, mask=mask_n, other=0.0)
    cum = tl.cumsum(row, axis=0)

    tl.store(out_ptr + m * N + offs_n, cum, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[self.dim2]  # number of source columns = cumsum length
        M = x.shape[self.dim1]  # number of source rows
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _transpose_cumsum_row_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
