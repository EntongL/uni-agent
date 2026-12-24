import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_col_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    # Reference operator: out = cumsum(cos(x), dim=0) on a [M, N] tensor.
    # For a [M, 1] tensor each column j holds M contiguous rows; one program
    # owns column j, loads cos(x[i, j]) for i in [0, M) and emits the inclusive
    # cumulative sum along the row axis via tl.cumsum.
    j = tl.program_id(0)
    offs_i = tl.arange(0, BLOCK_SIZE)
    mask = offs_i < M
    x_ptrs = X + offs_i * N + j
    vals = tl.load(x_ptrs, mask=mask, other=0.0)
    vals = tl.cos(vals)
    cs = tl.cumsum(vals, axis=0)
    out_ptrs = Out + offs_i * N + j
    tl.store(out_ptrs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _cos_cumsum_col_kernel[(N,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
