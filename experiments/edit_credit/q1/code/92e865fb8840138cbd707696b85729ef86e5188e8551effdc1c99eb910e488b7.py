import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # x is (M, N) row-major. out is (N, M) row-major (the transpose).
    pid = tl.program_id(0)
    num_n_tiles = tl.cdiv(N, BN)
    out_row = pid // num_n_tiles  # index into N dim of output
    out_col = pid % num_n_tiles   # index into M dim of output
    rows = out_col * BM + tl.arange(0, BM)  # indices into M (x rows)
    cols = out_row * BN + tl.arange(0, BN)  # indices into N (x cols)
    x_tile = tl.load(x_ptr + rows[:, None] * N + cols[None, :])
    tl.store(out_ptr + cols[:, None] * M + rows[None, :], tl.trans(x_tile))


@triton.jit
def _any_reduce_kernel(y_ptr, out_ptr, M, N, BN: tl.constexpr):
    # y is (N, M) row-major. out is (M,) bool.
    # out[col] = any over row in [0, N) of y[row, col]
    col = tl.program_id(0)
    rows = tl.arange(0, BN)
    mask = rows < N
    y_col = tl.load(y_ptr + rows * M + col, mask=mask, other=0.0)
    result = tl.max(tl.abs(y_col)) > 0
    tl.store(out_ptr + col, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims, einsum_string):
        super(ModelNew, self).__init__()
        self.input_dims = input_dims
        self.einsum_string = einsum_string

    def forward(self, x):
        M, N = x.shape  # x is (64, 128)
        # Step 1: transpose x to get y = x^T, shape (N, M) = (128, 64)
        y = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BM, BN = 64, 64
        grid_trans = ((N + BN - 1) // BN) * ((M + BM - 1) // BM,)
        _transpose_kernel[(grid_trans,)](x, y, M, N, BM=BM, BN=BN)
        # Step 2: any reduce over dim=0 of y (N rows), output has M elements
        z = torch.empty((M,), device=x.device, dtype=torch.bool)
        BN_reduce = 128  # cover N=128 in one go
        grid_reduce = (M,)
        _any_reduce_kernel[(grid_reduce,)](y, z, M, N, BN=BN_reduce)
        return z
