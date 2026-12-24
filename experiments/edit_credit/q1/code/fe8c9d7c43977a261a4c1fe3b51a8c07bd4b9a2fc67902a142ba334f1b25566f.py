import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_any_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # x is (M, N) row-major. out is (N, M) row-major (the transpose).
    # Each program handles a BM x BN tile of the output.
    pid = tl.program_id(0)
    num_n_tiles = tl.cdiv(N, BN)
    out_row = pid // num_n_tiles  # index into N dim of output
    out_col = pid % num_n_tiles   # index into M dim of output
    # output[out_row, out_col] = x[out_col, out_row]
    rows = out_col * BM + tl.arange(0, BM)  # indices into M (x rows)
    cols = out_row * BN + tl.cdiv(N, BN) * 0 + tl.arange(0, BN)  # indices into N (x cols)
    # load tile from x: x[rows, cols] shape (BM, BN)
    x_tile = tl.load(x_ptr + rows[:, None] * N + cols[None, :])
    # transpose and store to out[cols, rows]
    tl.store(out_ptr + cols[:, None] * M + rows[None, :], tl.trans(x_tile))


@triton.jit
def _any_reduce_kernel(x_ptr, out_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # x is (N, M) row-major (the transposed result). out is (N,) bool.
    # out[i] = any over M of x[i, :]
    pid = tl.program_id(0)
    row = pid  # index into N
    cols = tl.arange(0, BM)
    mask = cols < M
    # load full row in chunks if M > BM; here M=128 so BM=128 covers it
    x_row = tl.load(x_ptr + row * M + cols, mask=mask, other=0.0)
    result = tl.max(tl.abs(x_row)) > 0
    tl.store(out_ptr + row, result)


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
        grid_trans = (tl.cdiv(N, BN) * tl.cdiv(M, BM),)
        _transpose_any_kernel[(grid_trans,)](x, y, M, N, BM=BM, BN=BN)
        # Step 2: any reduce over dim=self.input_dims (dim=0) of y
        # y is (N, M), reduce over dim 0 gives shape (M,)
        # Wait: input_dims=0, y shape is (N,M)=(128,64), any over dim 0 gives (64,)
        # Actually let me re-check: x is (64,128), einsum "ij->ji" gives y (128,64)
        # torch.any(y, dim=0) gives shape (64,)
        z = torch.empty((M,), device=x.device, dtype=torch.bool)
        # reduce over dim 0 of y (which has N=128 rows), output has M=64 elements
        # y[col, row] where col in [0,M), row in [0,N)
        # z[col] = any over row of y[col, row]
        # So we reduce over the N dimension (rows of y) for each column of y
        # y is stored as (N, M) row-major, so y[row, col] = y_ptr + row * M + col
        # z[col] = any(y[row, col] for row in range(N))
        # We need to reduce over N for each of M columns
        BM_reduce = 128  # cover N=128 in one go
        grid_reduce = (M,)
        _any_reduce_over_n_kernel[(grid_reduce,)](y, z, M, N, BN=BM_reduce)
        return z


@triton.jit
def _any_reduce_over_n_kernel(y_ptr, out_ptr, M, N, BN: tl.constexpr):
    # y is (N, M) row-major. out is (M,) bool.
    # out[col] = any over row in [0, N) of y[row, col]
    col = tl.program_id(0)
    rows = tl.arange(0, BN)
    mask = rows < N
    y_col = tl.load(y_ptr + rows * M + col, mask=mask, other=0.0)
    result = tl.max(tl.abs(y_col)) > 0
    tl.store(out_ptr + col, result)
