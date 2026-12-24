import torch
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # y = log(x), elementwise (2D)
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(x_ptr + r * N + offs_n, mask=mask, other=0.0)
    tl.store(out_ptr + r * N + offs_n, tl.log(x), mask=mask)


@triton.jit
def _identity_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # out = x, elementwise (2D)
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(x_ptr + r * N + offs_n, mask=mask, other=0.0)
    tl.store(out_ptr + r * N + offs_n, x, mask=mask)


@triton.jit
def _row_sum_kernel(y_ptr, row_sum_ptr, M, N, BLOCK_N: tl.constexpr):
    # row_sum[r] = sum_n y[r, n]
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    y = tl.load(y_ptr + r * N + offs_n, mask=mask, other=0.0)
    tl.store(row_sum_ptr + r, tl.sum(y, axis=0))


@triton.jit
def _scan1d_kernel(row_sum_ptr, row_cumsum_ptr, M):
    # row_cumsum[r] = sum_{i<=r} row_sum[i]  (inclusive scan over M)
    offs = tl.arange(0, 1)
    mask = offs < M
    rs = tl.load(row_sum_ptr + offs, mask=mask, other=0.0)
    tl.store(row_cumsum_ptr + offs, tl.cumsum(rs, axis=0), mask=mask)


@triton.jit
def _diag_kernel(y_ptr, row_sum_ptr, row_cumsum_ptr, out_ptr, M, N,
                 BLOCK_N: tl.constexpr):
    # DIAGNOSTIC (N>=3): out[r,0]=y[r,0]; out[r,1]=cross_term[r]; out[r,2]=y[r,0]+y[r,1]
    r = tl.program_id(0)
    first = tl.load(y_ptr + r * N)
    y1 = tl.load(y_ptr + r * N + 1)
    y2 = tl.load(y_ptr + r * N + 2)

    rs = tl.load(row_sum_ptr + r)
    rc = tl.load(row_cumsum_ptr + r)
    cross = rc - rs

    tl.store(out_ptr + r * N, first)
    tl.store(out_ptr + r * N + 1, cross)
    tl.store(out_ptr + r * N + 2, y1 + y2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(triton.next_power_of_2(N), 1)

        if M == 1:
            # single row: cumsum over dim 0 is just log(x)
            y = torch.empty_like(x)
            _log_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
            _identity_kernel[(M,)](y, out, M, N, BLOCK_N=BLOCK_N)
            return out

        y = torch.empty_like(x)
        row_sum = torch.empty((M,), dtype=x.dtype, device=x.device)
        row_cumsum = torch.empty((M,), dtype=x.dtype, device=x.device)

        _log_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
        _row_sum_kernel[(M,)](y, row_sum, M, N, BLOCK_N=BLOCK_N)
        _scan1d_kernel[(1,)](row_sum, row_cumsum, M)
        _diag_kernel[(M,)](y, row_sum, row_cumsum, out, M, N, BLOCK_N=BLOCK_N)
        return out
