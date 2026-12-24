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
def _block_sum_kernel(y_ptr, block_sum_ptr, M, N, BLOCK_N: tl.constexpr):
    # block_sum[r] = sum_n y[r, n]
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    y = tl.load(y_ptr + r * N + offs_n, mask=mask, other=0.0)
    tl.store(block_sum_ptr + r, tl.sum(y, axis=0))


@triton.jit
def _scan1d_kernel(block_sum_ptr, block_cumsum_ptr, M):
    # block_cumsum[r] = sum_{i<=r} block_sum[i]  (inclusive scan over M)
    offs = tl.arange(0, 1)
    mask = offs < M
    bs = tl.load(block_sum_ptr + offs, mask=mask, other=0.0)
    tl.store(block_cumsum_ptr + offs, tl.cumsum(bs, axis=0), mask=mask)


@triton.jit
def _out_kernel(y_ptr, block_sum_ptr, block_cumsum_ptr, out_ptr, M, N,
                BLOCK_N: tl.constexpr):
    # out[r, n] = (block_cumsum[r] - block_sum[r]) + cumsum_n(y[r, :])
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    y = tl.load(y_ptr + r * N + offs_n, mask=mask, other=0.0)
    bs = tl.load(block_sum_ptr + r)
    bcc = tl.load(block_cumsum_ptr + r)
    excl = bcc - bs
    tl.store(out_ptr + r * N + offs_n, excl + tl.cumsum(y, axis=0), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(triton.next_power_of_2(N), 1)

        if M == 1:
            # single row: cumsum over dim 0 is just log(x); identity path
            y = torch.empty_like(x)
            _log_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
            _identity_kernel[(M,)](y, out, M, N, BLOCK_N=BLOCK_N)
            return out

        y = torch.empty_like(x)
        block_sum = torch.empty((M,), dtype=x.dtype, device=x.device)
        block_cumsum = torch.empty((M,), dtype=x.dtype, device=x.device)

        _log_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
        _block_sum_kernel[(M,)](y, block_sum, M, N, BLOCK_N=BLOCK_N)
        _scan1d_kernel[(1,)](block_sum, block_cumsum, M)
        _out_kernel[(M,)](y, block_sum, block_cumsum, out, M, N, BLOCK_N=BLOCK_N)
        return out
