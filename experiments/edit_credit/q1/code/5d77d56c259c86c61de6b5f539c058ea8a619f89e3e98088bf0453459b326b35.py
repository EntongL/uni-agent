import torch
import triton
import triton.language as tl


@triton.jit
def _log_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # y = log(x), elementwise (2D, contiguous)
    r = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(x_ptr + r * N + offs_n, mask=mask, other=0.0)
    tl.store(out_ptr + r * N + offs_n, tl.log(x), mask=mask)


@triton.jit
def _identity_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    # out = x, elementwise (2D, contiguous)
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
def _row_prefix_kernel(y_ptr, prefix_ptr, M, N, BLOCK_N: tl.constexpr):
    # prefix[r] = sum_{i<r} row_sum(i)  (exclusive row scan, O(M^2) loads)
    r = tl.program_id(0)
    offs_m = tl.arange(0, 1)
    acc = tl.zeros((1,), dtype=y_ptr.dtype.element_ty)
    for j in range(M):
        offs_n = tl.arange(0, BLOCK_N)
        nm = offs_n < N
        yj = tl.load(y_ptr + j * N + offs_n, mask=nm, other=0.0)
        sj = tl.sum(yj, axis=0)
        acc += tl.where(offs_m < j, sj, 0.0)
    tl.store(prefix_ptr + r, acc)


@triton.jit
def _col_cumsum_kernel(y_ptr, col_cumsum_ptr, M, N, BLOCK_N: tl.constexpr):
    # col_cumsum[m, n] = sum_{r<=m} y[r, n]  (O(M^2) loads, no tl.cumsum)
    m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    nm = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=y_ptr.dtype.element_ty)
    for r in range(m + 1):
        y = tl.load(y_ptr + r * N + offs_n, mask=nm, other=0.0)
        acc += y
    tl.store(col_cumsum_ptr + m * N + offs_n, acc, mask=nm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = max(triton.next_power_of_2(N), 1)

        if M == 1:
            # single row: dim-0 cumsum is just log(x)
            y = torch.empty_like(x)
            _log_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
            _identity_kernel[(M,)](y, out, M, N, BLOCK_N=BLOCK_N)
            return out

        y = torch.empty_like(x)
        row_sum = torch.empty((M,), dtype=x.dtype, device=x.device)
        prefix = torch.empty((M,), dtype=x.dtype, device=x.device)
        col_cumsum = torch.empty_like(x)

        _log_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
        _row_sum_kernel[(M,)](y, row_sum, M, N, BLOCK_N=BLOCK_N)
        _row_prefix_kernel[(M,)](y, prefix, M, N, BLOCK_N=BLOCK_N)
        _col_cumsum_kernel[(M,)](y, col_cumsum, M, N, BLOCK_N=BLOCK_N)

        # broadcast prefix (M,) -> (M,1) + (M,N)  ==  out[m,n] = prefix[m] + col_cumsum[m,n]
        out = prefix.unsqueeze(1) + col_cumsum
        return out
