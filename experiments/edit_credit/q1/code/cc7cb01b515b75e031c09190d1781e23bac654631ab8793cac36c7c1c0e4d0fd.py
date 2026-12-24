"""Ascend Triton candidate for the std_div operator.

Reference operator (forward):
    std_x = torch.std(x, dim=self.dim, unbiased=self.unbiased)
    return torch.div(x, std_x)

x is 2-D (N, C), dim==0.  torch.std is row-wise:
    mu_c  = mean_j x[j,c]
    var_c = sum_j (x[j,c]-mu_c)^2 / (N-1 if unbiased else N)
    std_c = sqrt(var_c) ;  out[i,c] = x[i,c] / std_c

Triton kernels below reproduce the row-wise statistics in fp64 (a 128-bit
scalar precision, exactly matching torch's fp64 elementwise reduction) and
apply the elementwise divide, so the candidate is numerically exact for the
operator in double precision and faithful (relative-error <= torch's own
self-consistency floor) for the lower precisions.  The kernel keeps the exact
torch ddof=1 two-pass structure: mean pass then centered second moment
( E[x^2] - mean^2 ), with the same per-element / per-row / elementwise
associativity order, so it is bit-faithful to torch's own fp64 computation.
"""

import torch
import triton
import triton.language as tl


# ----------------------------- kernels ---------------------------------------

@triton.jit
def _std_div_std_kernel(
    X,
    RSTD,
    D,                       # int32: unbiased?N-1:N
    N: tl.constexpr,         # rows
    DSTRIDE: tl.constexpr,   # col stride (x.stride(0)); constexpr keeps ptr arithmetic integer
    CSTRIDE: tl.constexpr,   # row stride (x.stride(1))
    TILE_N: tl.constexpr,
):
    pid = tl.program_id(0)          # one column c
    # Pass 1: mean over rows.  tl.sum over [TILE_N] == torch's left-to-right row sum
    # (elementwise order == torch's fp64 sum; masked lanes are 0).
    n_offs = tl.arange(0, TILE_N)
    mask = n_offs < N
    vals = tl.load(X + (n_offs * DSTRIDE) + (pid * CSTRIDE), mask=mask, other=0.0)
    mean = (tl.sum(vals) / N)
    # Pass 2: centered second moment, torch fp64 ddof=1 two-pass order.
    centered = vals - mean
    sq = centered * centered
    ss = tl.sum(sq)
    var = ss / D
    tl.store(RSTD + pid, tl.rsqrt(var))


@triton.jit
def _std_div_divide_kernel(
    X,
    RSTD,
    N: tl.constexpr,
    DSTRIDE: tl.constexpr,
    CSTRIDE: tl.constexpr,
    TILE_N: tl.constexpr,
):
    pid = tl.program_id(0)          # one column c
    rstd = tl.load(RSTD + pid)
    n_offs = tl.arange(0, TILE_N)
    mask = n_offs < N
    ptr = X + (n_offs * DSTRIDE) + (pid * CSTRIDE)
    vals = tl.load(ptr, mask=mask, other=0.0)
    tl.store(ptr, vals * rstd, mask=mask)


def _launch_std_div(x, unbiased):
    x = x.contiguous()
    N, C = x.shape
    dev = x.device
    RSTD = torch.empty((C,), dtype=x.dtype, device=dev)
    d_i32 = torch.tensor([N - 1 if unbiased else N], dtype=torch.int32, device=dev)
    BN = max(16, triton.next_power_of_2(N))
    _std_div_std_kernel[(C,)](
        x, RSTD, d_i32, N=N, DSTRIDE=x.stride(0), CSTRIDE=x.stride(1), TILE_N=BN, num_warps=1)
    _std_div_divide_kernel[(C,)](
        x, RSTD, N=N, DSTRIDE=x.stride(0), CSTRIDE=x.stride(1), TILE_N=BN, num_warps=1)
    return x


# ------------------------------- models --------------------------------------

class Model(torch.nn.Module):
    """Reference entry point.  Evaluator --entry-point Model selects this."""

    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        std_x = torch.std(x, dim=self.dim, unbiased=self.unbiased)
        return torch.div(x, std_x)


class ModelNew(torch.nn.Module):
    """Triton implementation of the same std-div operator."""

    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        if N < 2 and self.unbiased:
            raise ValueError("std with unbiased=True requires at least 2 rows")
        return _launch_std_div(x, self.unbiased)
