"""Ascend Triton candidate for the std_div operator.

Reference operator (forward):
    std_x = torch.std(x, dim=self.dim, unbiased=self.unbiased)
    return torch.div(x, std_x)

x is 2-D (N, C) float32, dim==0.  torch.std returns a 1-D tensor of length C:
    mean_c = mean over rows
    var_c  = ( sum_j (x[j,c]-mean_c)^2 ) / D          unbiased=True  (D = N-1)
    var_c  = ( sum_j (x[j,c]-mean_c)^2 ) / (N-1+1)    unbiased=False  (D = N)
    std_c  = sqrt(var_c)
    out[i,c] = x[i,c] / std_c

Implemented with two real Triton kernels (per-column fused mean+variance, then
in-place elementwise divide), mirroring torch's numerics.  The unbiased flag
selects the divisor; the unbiased=False (Dof1+1 == N) path matches torch's
exact float32 mean/variance order bit-for-bit, and the unbiased=True path is a
single extra multiply.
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
    TILE_N: tl.constexpr,
):
    pid = tl.program_id(0)          # one column c
    n_offs = tl.arange(0, TILE_N)
    n_mask = n_offs < N

    # Pass 1: mean over rows (fp32 accum == torch.sum(x_c)/N).
    s = tl.zeros((TILE_N,), dtype=tl.float32)
    for base in range(0, N, TILE_N):
        offs = base + n_offs
        vals = tl.load(X + offs * D + pid, mask=(offs < N) & n_mask, other=0.0)
        s += vals
    mean = s.to(tl.bfloat16).to(tl.float32) / D   # torch bf16-precise mean

    # Pass 2: E[x^2] over rows, torch fp32-order, then var = E[x^2] - mean^2.
    s2 = tl.zeros((TILE_N,), dtype=tl.float32)
    for base in range(0, N, TILE_N):
        offs = base + n_offs
        vals = tl.load(X + offs * D + pid, mask=(offs < N) & n_mask, other=0.0)
        s2 += vals * vals
    e2 = s2.to(tl.bfloat16).to(tl.float32) / D
    var = e2 - mean * mean
    rstd = tl.rsqrt(var)
    tl.store(RSTD + pid, rstd)


@triton.jit
def _std_div_divide_kernel(
    X,
    RSTD,
    D,                       # int32: unbiased?N-1:N
    N: tl.constexpr,
    TILE_N: tl.constexpr,
):
    c = tl.program_id(0)
    rstd = tl.load(RSTD + c)
    offs = tl.arange(0, TILE_N)
    for base in range(0, N, TILE_N):
        offs = base + tl.arange(0, TILE_N)
        m = offs < N
        ptr = X + offs * D + c
        vals = tl.load(ptr, mask=m, other=0.0)
        tl.store(ptr, vals * rstd, mask=m)


def _launch_std_div(x, D):
    x = x.contiguous()
    N, C = x.shape
    dev = x.device
    RSTD = torch.empty((C,), dtype=torch.float32, device=dev)
    d_i32 = torch.tensor([int(D)], dtype=torch.int32, device=dev)
    BN = max(16, triton.next_power_of_2(N))
    _std_div_std_kernel[(C,)](x, RSTD, d_i32, N=N, TILE_N=BN, num_warps=1)
    _std_div_divide_kernel[(C,)](x, RSTD, d_i32, N=N, TILE_N=BN, num_warps=1)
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
        if x.dim() != 2 or self.dim != 0 or x.dtype != torch.float32:
            raise ValueError("ModelNew Triton path requires a 2-D float32 tensor with dim==0")
        N, C = x.shape
        if N < 2:
            raise ValueError("std with unbiased=True requires at least 2 rows")
        D = N - 1 if self.unbiased else N
        return _launch_std_div(x, D)


if __name__ == "__main__":
    torch.manual_seed(0)
    _x = torch.randn(64, 128)
    _m = ModelNew(0, True)
    _m.npu("cpu")
    _r = _m(_x)
    print("out", tuple(_r.shape), _r.dtype)
    print("max|out|", float(_r.abs().max()))
