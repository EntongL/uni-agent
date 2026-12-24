import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_sin_dim0_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * TILE_N
    cols = base + tl.arange(0, TILE_N)
    rows = tl.arange(0, TILE_M)
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    ptrs = x_ptr + rows[:, None] * N + cols[None, :]

    a = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    m = tl.sum(a, 0) / M

    # second load phase -> tensor subtract / tensor mean-of-squares only
    b = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    dc = (b - m) * (b - m)
    ms = tl.sum(dc, 0) / M
    var = ms - m * m
    std = tl.sqrt(var)
    tl.store(out_ptr + cols, tl.sin(std), mask=(cols < N))


@triton.jit
def _std_sin_dim1_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * TILE_M
    rows = base + tl.arange(0, TILE_M)
    cols = tl.arange(0, TILE_N)
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    ptrs = x_ptr + rows[:, None] * N + cols[None, :]

    a = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    m = tl.sum(a, 1) / N

    b = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
    dc = (b - m[:, None]) * (b - m[:, None])
    ms = tl.sum(dc, 1) / N
    var = ms - m * m
    std = tl.sqrt(var)
    tl.store(out_ptr + rows, tl.sin(std), mask=(rows < M))


def _pick_block(size, cap=256):
    b = 1
    while b < cap and b * 2 <= size:
        b *= 2
    return b


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        if self.dim == 0:
            Nout = N
            grid = (triton.cdiv(N, 64),)
            tnm = _pick_block(M)
            tnn = 64
            fn = _std_sin_dim0_kernel
        else:
            Nout = M
            grid = (triton.cdiv(M, 64),)
            tnm = 64
            tnn = _pick_block(N)
            fn = _std_sin_dim1_kernel
        out = torch.empty(Nout, dtype=x.dtype, device=x.device)
        fn[(grid,)](x, out, M, N, TILE_M=tnm, TILE_N=tnn)
        return out
