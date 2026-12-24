import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator: softmax(x, dim) followed by mean(x, dim) with dim == self.dim.
#
# mean(x, dim) reduces only the `dim` axis, so the output keeps every other
# axis and holds one value per independent row along `dim`.  Each row is
# handled by its own program (per-row grid, bounded for large inputs): the
# kernel reads the full row with tl.load, computes that row's softmax and its
# mean (sum of the softmax over the reduced axis, divided by N), and writes
# the per-row result back with tl.store.  For very long rows a tile loop keeps
# the per-program footprint bounded.
# ---------------------------------------------------------------------------


@triton.jit
def _smm_row_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    val = s / N
    tl.store(OUT + row, val)


@triton.jit
def _smm_row_tile_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    base = X + row * N
    m = tl.full((), float('-inf'), dtype=tl.float32)
    s = tl.zeros((), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        o = start + offs
        mask = o < N
        x = tl.load(base + o, mask=mask, other=float('-inf'))
        cm = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - cm) + tl.sum(tl.exp(x - cm), axis=0)
        m = cm
    val = s / N
    tl.store(OUT + row, val)


@triton.jit
def _smm_scalar_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    val = tl.sum(e, axis=0) / N
    tl.store(OUT, val)


def _softmax_mean(x, dim):
    nd = x.dim()
    if nd == 0:
        return torch.empty_like(x)
    if nd == 1:
        N = x.shape[dim]
        out = torch.empty((), device=x.device, dtype=x.dtype)
        if N <= 1:
            _smm_scalar_kernel[(1,)](x, out, N, BLOCK_N=1)
        else:
            BLOCK_N = max(16, triton.next_power_of_2(N))
            _smm_scalar_kernel[(1,)](x, out, N, BLOCK_N=BLOCK_N)
        return out

    rows = 1
    for i in range(nd):
        if i != dim:
            rows *= x.shape[i]
    N = x.shape[dim]
    x = x.reshape(rows, N)
    out = torch.empty(rows, device=x.device, dtype=x.dtype)
    if N <= 1:
        _smm_scalar_kernel[(1,)](x, out, N, BLOCK_N=1)
    elif N <= 8192:
        BLOCK_N = max(16, triton.next_power_of_2(N))
        _smm_row_kernel[(rows,)](x, out, N, BLOCK_N=BLOCK_N)
    else:
        _smm_row_tile_kernel[(rows,)](x, out, N, BLOCK_N=1024)
    return out.reshape(*x.shape[:dim], *x.shape[dim + 1:])


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return _softmax_mean(x, self.dim)
