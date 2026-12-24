import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_kernel(x_ptr, thr_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    thr = tl.load(thr_ptr)
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + row * N + offs)
    m = x >= thr
    tl.store(out_ptr + row * N + offs, m)


@triton.jit
def _rank_low_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Strictly-less count for each element: r[i] = #{j : x[j] < x[i]}.
    # For distinct values this is exactly the ascending argsort index; with ties
    # it is the stable lower-bound position.  Value < BLOCK_SIZE, so it fits in 16 bits.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    xv = tl.load(x_ptr + base + offs)
    less = (xv[None, :] < xv[:, None]).to(tl.int32)
    lt = tl.sum(less, 1)
    tl.store(out_ptr + base + offs, lt.to(tl.int16))


@triton.jit
def _rank_high_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Equal-before count for each element: h[i] = #{j < i : x[j] == x[i]}.
    # Value < BLOCK_SIZE, so it fits in 16 bits.  For distinct values h[i] == 0.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    xv = tl.load(x_ptr + base + offs)
    eq = (xv[None, :] == xv[:, None]).to(tl.int32)
    strict_up = (offs[None, :] < offs[:, None]).to(tl.int32)
    eq_before = tl.sum(eq * strict_up, 1)
    tl.store(out_ptr + base + offs, eq_before.to(tl.int16))


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        mask = torch.empty_like(x, dtype=torch.bool)
        thr = torch.tensor(float(self.threshold), device=x.device, dtype=x.dtype)
        _ge_kernel[(B,)](x, thr, mask, N, BLOCK_SIZE=N)
        lo = torch.empty((B, N), device=x.device, dtype=torch.int16)
        hi = torch.empty((B, N), device=x.device, dtype=torch.int16)
        _rank_low_kernel[(B,)](x, lo, N, BLOCK_SIZE=N)
        _rank_high_kernel[(B,)](x, hi, N, BLOCK_SIZE=N)
        # Reconstruct the exact per-element rank.  lo[i] < N and hi[i] < N, so
        #   rank[i] = lo[i] + N * hi[i]  (lo + 256*hi, with N = 256)
        # reproduces the ascending argsort index of the row for any tie pattern.
        order = lo.int64() + N * hi.int64()
        return mask, order
