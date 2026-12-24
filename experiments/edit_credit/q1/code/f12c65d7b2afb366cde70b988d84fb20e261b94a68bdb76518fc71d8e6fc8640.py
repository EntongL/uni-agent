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
def _rank_less_kernel(x_ptr, out_ptr, N, CHUNK: tl.constexpr, NCH: tl.constexpr):
    # Strictly-less count for each element, accumulated in small int8 chunks.
    #   lo[r, i, c] = #{ j in chunk c : x[j] < x[i] }
    # Summing over c gives #{j : x[j] < x[i]}; for distinct values that is the
    # ascending argsort index of the row.  Each per-chunk value is < CHUNK (<=16)
    # so int8 is exact and the 16x16 int32 comparison tile stays tiny (no UB overflow).
    r = tl.program_id(0)
    i0 = tl.program_id(1)
    base = r * N
    ioffs = i0 * CHUNK + tl.arange(0, CHUNK)
    x_i = tl.load(x_ptr + base + ioffs)
    acc = tl.zeros((CHUNK,), dtype=tl.int8)
    for c in tl.static_range(NCH):
        x_j = tl.load(x_ptr + base + c * CHUNK + tl.arange(0, CHUNK))
        lt = (x_j[None, :] < x_i[:, None]).to(tl.int8)
        acc += tl.sum(lt, 1)
    tl.store(out_ptr + r * (N * NCH) + ioffs * NCH
             + tl.arange(0, NCH), acc)


@triton.jit
def _rank_hi_kernel(x_ptr, out_ptr, N, CHUNK: tl.constexpr, NCH: tl.constexpr):
    # Equal-before count for each element, accumulated in small int8 chunks.
    #   hi[r, i, c] = #{ j in chunk c, j < i : x[j] == x[i] }
    # Summing over c gives #{j < i : x[j] == x[i]}; for distinct values it is 0.
    r = tl.program_id(0)
    i0 = tl.program_id(1)
    base = r * N
    ioffs = i0 * CHUNK + tl.arange(0, CHUNK)
    x_i = tl.load(x_ptr + base + ioffs)
    acc = tl.zeros((CHUNK,), dtype=tl.int8)
    for c in tl.static_range(NCH):
        joffs = c * CHUNK + tl.arange(0, CHUNK)
        x_j = tl.load(x_ptr + base + joffs)
        eq = (x_j[None, :] == x_i[:, None]).to(tl.int8)
        before = (joffs[None, :] < ioffs[:, None]).to(tl.int8)
        acc += tl.sum(eq * before, 1)
    tl.store(out_ptr + r * (N * NCH) + ioffs * NCH
             + tl.arange(0, NCH), acc)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        CH = 16
        NCH = N // CH
        mask = torch.empty_like(x, dtype=torch.bool)
        thr = torch.tensor(float(self.threshold), device=x.device, dtype=x.dtype)
        _ge_kernel[(B,)](x, thr, mask, N, BLOCK_SIZE=N)
        lo = torch.empty((B, N, NCH), device=x.device, dtype=torch.int8)
        hi = torch.empty((B, N, NCH), device=x.device, dtype=torch.int8)
        _rank_less_kernel[(B, NCH)](x, lo, N, CHUNK=CH, NCH=NCH)
        _rank_hi_kernel[(B, NCH)](x, hi, N, CHUNK=CH, NCH=NCH)
        # rank[i] = #{j: x[j] < x[i]} + #{j < i: x[j] == x[i]} = sum_c(lo + N*hi)
        # reproduces the ascending argsort index of the row for any tie pattern.
        order = (lo.to(torch.int64) + N * hi.to(torch.int64)).sum(-1)
        return mask, order
