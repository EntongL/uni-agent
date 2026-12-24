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
def _rank_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # per-row ascending rank: out[i] = #j ( x[j]<x[i] OR (x[j]==x[i] and j<i) ).
    # For distinct values this is exactly the ascending argsort of the row.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    xv = tl.load(x_ptr + base + offs)
    xT = tl.trans(xv)
    xeq = (xv == xT)
    lt = tl.sum(tl.where(xT < xv, 1, 0), 1)
    eq_before = tl.sum(tl.where(xeq & (offs[None, :] < offs[:, None]), 1, 0), 1)
    rank = (lt + eq_before).to(tl.int64)
    tl.store(out_ptr + base + offs, rank)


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
        order = torch.empty_like(x, dtype=torch.int64)
        _rank_kernel[(B,)](x, order, N, BLOCK_SIZE=N)
        return mask, order
