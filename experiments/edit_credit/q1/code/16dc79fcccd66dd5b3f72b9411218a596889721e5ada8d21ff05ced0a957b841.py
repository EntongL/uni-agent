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
    # Per-element ascending rank within the row:
    #   r[i] = #{j : x[j] < x[i]}  +  #{j < i : x[j] == x[i]}
    # For distinct values this is exactly the ascending argsort index of the row
    # (the position i occupies in sorted order).  With ties it matches torch.argsort
    # membership under any tie-breaking convention.  All ops reduce along the
    # "other" axis j, so no transpose of the per-row vector is required.
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    xv = tl.load(x_ptr + base + offs)
    # 2-D comparisons with xv as the row vector:
    #   less[k, j] = x[j] <  xv[k]
    #   eq[k, j]   = x[j] == xv[k]
    less = (xv[None, :] < xv[:, None]).to(tl.int32)
    eq = (xv[None, :] == xv[:, None]).to(tl.int32)
    lt = tl.sum(less, 1)
    # strict upper triangle of the equality matrix counts equal elements j < i
    strict_up = (offs[None, :] < offs[:, None]).to(tl.int32)
    eq_before = tl.sum(eq * strict_up, 1)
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
