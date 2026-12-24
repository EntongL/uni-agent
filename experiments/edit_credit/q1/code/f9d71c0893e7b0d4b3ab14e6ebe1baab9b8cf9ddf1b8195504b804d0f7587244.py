import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_kernel(X, OUT, THRESH, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    m = x >= THRESH
    tl.store(OUT + offs, m)


@triton.jit
def _argsort_kernel(X, OUT, NROWS: tl.constexpr, IB: tl.constexpr, JB: tl.constexpr):
    row = tl.program_id(0)
    base = row * NROWS
    for ib in tl.static_range(0, NROWS, IB):
        i = ib + tl.arange(0, IB)
        xi = tl.load(X + base + i)
        rank = tl.zeros((IB,), dtype=tl.int32)
        for jb in tl.static_range(0, NROWS, JB):
            j = jb + tl.arange(0, JB)
            xj = tl.load(X + base + j)
            xjT = tl.broadcast_to(xj[None, :], (IB, JB))
            xiT = tl.broadcast_to(xi[:, None], (IB, JB))
            jT = tl.broadcast_to(j[None, :], (IB, JB))
            iT = tl.broadcast_to(i[:, None], (IB, JB))
            a = (xjT < xiT) | ((xjT == xiT) & (jT < iT))
            rank += tl.sum(a.to(tl.int32), 1)
        tl.store(OUT + base + rank, i)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        N = x.numel()
        mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        _mask_kernel[(triton.cdiv(N, 128),)](x, mask, self.threshold, N, BLOCK_SIZE=128)
        work = x.contiguous()
        idx = torch.empty_like(x)
        NROWS = x.shape[1]
        _argsort_kernel[(x.shape[0],)](work, idx, NROWS=NROWS, IB=64, JB=64)
        return mask, idx
