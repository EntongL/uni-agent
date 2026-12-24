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
def _argsort_kernel(X, OUT, NROWS: tl.constexpr, JBLK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, NROWS)
    xi = tl.load(X + row * NROWS + i)
    rank = tl.zeros((NROWS,), dtype=tl.int32)
    for jb in tl.static_range(0, NROWS, JBLK):
        j = jb + tl.arange(0, JBLK)
        xj = tl.load(X + row * NROWS + j)
        # (i, j) tiles
        xjT = tl.broadcast_to(xj[None, :], (NROWS, JBLK))
        xiT = tl.broadcast_to(xi[:, None], (NROWS, JBLK))
        jT = tl.broadcast_to(j[None, :], (NROWS, JBLK))
        iT = tl.broadcast_to(i[:, None], (NROWS, JBLK))
        a = (xjT < xiT) | ((xjT == xiT) & (jT < iT))
        rank += tl.sum(a.to(tl.int32), 1)
    tl.store(OUT + row * NROWS + rank, i)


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
        _argsort_kernel[(x.shape[0],)](work, idx, NROWS=NROWS, JBLK=64)
        return mask, idx
