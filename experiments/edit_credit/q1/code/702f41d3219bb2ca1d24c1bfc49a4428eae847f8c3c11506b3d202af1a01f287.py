import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, MASK, OUT, THRESH, NROWS: tl.constexpr,
                  IB: tl.constexpr, JB: tl.constexpr):
    row = tl.program_id(0)
    base = row * NROWS
    for ib in tl.static_range(0, NROWS, IB):
        i = ib + tl.arange(0, IB)
        xi = tl.load(X + base + i)
        tl.store(MASK + base + i, xi >= THRESH)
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
        x = x.contiguous()
        mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        idx = torch.empty_like(x)
        NROWS = x.shape[1]
        _fused_kernel[(x.shape[0],)](x, mask, idx, self.threshold,
                                     NROWS=NROWS, IB=64, JB=64)
        return mask, idx
