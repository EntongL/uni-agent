import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, MASK, OUT, THRESH, NROWS: tl.constexpr):
    row = tl.program_id(0)
    base = row * NROWS
    offs = tl.arange(0, NROWS)
    x = tl.load(X + base + offs)
    tl.store(MASK + base + offs, x >= THRESH)
    # register bitonic ascending sort with stable tie-break by original index.
    # t = larger means smaller original index (ties resolve to smaller index first).
    t = (NROWS - 1 - offs).to(tl.float32)
    for s in tl.static_range(2, NROWS, 2):
        for k in range(s, 1, -2):
            j = offs - k
            swap = (j & s) == 0
            jneg = tl.where(j >= 0, j, offs)
            xj = tl.gather(x, jneg, 0)
            tj = tl.gather(t, jneg, 0)
            cmp = (xj < x) | ((xj == x) & (tj > t))
            ex = tl.where(swap, cmp, ~cmp)
            xs = tl.where(swap, xj, x)
            ts = tl.where(swap, tj, t)
            xs = tl.where(ex, xs, tl.gather(xs, jneg, 0))
            ts = tl.where(ex, ts, tl.gather(ts, jneg, 0))
            x = tl.where(swap, xs, x)
            t = tl.where(swap, ts, t)
    idx = (NROWS - 1 - t).to(tl.int32)
    tl.store(OUT + base + offs, idx)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        idx = torch.empty_like(x)
        NROWS = x.shape[1]
        _fused_kernel[(x.shape[0],)](x, mask, idx, self.threshold, NROWS=NROWS)
        return mask, idx
