import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_argsort_kernel(X, MASK, OUT, THRESH,
                       NROWS: tl.constexpr,
                       BLOCK: tl.constexpr):
    # One program per input row.  Row is [b, r] -> r*NROWS + c, so each row is
    # a contiguous BLOCK slice (BLOCK == feature size == NROWS, power of two).
    row = tl.program_id(0)
    base = row * NROWS

    offs = tl.arange(0, BLOCK)
    mask_offs = base + offs

    # ge threshold -> mask
    x = tl.load(X + mask_offs)
    tl.store(MASK + mask_offs, x >= THRESH)

    # Selection argsort (stable, matches torch.argsort default kind="stable").
    # For output position p pick the current minimum among the not-yet-selected
    # elements; the first index achieving the min is the leftmost, so ties are
    # broken by ascending original index exactly like a stable sort.
    # INF is a large positive float (no tl.finfo in this triton build).
    INF = 1e38
    work = x
    pos = tl.zeros((BLOCK,), dtype=tl.int32)
    for p in range(0, BLOCK):
        w = tl.where(pos == p, INF, work)
        am = tl.argmax(w, 0)
        m = tl.min(w)
        tl.store(OUT + base + p, am)
        work = tl.where(pos == am, INF, work)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        nbatch, nfeat = x.shape
        mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        out = torch.empty_like(x)
        _ge_argsort_kernel[(nbatch,)](x, mask, out, self.threshold,
                                      NROWS=nfeat, BLOCK=nfeat)
        return mask, out
