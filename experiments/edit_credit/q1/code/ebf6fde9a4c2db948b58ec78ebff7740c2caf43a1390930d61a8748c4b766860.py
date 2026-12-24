import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, T, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    vals = tl.load(X + offs)
    t = tl.load(T)
    m = vals >= t
    tl.store(OUT + offs, m)


@triton.jit
def _argsort_lastdim_kernel(X, OUT, ROWS, D, D0, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * D0
    offs = tl.arange(0, BLOCK_SIZE)
    rmask = offs < D
    xrow = tl.load(X + base + offs, mask=rmask, other=float('inf'))
    xrow = tl.where(rmask, xrow, float('inf'))

    # rank_j = count of elements with value < xrow[j], else count with value == xrow[j] and index < j
    # (stable ascending argsort, matching torch.argsort)
    xj = tl.reshape(xrow, (1, BLOCK_SIZE))
    xi = tl.reshape(xrow, (BLOCK_SIZE, 1))
    less = tl.sum((xi < xj).to(tl.int32), axis=0)
    eq = (xi == xj).to(tl.int32)
    i_offs = tl.arange(0, BLOCK_SIZE)[:, None]
    j_offs = tl.arange(0, BLOCK_SIZE)[None, :]
    tie = tl.sum((eq & (i_offs < j_offs)).to(tl.int32), axis=0)
    ranks = less + tie
    ranks = tl.where(rmask, ranks, BLOCK_SIZE)

    pos = tl.arange(0, BLOCK_SIZE)
    # rank r -> j where ranks[j] == r
    eqr = (tl.reshape(ranks, (1, BLOCK_SIZE)) == tl.reshape(pos, (BLOCK_SIZE, 1))).to(tl.int32)
    selj = tl.sum(eqr * tl.reshape(offs, (1, BLOCK_SIZE)), axis=1)
    tl.store(OUT + base + pos, selj, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        dev = x.device
        x2 = x.contiguous()
        nd = x2.dim()
        D = x2.shape[-1]
        rows = x2.numel() // D

        # threshold as a 0-dim tensor
        tbuf = torch.empty((), device=dev, dtype=x2.dtype)
        tbuf.fill_(float(self.threshold))

        mask = torch.empty_like(x2, dtype=torch.bool)
        D0 = triton.next_power_of_2(D)
        _ge_mask_kernel[(D,)](x2, tbuf, mask, BLOCK_SIZE=D0)

        out = torch.empty((rows, D), device=dev, dtype=torch.int64)
        B = triton.next_power_of_2(D)
        _argsort_lastdim_kernel[(rows,)](x2, out, rows, D, D0, BLOCK_SIZE=B)

        if nd == 1:
            return mask, out.reshape(D)
        return mask.reshape(x2.shape[:-1] + (D,)), out.reshape(x2.shape[:-1] + (D,))
