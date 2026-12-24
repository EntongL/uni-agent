import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ns_kernel(Y, OUT, L, R, BM: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * BM
    rows = row0 + tl.arange(0, BM)
    rmask = rows < L
    cols = tl.arange(0, BR)
    cmask = cols < R
    base = Y + rows[:, None] * R + cols[None, :]
    vals = tl.load(base, mask=rmask[:, None] & cmask[None, :], other=0.0)
    vals = tl.where(vals != vals, 0.0, vals)
    tot = tl.sum(vals, axis=1)
    tl.store(OUT + rows, tot, mask=rmask)


def _np2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        axis = self.axis
        ndim = x.dim()
        if axis < 0:
            axis = axis + ndim
        shape = list(x.shape)
        R = shape[axis]
        leading_shape = [shape[d] for d in range(ndim) if d != axis]
        L = math.prod(leading_shape)
        st = x.stride()
        last = ndim - 1
        if st[last] == 1 and all(st[d] == R * st[last] for d in range(ndim) if d != axis):
            y = x
        else:
            y = torch.sort(x, dim=axis).values.contiguous()
        if axis != last:
            y = y.permute(tuple(range(last)) + (axis,) + tuple(range(axis, last)))
        out_flat = torch.empty(L, dtype=x.dtype, device=x.device)
        BM = 32
        BR = _np2(R)
        _ns_kernel[(triton.cdiv(L, BM),)](y, out_flat, L, R, BM=BM, BR=BR)
        return out_flat.view(tuple(leading_shape))
