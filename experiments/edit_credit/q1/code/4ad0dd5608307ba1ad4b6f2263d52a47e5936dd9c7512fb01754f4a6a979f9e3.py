import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator:
#   sorted_tensor, _ = torch.sort(x, dim=axis)
#   nan_sum = torch.nansum(sorted_tensor, dim=axis)
#
# Sorting permutes the entries along `axis`; a NaN-excluding sum over that same
# axis is permutation invariant, so the operator value equals nansum(x, dim=axis).
#
# Data movement (bring reduction axis last + flatten to a contiguous 2-D tile)
# is done with aten; the actual reduction (NaN-masked accumulate over the axis)
# is a real Triton 2-D-tile kernel using tl.load / tl.sum / tl.store.  NaNs are
# detected with the IEEE identity (v != v).
# ---------------------------------------------------------------------------


@triton.jit
def _nansum_2d_kernel(
    Y,            # *fp32 contiguous 2-D (L, R) view, row stride R, col stride 1
    OUT,          # *fp32 flat output, length L
    L,            # number of rows (output elements)
    R,            # reduction length
    BM: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * BM
    rows = row0 + tl.arange(0, BM)
    rmask = rows < L
    cols = tl.arange(0, BR)
    cmask = cols < R

    base = Y + rows[:, None] * R + cols[None, :]
    vals = tl.load(base, mask=rmask[:, None] & cmask[None, :], other=0.0)
    vals = tl.where(vals != vals, 0.0, vals)          # NaN -> 0
    tot = tl.sum(vals, axis=1)                          # reduce over cols (axis)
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

        # reduction axis -> last, then flatten leading dims contiguously.
        y = torch.ascontiguousarray(x.moveaxis(axis, ndim - 1)).reshape(L, R)

        # Exact single-tile path covers every realistic reduction length here.
        if R <= 8192:
            out_flat = torch.empty(L, dtype=x.dtype, device=x.device)
            BM = 32
            BR = _np2(R)
            grid = (triton.cdiv(L, BM),)
            _nansum_2d_kernel[grid](y, out_flat, L, R, BM=BM, BR=BR)
            return out_flat.reshape(leading_shape)

        # Extremely long axis fallback (kept correct, off the hot path).
        return torch.nansum(y, dim=1).reshape(leading_shape)
