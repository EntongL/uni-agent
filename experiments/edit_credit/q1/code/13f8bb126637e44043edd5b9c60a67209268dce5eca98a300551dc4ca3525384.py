import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_in_kernel(X, T, R, C, BLOCK: tl.constexpr):
    # X is contiguous (R, C).  T is contiguous (C, R).  T[c, r] = X[r, c].
    # Each program handles one output row c of T (i.e. one column of X) and
    # writes the contiguous R-length row T[c, :].
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < R
    vals = tl.load(X + offs * C + c, mask=mask)
    tl.store(T + c * R + offs, vals, mask=mask)


@triton.jit
def _cumsum_sort_col_kernel(T, S, R, C, BLOCK: tl.constexpr):
    # T is contiguous (C, R); each row c is one column of the original input.
    # S is contiguous (C, R).  For each row c:
    #   cs = inclusive prefix sum along the row axis (== torch.cumsum(x, dim=0)
    #        applied to column c of x), then ascending sort along that axis
    #        (== torch.sort(x, dim=0) applied to column c of x).
    # The row is a contiguous R-length vector, so tl.cumsum / tl.sort operate on
    # a contiguous register vector (the layout this backend addresses reliably).
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < R
    col = tl.load(T + c * R + offs, mask=mask, other=0.0)
    cs = tl.cumsum(col, 0)
    cs = tl.where(mask, cs, float("inf"))
    s = tl.sort(cs, 0)
    tl.store(S + c * R + offs, s, mask=mask)


@triton.jit
def _transpose_out_kernel(S, Y, R, C, BLOCK: tl.constexpr):
    # S is contiguous (C, R); Y is contiguous (R, C).  Y[r, c] = S[c, r].
    # Each program handles one output row r of Y and writes the contiguous
    # C-length row Y[r, :].
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    vals = tl.load(S + offs * R + r, mask=mask)
    tl.store(Y + r * C + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        R = x.shape[0]
        C = x.shape[1]
        dev = x.device
        dt = x.dtype
        T = torch.empty((C, R), dtype=dt, device=dev)
        S = torch.empty((C, R), dtype=dt, device=dev)
        Y = torch.empty((R, C), dtype=dt, device=dev)
        BR = triton.next_power_of_2(R)
        BC = triton.next_power_of_2(C)
        _transpose_in_kernel[(C,)](x, T, R, C, BLOCK=BR)
        _cumsum_sort_col_kernel[(C,)](T, S, R, C, BLOCK=BR)
        _transpose_out_kernel[(R,)](S, Y, R, C, BLOCK=BC)
        return Y
