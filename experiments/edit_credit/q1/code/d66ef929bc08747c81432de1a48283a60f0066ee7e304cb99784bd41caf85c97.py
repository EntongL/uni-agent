import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_in_kernel(X, XT,
                         R, C,
                         BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # Row-major transpose of a contiguous (R, C) tensor into (C, R).
    # Each program copies a (BLOCK_R, BLOCK_C) tile.
    r0 = tl.program_id(0) * BLOCK_R
    c0 = tl.program_id(1) * BLOCK_C
    rows = r0 + tl.arange(0, BLOCK_R)
    cols = c0 + tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < R) & (cols[None, :] < C)
    tile = tl.load(X + rows[:, None] * C + cols[None, :], mask=mask, other=0.0)
    # XT is (C, R); XT[c, r] = X[r, c]
    tl.store(XT + cols[None, :] * R + rows[:, None], tile, mask=mask)


@triton.jit
def _cumsum_sort_rows_kernel(XT, Y,
                             C, R,
                             BLOCK_SIZE: tl.constexpr):
    # XT is contiguous (C, R).  Each row r of XT is one original column of X,
    # stored contiguously.  The reference computes, per original column:
    #   cs = cumsum(col, dim=0)   # inclusive prefix sum down the column
    #   s  = sort(cs, dim=0)      # ascending
    # and writes s back as that column.  Here each program handles one row of
    # XT (one original column) as a contiguous 1D buffer of length R, computes
    # the inclusive prefix sum with tl.cumsum, sorts ascending with tl.sort,
    # and writes the result into Y (also (C, R) layout, i.e. Y[c, r]).
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < R
    row = tl.load(XT + c * R + offs, mask=mask, other=0.0)
    cs = tl.cumsum(row, 0)
    cs = tl.where(mask, cs, float("inf"))
    s = tl.sort(cs, 0)
    tl.store(Y + c * R + offs, s, mask=mask)


@triton.jit
def _transpose_back_kernel(Y, OUT,
                           C, R,
                           BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # Y is (C, R); OUT is (R, C).  OUT[r, c] = Y[c, r].
    r0 = tl.program_id(0) * BLOCK_R
    c0 = tl.program_id(1) * BLOCK_C
    rows = r0 + tl.arange(0, BLOCK_R)
    cols = c0 + tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < R) & (cols[None, :] < C)
    tile = tl.load(Y + cols[None, :] * R + rows[:, None], mask=mask, other=0.0)
    tl.store(OUT + rows[:, None] * C + cols[None, :], tile, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        dev = x.device
        dt = x.dtype

        # Transpose to (C, R) so each original column becomes a contiguous row.
        XT = torch.empty((C, R), dtype=dt, device=dev)
        BR, BC = 16, 16
        _transpose_in_kernel[(triton.cdiv(R, BR), triton.cdiv(C, BC))](
            x, XT, R, C, BLOCK_R=BR, BLOCK_C=BC)

        # cumsum + sort each contiguous row (one original column).
        Y = torch.empty((C, R), dtype=dt, device=dev)
        BLOCK_SIZE = 16
        _cumsum_sort_rows_kernel[(C,)](XT, Y, C, R, BLOCK_SIZE=BLOCK_SIZE)

        # Transpose back to (R, C).
        out = torch.empty((R, C), dtype=dt, device=dev)
        _transpose_back_kernel[(triton.cdiv(R, BR), triton.cdiv(C, BC))](
            Y, out, C, R, BLOCK_R=BR, BLOCK_C=BC)
        return out
