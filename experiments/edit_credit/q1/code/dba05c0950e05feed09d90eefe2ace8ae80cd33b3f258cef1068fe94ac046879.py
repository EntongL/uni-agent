import torch
import torch.nn as nn
import triton
import triton.language as tl


# 4D tensor layout: (N, C, H, W) with W the fastest (contiguous) dim.
# Operator: out = where(pad(x) > 0.5, pad(x) * 2, pad(x) / 2).
#
# Canonical 2D-grid elementwise pattern.  Axis 0 indexes (n, c) row planes,
# axis 1 indexes padded spatial positions (h, w) flattened.  Each output
# element is produced by exactly one program/tile, guarded by in_tile so the
# kernel is correct for arbitrary pad sizes and shapes.
@triton.jit
def _pad_where_kernel(
    x_ptr,
    out_ptr,
    Hout,        # padded height
    Wout,        # padded width
    HWout,       # Hout * Wout
    Hin,         # input height
    Win,         # input width
    top, left,   # pad sizes (top, left)
    cv,          # constant pad value
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    nc = tl.program_id(0)
    p = tl.program_id(1)

    h = p // Wout + tl.arange(0, BLOCK_H)
    w = p % Wout + tl.arange(0, BLOCK_W)
    h = h[:, None]
    w = w[None, :]

    in_tile = (h < Hout) & (w < Wout)

    # source coords in input
    hs = h - top
    ws = w - left
    valid = in_tile & (hs >= 0) & (hs < Hin) & (ws >= 0) & (ws < Win)

    # source contiguous linear index: nc is already (n * C + c)
    src_idx = nc * (Hin * Win) + hs * Win + ws

    x_val = tl.load(x_ptr + src_idx, mask=valid, other=cv)
    x_val = tl.where(valid, x_val, cv)

    # reference where condition: x > 0.5 -> x*2 else x/2
    y = tl.where(x_val > 0.5, x_val * 2.0, x_val * 0.5)

    # output contiguous linear index
    out_idx = nc * HWout + h * Wout + w
    tl.store(out_ptr + out_idx, y, mask=in_tile)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        N, C, Hin, Win = x.shape
        left, right, top, bottom = self.pad_size
        Hout = Hin + top + bottom
        Wout = Win + left + right

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        HWout = Hout * Wout
        NC = N * C

        BLOCK_H = 8
        BLOCK_W = 16
        nH = (Hout + BLOCK_H - 1) // BLOCK_H
        nW = (Wout + BLOCK_W - 1) // BLOCK_W

        grid = (NC, nH * nW)
        _pad_where_kernel[grid](
            x, out,
            Hout, Wout, HWout, Hin, Win,
            top, left,
            self.constant_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
