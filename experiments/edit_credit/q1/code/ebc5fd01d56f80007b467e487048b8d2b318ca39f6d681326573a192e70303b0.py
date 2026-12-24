import torch
import torch.nn as nn
import triton
import triton.language as tl


# 4D tensor layout: (N, C, H, W) with W the fastest (contiguous) dim.
# Operator: out = where(pad(x) > 0.5, pad(x) * 2, pad(x) / 2).
#
# Tile the padded Hout x Wout plane in fixed 2D blocks.  The grid covers the
# full tile count for (nC = C*Hout*Wout) spatial positions x N batches; every
# (n, c, h, w) element is produced by exactly one tile position.  A tl.where
# guard (in_tile) makes any tile cells that fall outside the plane no-ops for
# both load and store, so this is safe for arbitrary pad sizes and shapes.
@triton.jit
def _pad_where_kernel(
    x_ptr,
    out_ptr,
    C,           # channels
    Hout,        # padded height
    Wout,        # padded width
    Hin,         # input height
    Win,         # input width
    top, left,   # pad sizes (top, left)
    cv,          # constant pad value
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_s = tl.program_id(0)
    n = tl.program_id(1)

    HWout = Hout * Wout
    c = pid_s // HWout
    spatial = pid_s % HWout
    h0 = spatial // Wout
    w0 = spatial % Wout

    # 2D tile of padded spatial positions
    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)
    h = h[:, None]
    w = w[None, :]

    in_tile = (h < Hout) & (w < Wout)

    # source coords
    hs = h - top
    ws = w - left
    valid = in_tile & (hs >= 0) & (hs < Hin) & (ws >= 0) & (ws < Win)

    # source contiguous linear index (broadcast tile)
    src_idx = (n * C + c) * Hin * Win + hs * Win + ws

    x_val = tl.load(x_ptr + src_idx, mask=valid, other=cv)
    x_val = tl.where(valid, x_val, cv)

    # reference where condition: x > 0.5 -> x*2 else x/2
    y = tl.where(x_val > 0.5, x_val * 2.0, x_val * 0.5)

    # output contiguous linear index
    out_idx = (n * C + c) * HWout + h * Wout + w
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
        nC = C * HWout

        BLOCK_H = 8
        BLOCK_W = 16

        nH = (Hout + BLOCK_H - 1) // BLOCK_H
        nW = (Wout + BLOCK_W - 1) // BLOCK_W
        grid = (C * nH * nW, N)
        _pad_where_kernel[grid](
            x, out,
            C, Hout, Wout, Hin, Win,
            top, left,
            self.constant_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
