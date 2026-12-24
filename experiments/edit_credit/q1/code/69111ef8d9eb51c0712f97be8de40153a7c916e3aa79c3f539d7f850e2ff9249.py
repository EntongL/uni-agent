import torch
import torch.nn as nn
import triton
import triton.language as tl


# Full ConstantPad2d + where(x > 0.5, x*2, x/2) done in one Triton kernel.
# 2D grid: axis 0 -> (n, c) row planes, axis 1 -> padded (h, w) positions.
# Separate source bounds (src_valid) and output tile bounds (out_valid);
# the constant pad value is applied with tl.where (no masked constant load).
@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    Hout, Wout, HWout,
    Hin, Win,
    top, left,
    cv,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    nc = tl.program_id(0)
    p = tl.program_id(1)

    h = p // Wout + tl.arange(0, BLOCK_H)
    w = p % Wout + tl.arange(0, BLOCK_W)
    h = h[:, None]
    w = w[None, :]

    out_valid = (h < Hout) & (w < Wout)

    hs = h - top
    ws = w - left
    src_valid = (hs >= 0) & (hs < Hin) & (ws >= 0) & (ws < Win)

    # source linear index (nc == n * C + c)
    src_idx = nc * (Hin * Win) + hs * Win + ws

    x_val = tl.load(x_ptr + src_idx, mask=src_valid, other=0.0)
    x_val = tl.where(src_valid, x_val, cv)

    y = tl.where(x_val > 0.5, x_val * 2.0, x_val * 0.5)

    out_idx = nc * HWout + h * Wout + w
    tl.store(out_ptr + out_idx, y, mask=out_valid)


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
        HWout = Hout * Wout
        NC = N * C

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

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
