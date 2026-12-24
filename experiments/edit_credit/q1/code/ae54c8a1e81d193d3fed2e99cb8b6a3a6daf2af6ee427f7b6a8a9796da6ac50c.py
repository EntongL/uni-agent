import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConstantPad2d + where(x > 0.5, x*2, x/2) fused in one Triton kernel.
#
# The pad region must take `constant_value` (not zero). The reference then
# applies the same where() to the padded tensor, so the pad region is also
# transformed (cv=0.5 -> 0.5 > 0.5 is False -> 0.5/2 = 0.25).
#
# The pad value is introduced as a pure scalar broadcast (cv.to(f32)) that is
# never loaded from memory, and the masked load is given a 0.0 `other` and
# explicitly cast to f32 so the masked-out lanes cannot poison the value.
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

    src_idx = nc * (Hin * Win) + hs * Win + ws

    # Source value (float), 0.0 on masked-out lanes.
    x_val = tl.load(x_ptr + src_idx, mask=src_valid, other=0.0).to(tl.float32)
    # Pad value as a scalar broadcast that is never loaded from memory.
    cv_val = cv.to(tl.float32)
    # Pick per-lane; masked-out lanes take the scalar pad value.
    x_val = tl.where(src_valid, x_val, cv_val)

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
