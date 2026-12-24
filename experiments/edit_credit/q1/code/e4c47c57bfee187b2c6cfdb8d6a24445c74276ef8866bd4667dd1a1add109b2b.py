import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConstantPad2d + where(x > 0.5, x*2, x/2) fused in one Triton kernel.
#
# x (N,C,Hin,Win) -> out (N,C,Hin+top+bottom, Win+left+right).
#
# A single tile covers a (BLOCK_H x BLOCK_W) patch of the output. Each element
# maps to a source input element (clamped into [0,Hin)x[0,Win)); the interior
# maps to the true element, while the pad frame maps to a boundary element.
# The value is selected with tl.gather (a pure gather over the per-channel
# flattened input -- no masked load `other`, no masked scalar stores), and the
# result is written with one plain 2D masked store (mask == in-bounds).
#
# The reference applies where() to the *padded* tensor, so the pad (filled with
# constant_value cv) is transformed too. For cv=0.5: 0.5>0.5 False -> 0.5/2=0.25.
@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    N, C, Hin, Win, HWout,
    top, left, right, bottom,
    cv,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    p = tl.program_id(2)

    Hout = Hin + top + bottom
    Wout = Win + left + right

    hbase = p // Wout
    wbase = p % Wout
    h = hbase + tl.arange(0, BLOCK_H)
    w = wbase + tl.arange(0, BLOCK_W)
    h = h[:, None]
    w = w[None, :]

    # in-bounds output tile.
    out_valid = (h < Hout) & (w < Wout)

    # clamped source coords: interior -> true source; pad -> boundary element.
    hs = h - top
    ws = w - left
    hs_c = tl.maximum(tl.minimum(hs, Hin - 1), 0)
    ws_c = tl.maximum(tl.minimum(ws, Win - 1), 0)

    # gather the per-channel input (C,Hin,Win) flattened at [c,0,:], value at
    # hs_c*Win + ws_c.  tl.gather selects along the (last) index axis.
    x_flat = x_ptr + (n * C + c) * (Hin * Win) + tl.arange(0, HWout)
    v = tl.gather(x_flat, (hs_c * Win + ws_c).to(tl.int32), 0).to(tl.float32)

    # transform then clamp the pad frame to the constant pad value.
    y = tl.where(v > 0.5, v * 2.0, v * 0.5)
    cv_val = cv.to(tl.float32)
    pad_const = tl.where(cv_val > 0.5, cv_val * 2.0, cv_val * 0.5)
    in_interior = (hs >= 0) & (hs < Hin) & (ws >= 0) & (ws < Win)
    y = tl.where(in_interior, y, pad_const)

    tl.store(out_ptr + (n * C + c) * HWout + h * Wout + w, y, mask=out_valid)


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

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 16
        nH = (Hout + BLOCK_H - 1) // BLOCK_H
        nW = (Wout + BLOCK_W - 1) // BLOCK_W

        grid = (N, C, nH * nW)
        _pad_where_kernel[grid](
            x, out,
            N, C, Hin, Win, HWout,
            top, left, right, bottom,
            self.constant_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
