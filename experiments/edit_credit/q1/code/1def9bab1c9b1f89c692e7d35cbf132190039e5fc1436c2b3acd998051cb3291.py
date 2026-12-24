import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConstantPad2d + where(x > 0.5, x*2, x/2) fused in one Triton kernel.
#
# x (N,C,Hin,Win) -> out (N,C,Hin+top+bottom, Win+left+right).
#
# Interior (top<=h<Hin+top, left<=w<Win+left): one masked 2D load of the input;
# masked lanes are never stored (the store mask == the load mask), so the `other`
# value only guards the out-of-range lanes and is otherwise irrelevant.
#
# Pad region: the reference applies where() to the *padded* tensor, so the pad
# (filled with constant_value cv) is transformed too. For cv=0.5: 0.5>0.5 False
# -> 0.5/2 = 0.25, an input-independent constant. That constant is written with
# plain, unmasked scalar stores to the four pad edges (and the four corners),
# avoiding masked lanes / `other` which are unreliable on this NPU backend.
@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    Hin, Win, HWout,
    top, left, right, bottom,
    cv,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    nc = tl.program_id(0)
    p = tl.program_id(1)

    Hout = Hin + top + bottom
    Wout = Win + left + right

    cv_val = cv.to(tl.float32)
    pad_const = tl.where(cv_val > 0.5, cv_val * 2.0, cv_val * 0.5)

    out_base = nc * HWout
    x_base = nc * (Hin * Win)

    # ---- Interior ----
    hbase = p // Wout
    wbase = p % Wout
    h = hbase + tl.arange(0, BLOCK_H)
    w = wbase + tl.arange(0, BLOCK_W)
    h = h[:, None]
    w = w[None, :]

    hs = h - top
    ws = w - left
    in_interior = (hs >= 0) & (hs < Hin) & (ws >= 0) & (ws < Win)

    interior = tl.load(x_ptr + x_base + hs * Win + ws, mask=in_interior, other=cv_val).to(tl.float32)
    y = tl.where(interior > 0.5, interior * 2.0, interior * 0.5)
    tl.store(out_ptr + out_base + h * Wout + w, y, mask=in_interior)

    # ---- Pad edges: unmasked scalar stores of the constant pad value ----
    # Top edge: h in [0, top), all Wout columns.
    for hh in tl.static_range(top):
        for cc in tl.static_range(BLOCK_W):
            ww = wbase + cc
            if ww < Wout:
                tl.store(out_ptr + out_base + hh * Wout + ww, pad_const)
    # Bottom edge: h in [Hin+top, Hout)  <=>  h = Hin+top+b, b in [0, bottom).
    for b in tl.static_range(bottom):
        hh = Hin + top + b
        for cc in tl.static_range(BLOCK_W):
            ww = wbase + cc
            if ww < Wout:
                tl.store(out_ptr + out_base + hh * Wout + ww, pad_const)
    # Left edge: all Hout rows, w in [0, left).
    for rr in tl.static_range(BLOCK_H):
        hh = hbase + rr
        if hh < Hout:
            for ww in tl.static_range(left):
                tl.store(out_ptr + out_base + hh * Wout + ww, pad_const)
    # Right edge: all Hout rows, w in [Win+left, Wout)  <=>  ww = Win+left+r, r in [0, right).
    for rr in tl.static_range(BLOCK_H):
        hh = hbase + rr
        if hh < Hout:
            for r in tl.static_range(right):
                ww = Win + left + r
                tl.store(out_ptr + out_base + hh * Wout + ww, pad_const)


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
            Hin, Win, HWout,
            top, left, right, bottom,
            self.constant_value,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
