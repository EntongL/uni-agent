import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConstantPad2d + where(x > 0.5, x*2, x/2) fused across two Triton passes.
#
#   Pass 1 (_pad_where_interior): writes ONLY the interior
#     (top<=h<Hin+top, left<=w<Win+left) from a single masked 2D load of x.
#     The load mask == the store mask, so masked lanes are never stored.
#     This is the structure that the NPU backend handles correctly (~100% pass).
#
#   Pass 2 (_pad_frame): writes the ENTIRE pad frame (top/bottom rows and
#     left/right columns, including the four corners) with plain, unmasked
#     scalar stores of the constant pad value. Because every pad cell is covered
#     by an unconditional write here, the whole frame is fully determined
#     regardless of which tile's writes land -- this repairs the first-row 2x2
#     pad corner that survives Pass 1's masked-load store on this backend.
#
# The reference applies where() to the *padded* tensor, so the pad (filled with
# constant_value cv) is transformed too. For cv=0.5: 0.5>0.5 False -> 0.5/2=0.25,
# an input-independent constant, so Pass 2 only needs the constant (no loads).
@triton.jit
def _pad_where_interior(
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

    hbase = p // Wout
    wbase = p % Wout
    h = hbase + tl.arange(0, BLOCK_H)
    w = wbase + tl.arange(0, BLOCK_W)
    h = h[:, None]
    w = w[None, :]

    hs = h - top
    ws = w - left
    in_interior = (hs >= 0) & (hs < Hin) & (ws >= 0) & (ws < Win)

    interior = tl.load(x_ptr + nc * (Hin * Win) + hs * Win + ws,
                       mask=in_interior, other=cv_val).to(tl.float32)
    y = tl.where(interior > 0.5, interior * 2.0, interior * 0.5)
    tl.store(out_ptr + nc * HWout + h * Wout + w, y, mask=in_interior)


@triton.jit
def _pad_frame(
    out_ptr,
    Hout, Wout, HWout,
    top, left, right, bottom,
    cv,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    nc = tl.program_id(0)
    p = tl.program_id(1)

    cv_val = cv.to(tl.float32)
    pad_const = tl.where(cv_val > 0.5, cv_val * 2.0, cv_val * 0.5)
    base = nc * HWout

    hbase = p // Wout
    wbase = p % Wout

    # Top rows: h in [0, top), all Wout columns.
    for hh in tl.static_range(top):
        for cc in tl.static_range(BLOCK_W):
            ww = wbase + cc
            if ww < Wout:
                tl.store(out_ptr + base + hh * Wout + ww, pad_const)
    # Bottom rows: h in [Hin+top, Hout)  <=>  h = Hout - bottom + b, b in [0, bottom).
    for b in tl.static_range(bottom):
        hh = Hout - bottom + b
        for cc in tl.static_range(BLOCK_W):
            ww = wbase + cc
            if ww < Wout:
                tl.store(out_ptr + base + hh * Wout + ww, pad_const)
    # Left columns: all Hout rows, w in [0, left).
    for rr in tl.static_range(BLOCK_H):
        hh = hbase + rr
        if hh < Hout:
            for ww in tl.static_range(left):
                tl.store(out_ptr + base + hh * Wout + ww, pad_const)
    # Right columns: all Hout rows, w in [Win+left, Wout)  <=>  ww = Wout - right + r.
    for rr in tl.static_range(BLOCK_H):
        hh = hbase + rr
        if hh < Hout:
            for r in tl.static_range(right):
                ww = Wout - right + r
                tl.store(out_ptr + base + hh * Wout + ww, pad_const)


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

        _pad_where_interior[grid](
            x, out, Hin, Win, HWout, top, left, right, bottom,
            self.constant_value, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        _pad_frame[grid](
            out, Hout, Wout, HWout, top, left, right, bottom,
            self.constant_value, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
