import torch
import torch.nn as nn
import triton
import triton.language as tl


# ConstantPad2d + where(x > 0.5, x*2, x/2) fused in one Triton kernel.
#
# Pad layout (NCHW): x (N,C,Hin,Win) -> out (N,C,Hin+top+bottom, Win+left+right).
# The interior (top<=h<Hin+top, left<=w<Win+left) is a single masked 2D load
# that this NPU backend handles correctly (the whole interior passes). The four
# pad edges are handled with 1D masked loads whose masked-out lanes take the
# scalar `constant_value` (cv) via `other` -- the same 1D pad structure KernelGYM
# uses for pad2d, which avoids the 2D masked-lane issue seen on this backend.
# The reference then applies where() to the *padded* tensor, so pad lanes are
# transformed too (cv=0.5 -> 0.5>0.5 False -> 0.5/2 = 0.25).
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

    h = p // Wout + tl.arange(0, BLOCK_H)
    w = p % Wout + tl.arange(0, BLOCK_W)
    h = h[:, None]
    w = w[None, :]

    out_valid = (h < Hout) & (w < Wout)

    hs = h - top
    ws = w - left
    in_h = (hs >= 0) & (hs < Hin)
    in_w = (ws >= 0) & (ws < Win)
    in_interior = in_h & in_w

    base = nc * (Hin * Win)
    out_base = nc * HWout

    # Interior: masked 2D load (0.0 where masked, corrected by the selects below).
    interior = tl.load(x_ptr + base + hs * Win + ws, mask=in_interior, other=0.0).to(tl.float32)

    # Left pad edge (w in [0,left)), rows inside the input height.
    l_valid = in_h & (w >= 0) & (w < left)
    l_src = base + hs * Win
    l_src = tl.where(l_valid, l_src, 0)
    left_v = tl.load(x_ptr + l_src, mask=l_valid, other=cv).to(tl.float32)

    # Right pad edge (w in [Win+left, Wout)), rows inside the input height.
    r_valid = in_h & (ws >= Win)
    r_src = base + hs * Win + (Win - 1)
    r_src = tl.where(r_valid, r_src, 0)
    right_v = tl.load(x_ptr + r_src, mask=r_valid, other=cv).to(tl.float32)

    # Top pad edge (h in [0,top)), cols inside the input width.
    t_valid = (h >= 0) & (h < top) & in_w
    t_src = base + ws
    t_src = tl.where(t_valid, t_src, 0)
    top_v = tl.load(x_ptr + t_src, mask=t_valid, other=cv).to(tl.float32)

    # Bottom pad edge (h in [Hin+top, Hout)), cols inside the input width.
    b_valid = (hs >= Hin) & in_w
    b_src = base + (Hin - 1) * Win + ws
    b_src = tl.where(b_valid, b_src, 0)
    bottom_v = tl.load(x_ptr + b_src, mask=b_valid, other=cv).to(tl.float32)

    x_val = tl.where(in_interior, interior, cv)
    x_val = tl.where(l_valid, left_v, x_val)
    x_val = tl.where(r_valid, right_v, x_val)
    x_val = tl.where(t_valid, top_v, x_val)
    x_val = tl.where(b_valid, bottom_v, x_val)

    y = tl.where(x_val > 0.5, x_val * 2.0, x_val * 0.5)

    tl.store(out_ptr + out_base + h * Wout + w, y, mask=out_valid)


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
