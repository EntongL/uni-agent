import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(X, OUT,
                      B, C, L, L_new,
                      PL,
                      PV,
                      BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr):
    # X: (B, C, L)  (NCHW)
    # ConstantPad1d pads dim 1 (C) with PL left / PR right, value PV -> (B, L_new, C)
    # stack([y, y]) along a new leading dim -> OUT: (2, B, L_new, C, L)
    b = tl.program_id(0)
    cn = tl.program_id(1)   # new channel index in [0, L_new)
    cb = tl.program_id(2)
    lb = tl.program_id(3)

    c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    l = lb * BLOCK_L + tl.arange(0, BLOCK_L)

    src = cn - PL
    msrc = (src >= 0) & (src < L)
    # source element X[b, c, src]
    val = tl.load(X + (b * C + c) * L + src,
                  mask=(c < C) & (l < L) & msrc, other=PV)
    # val shape (BLOCK_C, BLOCK_L)
    val = tl.where(msrc[None, :], val, PV)

    # destination OUT[b0, b, l, cn, c] for b0 in {0,1}
    m = (c < C)[None, :] & (l < L)[:, None]
    stride_b0 = B * L_new * C * L
    stride_b = L_new * C * L
    stride_l = C * L
    base = (b * stride_b + cn * C + c[None, :] + l[:, None] * L)
    tl.store(OUT + base, val, mask=m)
    tl.store(OUT + stride_b0 + base, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, C, L = x.shape
        L_new = L + self.pad_left + self.pad_right
        out = torch.empty((2, B, L_new, C, L), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        BLOCK_L = 32
        grid = (B, L_new, triton.cdiv(C, BLOCK_C), triton.cdiv(L, BLOCK_L))
        _pad_stack_kernel[grid](
            x, out,
            B, C, L, L_new,
            self.pad_left,
            self.pad_value,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
        )
        return out
