import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(X, OUT,
                      B, C, L, L_new,
                      PL,
                      PV,
                      BLOCK: tl.constexpr):
    # X: (B, C, L)  (NCHW)
    # ConstantPad1d pads dim 1 (C) with PL left / PR right, value PV -> (B, L_new, C)
    # stack([y, y]) along a new leading dim -> OUT: (2, B, L_new, C, L)
    b = tl.program_id(0)
    cn = tl.program_id(1)   # new channel index in [0, L_new)
    src = cn - PL
    msrc = (src >= 0) & (src < L)

    # source element X[b, c, src] for c in [0, C), l in [0, L)
    # destination OUT[b0, b, l, cn, c] for b0 in {0,1}
    stride_b0 = B * L_new * C * L
    stride_b = L_new * C * L

    for start in range(0, C * L, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        c = idx // L
        l = idx % L
        m = idx < C * L
        val = tl.load(X + (b * C + c) * L + src, mask=m, other=PV)
        val = tl.where(msrc, val, PV)

        base = (b * stride_b + l * (C * L) + cn * C + c)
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

        BLOCK = 256
        grid = (B, L_new, 1)
        _pad_stack_kernel[grid](
            x, out,
            B, C, L, L_new,
            self.pad_left,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out
