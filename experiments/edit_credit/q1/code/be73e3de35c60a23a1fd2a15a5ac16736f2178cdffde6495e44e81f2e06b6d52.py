import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(X, OUT,
                      B, S, H, S_new,
                      PL,
                      PV,
                      BLOCK_H: tl.constexpr):
    # X: (B, S, H)  (NHWC, as produced by reference get_inputs)
    # ConstantPad1d pads dim 1 (S) with PL left / PR right, value PV -> (B, S_new, H)
    # stack([y, y]) along a new leading dim -> OUT: (2, B, S_new, H)
    b = tl.program_id(0)
    j = tl.program_id(1)      # new sequence index in [0, S_new)
    hb = tl.program_id(2)
    hs = hb * BLOCK_H
    h = hs + tl.arange(0, BLOCK_H)

    src = j - PL
    mask = (h < H) & (src >= 0) & (src < S)
    xptr = X + (b * S + src) * H + h
    val = tl.load(xptr, mask=mask, other=PV)

    # OUT[b0, b, j, h], b0 in {0,1}
    base = (b * S_new + j) * H + h
    o0 = OUT + base
    o1 = OUT + (B * S_new * H) + base
    m = h < H
    tl.store(o0, val, mask=m)
    tl.store(o1, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, S, H = x.shape
        S_new = S + self.pad_left + self.pad_right
        out = torch.empty((2, B, S_new, H), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        grid = (B, S_new, triton.cdiv(H, BLOCK_H))
        _pad_stack_kernel[grid](
            x, out,
            B, S, H, S_new,
            self.pad_left,
            self.pad_value,
            BLOCK_H=BLOCK_H,
        )
        return out
