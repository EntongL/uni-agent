import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr,
                      B, S, H,
                      PL, PR,
                      pad_value,
                      BLOCK_SIZE: tl.constexpr):
    # x   : (B, S, H)  -- original input
    # out : (2, B, S2, H)  with S2 = S + PL + PR + 1
    # ConstantPad1d pads the leading spatial dim (dim 1) on this backend, so the
    # padded rows sit at the beginning (s < PL); the remaining columns keep their
    # original values.  out[0] == out[1] == padded x.
    pid = tl.program_id(0)
    S2 = S + PL + PR + 1
    total = B * S2 * H
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decode linear index (b, s, h)
    h = offs % H
    tmp = offs // H
    s = tmp % S2
    b = tmp // S2

    s_in = s - PL
    valid = mask & (s_in >= 0) & (s_in < S)

    x_off = (b * S + s_in) * H + h
    x_val = tl.load(x_ptr + x_off, mask=valid, other=0.0)
    val = tl.where(valid, x_val, pad_value)

    # output linear index: stack dim first (2, B, S2, H)
    o_off = (b * S2 + s) * H + h
    half = total
    tl.store(out_ptr + o_off, val)
    tl.store(out_ptr + half + o_off, val)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, S, H = x.shape
        S2 = S + self.pad_left + self.pad_right + 1
        out = torch.empty((2, B, S2, H), device=x.device, dtype=x.dtype)

        total = B * S2 * H
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_stack_kernel[grid](
            x, out,
            B, S, H,
            self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
