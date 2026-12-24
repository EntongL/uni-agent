import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr,
                      B, S, H, PL, PR,
                      pad_value,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = B * (S + PL + PR) * H
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decode linear index (stack, b, s2, h) -> (b, s2, h)
    h = offs % H
    tmp = offs // H
    s2 = tmp % (S + PL + PR)
    b = tmp // (S + PL + PR)

    s = s2 - PL
    valid = mask & (s >= 0) & (s < S)

    x_off = (b * S + s) * H + h
    x_val = tl.load(x_ptr + x_off, mask=valid, other=0.0)
    val = tl.where(valid, x_val, pad_value)

    # output index: stack dim first (2, B, S2, H)
    o_off = ((b * (S + PL + PR) + s2) * H + h)
    tl.store(out_ptr + o_off, val)
    tl.store(out_ptr + (B * (S + PL + PR) * H) + o_off, val)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, S, H = x.shape
        S2 = S + self.pad_left + self.pad_right
        out = torch.empty((2, B, S2, H), device=x.device, dtype=x.dtype)

        total = B * S2 * H
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_stack_kernel[grid](
            x, out,
            B, S, H, self.pad_left, self.pad_right,
            self.pad_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
