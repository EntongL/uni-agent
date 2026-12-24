import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr,
    out_ptr,
    B, S, H, S2,
    pad_left,
    pad_value,
    BLOCK_H: tl.constexpr,
):
    # One program per (batch, output-time) position. It computes the
    # ConstantPad1d-padded value for that position (pad_value where the
    # original time index is out of range) and writes it into BOTH stacked
    # copies of the output.
    #
    # out layout: (2, B, S2, H)  ->  out[stack, b, s2, h]
    pid = tl.program_id(0)
    b = pid // S2
    s2 = pid - b * S2

    h = tl.arange(0, BLOCK_H)
    mask_h = h < H

    in_s = s2 - pad_left
    valid = (in_s >= 0) & (in_s < S) & mask_h

    # x layout: (B, S, H) -> x[b, in_s, h]
    off = ((b * S + in_s) * H) + h
    val = tl.load(x_ptr + off, mask=valid, other=0.0)
    val = tl.where(valid, val, pad_value)

    col = s2 * H + h
    base0 = b * S2 * H + col
    base1 = B * S2 * H + col
    tl.store(out_ptr + base0, val, mask=mask_h)
    tl.store(out_ptr + base1, val, mask=mask_h)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, S, H = x.shape
        S2 = S + self.pad_left + self.pad_right
        out = torch.empty((2, B, S2, H), dtype=x.dtype, device=x.device)

        # BLOCK_H is a power of two >= H so every column is covered exactly
        # once; the mask_h guard (h < H) keeps any padded lanes inactive.
        BLOCK_H = triton.next_power_of_2(H)
        grid = (B * S2,)
        _pad_stack_kernel[grid](
            x, out,
            B, S, H, S2,
            self.pad_left,
            self.pad_value,
            BLOCK_H=BLOCK_H,
        )
        return out
