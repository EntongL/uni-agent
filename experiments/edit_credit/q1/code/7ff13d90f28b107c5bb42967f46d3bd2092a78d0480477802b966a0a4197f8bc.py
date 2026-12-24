import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(X, Out,
                      B, S, H,
                      pad_left, pad_right,
                      OUT_H,
                      SLICE,
                      pad_value,
                      BLOCK_H: tl.constexpr):
    pid_bs = tl.program_id(0)
    pid_h = tl.program_id(1)

    b = pid_bs // S
    s = pid_bs % S

    h0 = pid_h * BLOCK_H
    h = h0 + tl.arange(0, BLOCK_H)
    mask_h = h < OUT_H

    src = h - pad_left
    valid = (src >= 0) & (src < H)

    x_ptrs = X + (b * S + s) * H + src
    vals = tl.load(x_ptrs, mask=mask_h & valid, other=pad_value)
    vals = tl.where(valid, vals, pad_value)

    # write to both stacked copies: out[0, b, s, h] and out[1, b, s, h]
    base = (b * S + s) * OUT_H + h
    out0_ptrs = Out + base
    out1_ptrs = Out + SLICE + base
    tl.store(out0_ptrs, vals, mask=mask_h)
    tl.store(out1_ptrs, vals, mask=mask_h)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = int(pad_left)
        self.pad_right = int(pad_right)
        self.pad_value = float(pad_value)

    def forward(self, x):
        x = x.contiguous()
        B, S, H = x.shape
        pad_left = self.pad_left
        pad_right = self.pad_right
        out_h = H + pad_left + pad_right
        out = torch.empty((2, B, S, out_h), dtype=x.dtype, device=x.device)
        slice_off = B * S * out_h

        BLOCK_H = 64
        grid = (B * S, triton.cdiv(out_h, BLOCK_H))
        _pad_stack_kernel[grid](
            x, out,
            B, S, H,
            pad_left, pad_right,
            out_h,
            slice_off,
            self.pad_value,
            BLOCK_H=BLOCK_H,
        )
        return out
