import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr,
    out_ptr,
    pad_left,
    pad_right,
    pad_value,
    B,
    S,
    H,
    H_out,
    BLOCK_H: tl.constexpr,
):
    # One program per (padded-height slot, sequence index, batch).
    pid_h = tl.program_id(0)   # position in padded last dim [0, H_out)
    pid_s = tl.program_id(1)   # sequence index
    pid_b = tl.program_id(2)   # batch index

    hs = tl.arange(0, BLOCK_H)
    hmask = hs < H

    # Source height index for this padded slot; out of range -> pad_value.
    src_h = pid_h - pad_left
    valid = (src_h >= 0) & (src_h < H)

    base = pid_b * S * H + pid_s * H
    vals = tl.load(x_ptr + base + hs, mask=valid & hmask, other=0.0)
    vals = tl.where(valid, vals, pad_value)

    # Output slot (k, b, s, h) with h = pid_h (scalar), hs block over height.
    o = pid_b * S * H_out + pid_s * H_out + pid_h
    tl.store(out_ptr + o + hs, vals, mask=hmask)
    tl.store(out_ptr + B * S * H_out + o + hs, vals, mask=hmask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        B, S, H = x.shape
        H_out = H + self.pad_left + self.pad_right
        out = torch.empty((2, B, S, H_out), device=x.device, dtype=x.dtype)

        BLOCK_H = max(16, triton.next_power_of_2(H))
        grid = (H_out, S, B)
        _pad_stack_kernel[grid](
            x,
            out,
            self.pad_left,
            self.pad_right,
            self.pad_value,
            B,
            S,
            H,
            H_out,
            BLOCK_H=BLOCK_H,
        )
        return out
