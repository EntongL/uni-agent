import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr,
                      B, S, H,
                      pad_left, pad_right,
                      pad_value,
                      S_new,
                      BLOCK_H: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_h = tl.program_id(2)

    src_s = pid_s - pad_left

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H

    x_offs = (pid_b * S + src_s) * H + offs_h
    x_mask = (src_s >= 0) & (src_s < S) & h_mask
    val = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)
    val = tl.where(x_mask, val, pad_value)

    # write to both stacked copies (dim 0 of output)
    base = ((pid_b * S_new + pid_s) * H + offs_h)
    for c in tl.static_range(2):
        out_offs = (c * B * S_new + base)
        tl.store(out_ptr + out_offs, val, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = float(pad_value)

    def forward(self, x):
        B, S, H = x.shape
        S_new = S + self.pad_left + self.pad_right
        out = torch.empty((2, B, S_new, H), device=x.device, dtype=x.dtype)

        BLOCK_H = 128
        grid = (B, S_new, triton.cdiv(H, BLOCK_H))
        _pad_stack_kernel[grid](
            x, out,
            B, S, H,
            self.pad_left, self.pad_right,
            self.pad_value,
            S_new,
            BLOCK_H=BLOCK_H,
        )
        return out
