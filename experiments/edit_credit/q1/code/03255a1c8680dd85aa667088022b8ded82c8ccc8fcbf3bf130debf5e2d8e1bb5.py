import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr,
                      B, S, H,
                      pad_left, pad_right,
                      pad_value,
                      H_new,
                      BLOCK_H: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_h = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H_new

    src_h = offs_h - pad_left
    x_offs = (pid_b * S + pid_s) * H + src_h
    x_mask = (src_h >= 0) & (src_h < H) & h_mask
    val = tl.load(x_ptr + x_offs, mask=x_mask, other=0.0)
    val = tl.where(x_mask, val, pad_value)

    # output shape (2, B, S, H_new); flat index ((c*B + b)*S + s)*H_new + h
    # = c*B*S*H_new + (b*S + s)*H_new + h
    base = (pid_b * S + pid_s) * H_new + offs_h
    for c in tl.static_range(2):
        out_offs = (c * B * S * H_new + base)
        tl.store(out_ptr + out_offs, val, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = float(pad_value)

    def forward(self, x):
        B, S, H = x.shape
        H_new = H + self.pad_left + self.pad_right
        out = torch.empty((2, B, S, H_new), device=x.device, dtype=x.dtype)

        BLOCK_H = 128
        grid = (B, S, triton.cdiv(H_new, BLOCK_H))
        _pad_stack_kernel[grid](
            x, out,
            B, S, H,
            self.pad_left, self.pad_right,
            self.pad_value,
            H_new,
            BLOCK_H=BLOCK_H,
        )
        return out
