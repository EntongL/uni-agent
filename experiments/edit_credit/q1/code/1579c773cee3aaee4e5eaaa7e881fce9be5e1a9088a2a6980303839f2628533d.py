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
    BLOCK_H: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_b = tl.program_id(1)

    hs = tl.arange(0, BLOCK_H)
    hmask = hs < H

    in_s = pid_s - pad_left
    valid = (in_s >= 0) & (in_s < S)

    src = x_ptr + pid_b * S * H + in_s * H + hs
    vals = tl.load(src, mask=valid & hmask, other=0.0)
    vals = tl.where(valid, vals, pad_value)

    base = (pid_b * (S + pad_left + pad_right) + pid_s) * H + hs
    out = out_ptr + base
    tl.store(out, vals, mask=hmask)
    out2 = out_ptr + (S + pad_left + pad_right) * B * H + base
    tl.store(out2, vals, mask=hmask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        x = x.contiguous()
        B, S, H = x.shape
        S_out = S + self.pad_left + self.pad_right
        out = torch.empty((2, B, S_out, H), device=x.device, dtype=x.dtype)

        BLOCK_H = max(16, triton.next_power_of_2(H))
        grid = (S_out, B)
        _pad_stack_kernel[grid](
            x,
            out,
            self.pad_left,
            self.pad_right,
            self.pad_value,
            B,
            S,
            H,
            BLOCK_H=BLOCK_H,
        )
        return out
