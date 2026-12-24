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
    # Each program handles one (batch, output-time) position and writes it into
    # both stacked copies (new dim index 0 and 1). ConstantPad1d pads the
    # middle (time) dimension by pad_left on the left and pad_right on the
    # right; out-of-range time rows are filled with pad_value.
    pid = tl.program_id(0)
    b = pid // S2
    s2 = pid % S2

    h = tl.arange(0, BLOCK_H)
    mask_h = h < H

    in_s = s2 - pad_left
    valid = (in_s >= 0) & (in_s < S) & mask_h

    off = ((b * S + in_s) * H) + h
    val = tl.load(x_ptr + off, mask=valid, other=0.0)
    val = tl.where(valid, val, pad_value)

    base0 = (b * S2 + s2) * H + h
    base1 = ((B * S2 + s2) * H) + h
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

        # BLOCK_H must be a multiple of H so every column is covered exactly once.
        BLOCK_H = triton.cdiv(H, 64) * 64
        grid = (B * S2,)
        _pad_stack_kernel[grid](
            x, out,
            B, S, H, S2,
            self.pad_left,
            self.pad_value,
            BLOCK_H=BLOCK_H,
        )
        return out
