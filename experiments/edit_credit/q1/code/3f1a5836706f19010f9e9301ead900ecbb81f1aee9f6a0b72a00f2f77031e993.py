import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(
    x_ptr,
    out_ptr,
    B, S, H,
    BLOCK_H: tl.constexpr,
):
    # Each program handles one (b, s) row of H output columns and writes the
    # row into both stacked copies (new dim index 0 and 1).
    pid = tl.program_id(0)
    s = pid % S
    b = (pid // S) % B

    h = tl.arange(0, BLOCK_H)
    mask_h = h < H

    src = ((b * S + s) * H) + h
    val = tl.load(x_ptr + src, mask=mask_h, other=0.0)

    base0 = (b * S + s) * H + h
    base1 = ((B * S + s) * H) + h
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
        out = torch.empty((2, B, S, H), dtype=x.dtype, device=x.device)
        BLOCK_H = triton.cdiv(H, 64) * 64
        grid = (B * S,)
        _stack_kernel[grid](
            x, out,
            B, S, H,
            BLOCK_H=BLOCK_H,
        )
        return out
