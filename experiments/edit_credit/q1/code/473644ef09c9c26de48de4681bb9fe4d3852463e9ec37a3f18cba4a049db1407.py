import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(X, OUT,
                      S, H, H_OUT,
                      pad_left, pad_value,
                      BLOCK: tl.constexpr):
    # one program per (b, s); loop over the padded feature axis in tiles
    b = tl.program_id(0)
    s = tl.program_id(1)

    x_base = X + (b * S + s) * H

    for off in range(0, H_OUT, BLOCK):
        h = off + tl.arange(0, BLOCK)
        src = h - pad_left
        mask = h < H_OUT
        src_mask = mask & (src >= 0) & (src < H)
        vals = tl.load(x_base + src, mask=src_mask, other=0.0)
        vals = tl.where(src_mask, vals, pad_value)
        out_base = OUT + ((b * S + s) * H_OUT) + h
        tl.store(out_base, vals, mask=mask)
        tl.store(out_base + (2 * S) * H_OUT, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = int(pad_left)
        self.pad_right = int(pad_right)
        self.pad_value = float(pad_value)

    def forward(self, x):
        B, S, H = x.shape
        H_OUT = H + self.pad_left + self.pad_right
        out = torch.empty((2, B, S, H_OUT), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (B, S)
        _pad_stack_kernel[grid](
            x, out,
            S, H, H_OUT,
            self.pad_left, self.pad_value,
            BLOCK=BLOCK,
        )
        return out
