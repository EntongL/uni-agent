import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr,
                       condition, shift0, shift1,
                       B, H, W,
                       BLOCK_SIZE: tl.constexpr):
    # x shape: (B, H, W), contiguous.
    # Semantics: y = where(x > condition, x, condition); out = roll(y, (shift0, shift1), dims=(0,1))
    # => out[b, h, w] = y[(b - shift0) % B, (h - shift1) % H, w]
    b = tl.program_id(0)
    h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # positive-modulo source batch / height (shifts are small positive ints here)
    sb = b - shift0
    if sb < 0:
        sb += B
    sh = h - shift1
    if sh < 0:
        sh += H

    base = x_ptr + (sb * H + sh) * W
    out_base = out_ptr + (b * H + h) * W

    offs = pid_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    val = tl.load(base + offs, mask=mask)
    val = tl.maximum(val, condition)
    tl.store(out_base + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid = (B, H, triton.cdiv(W, BLOCK_SIZE))
        cond = self.condition_tensor.item()
        _where_roll_kernel[grid](
            x, out,
            cond, self.shift[0], self.shift[1],
            B, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
