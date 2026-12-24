import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr,
                       condition, shift0, shift1,
                       B, H, W,
                       BLOCK_SIZE: tl.constexpr):
    # x shape: (B, H, W), contiguous
    # out[b, h, w] = x[(b - shift0) % B, (h - shift1) % H, w]
    # where x has been clamped: x = max(x, condition)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)

    b = offs // (H * W)
    r = offs % (H * W)
    h = r // W
    w = r % W

    # wrap-around source indices (positive modulo)
    sb = (b - shift0) % B
    sh = (h - shift1) % H

    src = (sb * H + sh) * W + w

    val = tl.load(x_ptr + src, mask=mask)
    val = tl.maximum(val, condition)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        total = B * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        cond = self.condition_tensor.item()
        _where_roll_kernel[grid](
            x, out,
            cond, self.shift[0], self.shift[1],
            B, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
