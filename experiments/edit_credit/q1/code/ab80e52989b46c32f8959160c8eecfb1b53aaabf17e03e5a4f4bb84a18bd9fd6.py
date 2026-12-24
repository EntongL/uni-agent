import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(
    x_ptr,
    out_ptr,
    B, H, W,
    shift0, shift1,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * H * W

    mask = offs < total
    o = offs
    b = o // (H * W)
    h = (o // W) % H
    w = o % W

    sb = ((b - shift0) % B + B) % B
    sh = ((h - shift1) % H + H) % H

    src = (sb * H + sh) * W + w
    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift0 = int(shift[0])
        self.shift1 = int(shift[1])

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        total = B * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_kernel[grid](
            x, out, B, H, W, self.shift0, self.shift1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
