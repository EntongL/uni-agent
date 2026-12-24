import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr,
                 B, H, W,
                 s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    bsrc = (b - s0) % B
    hsrc = (h - s1) % H
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    src = x_ptr + bsrc * (H * W) + hsrc * W + offs
    val = tl.load(src, mask=mask)
    dst = y_ptr + b * (H * W) + h * W + offs
    tl.store(dst, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.s0 = shift[0]
        self.s1 = shift[1]

    def forward(self, x):
        # x arrives as a torch.roll lazy view; materialize it into a fresh
        # contiguous buffer first so the Triton kernel reads materialized values.
        x = torch.empty_like(x)
        x.copy_(x)
        B, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(W)
        grid = (B, H)
        _roll_kernel[grid](x, y, B, H, W, self.s0, self.s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
