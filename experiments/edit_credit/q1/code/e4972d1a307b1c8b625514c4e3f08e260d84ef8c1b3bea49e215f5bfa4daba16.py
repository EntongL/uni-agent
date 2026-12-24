import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr, B, H, W, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)
    b = offs // (H * W)
    r = offs % (H * W)
    h = r // W
    w = r % W
    sb = (b - s0) % B
    sh = (h + s1) % H
    src = (sb * H + sh) * W + w
    x = tl.load(x_ptr + src, mask=mask)
    tl.store(y_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        s0, s1 = self.shift
        B, H, W = x.shape
        y = torch.empty_like(x)
        n = B * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _roll_kernel[grid](x, y, B, H, W, s0, s1, BLOCK_SIZE=BLOCK_SIZE)
        return y
