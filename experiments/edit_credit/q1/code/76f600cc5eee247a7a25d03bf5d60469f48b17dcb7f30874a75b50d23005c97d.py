import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, B, H, W, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    k = offs % W
    tmp = offs // W
    j = tmp % H
    i = tmp // H

    # out[i,j,k] = in[(i - s0) mod B, (j - s1) mod H, k]
    src_i = (i - s0) % B
    src_j = (j - s1) % H

    src_off = src_i * (H * W) + src_j * W + k

    x = tl.load(X + src_off)
    tl.store(Y + offs, x)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0 = self.shift[0]
        s1 = self.shift[1]
        xc = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 256
        total = B * H * W
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_kernel[grid](xc.view(-1), out.view(-1), B, H, W, s0, s1,
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
