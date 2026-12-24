import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(Xp, Yp, H, W, condition, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = H * W
    r = offs // W
    c = offs % W

    src_r = (r - s0) % H
    src_c = (c - s1) % W
    src = src_r * W + src_c

    mask = offs < total
    x = tl.load(Xp + src, mask=mask)
    y = tl.where(x > condition, x, condition)
    tl.store(Yp + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        H = x.shape[0]
        W = x.shape[1]
        total = H * W
        out = torch.empty_like(x)
        s0 = self.shift[0]
        s1 = self.shift[1]
        cond = float(self.condition_tensor)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _where_roll_kernel[grid](
            x, out, H, W, cond, s0, s1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
