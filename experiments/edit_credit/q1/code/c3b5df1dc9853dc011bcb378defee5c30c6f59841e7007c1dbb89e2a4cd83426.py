import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(Xp, Yp, N, H, W, condition, s0, s1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = N * H * W
    mask = offs < total

    n = offs // (H * W)
    rem = offs % (H * W)
    h = rem // W
    w = rem % W

    # torch.roll(x, shifts=(s0, s1), dims=(0, 1)): out[n,h,w] = wsrc[(n-s0)%N, (h-s1)%H, w]
    sn = (n - s0) % N
    sh = (h - s1) % H
    src = (sn * H + sh) * W + w

    x = tl.load(Xp + src, mask=mask)
    y = tl.where(x > condition, x, condition)
    tl.store(Yp + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        N = x.shape[0]
        H = x.shape[1]
        W = x.shape[2]
        total = N * H * W
        out = torch.empty_like(x)
        s0 = self.shift[0]
        s1 = self.shift[1]
        cond = float(self.condition_tensor)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _where_roll_kernel[grid](
            x, out, N, H, W, cond, s0, s1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
