import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, B, H, W, shift0, shift1, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = B * H * W
    mask = offs < total
    i = offs // (H * W)
    r = offs % (H * W)
    j = r // W
    k = r % W
    si = (i - shift0) % B
    sj = (j - shift1) % H
    src = si * (H * W) + sj * W + k
    x = tl.load(X + src, mask=mask)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift0 = shift[0]
        self.shift1 = shift[1]

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        y = torch.empty_like(x)
        total = B * H * W
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _roll_kernel[grid](x, y, B, H, W, self.shift0, self.shift1, BLOCK=BLOCK)
        return y
