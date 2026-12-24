import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll3d_kernel(X, O, B, H, W, S0, S1, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    total = B * H * W
    mask = offs < total

    k = offs % W
    r = (offs // W) % H
    i = offs // (W * H)

    # out[i, j, k] = x[(i - S0) % B, (j - S1) % H, k]
    si = ((i - S0) % B + B) % B
    sj = ((r - S1) % H + H) % H

    src = (si * H + sj) * W + k
    val = tl.load(X + src, mask=mask)
    tl.store(O + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        S0 = self.shift[0]
        S1 = self.shift[1]
        total = B * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll3d_kernel[grid](x, out, B, H, W, S0, S1, BLOCK_SIZE=BLOCK_SIZE)
        return out
