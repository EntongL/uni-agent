import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_linear_kernel(X, Y, B, H, W, SH, SW, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < (B * H * W)

    # out[b,h,w] = x[b, (h-SH)%H, (w-SW)%W]  (torch.roll semantics)
    b = offs // (H * W)
    rem = offs - b * (H * W)
    h = rem // W
    w = rem - h * W

    # floor-mod (Python semantics) for correctness with negative shifts
    sh = (h - SH) % H
    sh = tl.where(sh < 0, sh + H, sh)
    sw = (w - SW) % W
    sw = tl.where(sw < 0, sw + W, sw)

    src = b * (H * W) + sh * W + sw

    x = tl.load(X + src, mask=mask)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        sh, sw = self.shift
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        TILE = 1024
        n = B * H * W
        grid = (triton.cdiv(n, TILE),)

        _roll_linear_kernel[grid](x, out, B, H, W, sh, sw, TILE=TILE)
        return out
