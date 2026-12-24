import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_kernel(X, Y, H, W, SH, SW, TILE: tl.constexpr):
    i0 = tl.program_id(0)  # tile along W
    i1 = tl.program_id(1)  # h
    b = tl.program_id(2)   # batch

    offs = tl.arange(0, TILE)
    mask = offs < W

    # output (b, h, w) <- input (b, (h - SH) mod H, (w - SW) mod W)
    src_h = (i1 - SH) % H
    src_w = (i0 * TILE + offs - SW) % W

    base = b * (H * W) + src_h * W + src_w
    x = tl.load(X + base + offs, mask=mask)
    dst = b * (H * W) + i1 * W + i0 * TILE + offs
    tl.store(Y + dst + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        sh, sw = self.shift
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        TILE = 256
        grid = (triton.cdiv(W, TILE), H, B)

        _roll2d_kernel[grid](x, out, H, W, sh, sw, TILE=TILE)
        return out
