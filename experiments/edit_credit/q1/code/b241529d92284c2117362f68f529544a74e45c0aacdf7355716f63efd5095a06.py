import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_abs_kernel(X, OUT,
                     B, C, H, W,
                     flipB, flipC, flipH, flipW,
                     TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    total = B * C * H * W
    mask = offs < total
    # decompose linear index ((b*C + c)*H + h)*W + w
    w = offs % W
    t = offs // W
    h = t % H
    bch = t // H
    c = bch % C
    b = bch // C
    # flipped source coords (flipFlag in {0,1})
    sb = b + flipB * (B - 1 - 2 * b)
    sc = c + flipC * (C - 1 - 2 * c)
    sh = h + flipH * (H - 1 - 2 * h)
    sw = w + flipW * (W - 1 - 2 * w)
    src = ((sb * C + sc) * H + sh) * W + sw
    val = tl.load(X + src, mask=mask)
    tl.store(OUT + offs, tl.abs(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flip_dims):
        super().__init__()
        self.flip_dims = tuple(flip_dims)

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        fd = set(self.flip_dims)
        flipB = 1 if 0 in fd else 0
        flipC = 1 if 1 in fd else 0
        flipH = 1 if 2 in fd else 0
        flipW = 1 if 3 in fd else 0
        TILE = 1024
        total = x.numel()
        grid = (triton.cdiv(total, TILE),)
        _flip_abs_kernel[grid](x, out, B, C, H, W, flipB, flipC, flipH, flipW, TILE=TILE)
        return out
