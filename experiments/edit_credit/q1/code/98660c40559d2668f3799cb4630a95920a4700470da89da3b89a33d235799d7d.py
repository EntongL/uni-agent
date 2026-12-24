import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll2d_tile_kernel(X, Y, H, W, SH, SW, B, TILE: tl.constexpr):
    i0 = tl.program_id(0)   # tile along W
    i1 = tl.program_id(1)   # row h
    offs = tl.arange(0, TILE)
    mask = offs < W

    # 2D per-element source indices (torch.roll semantics: out[b,h,w]=x[b,(h-SH)%H,(w-SW)%W])
    sh_ = (i1 - SH) % H
    sh_ = tl.where(sh_ < 0, sh_ + H, sh_)
    w_ = i0 * TILE + offs - SW
    w_ = w_ % W
    w_ = tl.where(w_ < 0, w_ + W, w_)

    # source 2D tile pointer, gathered element-wise via tl.load
    src = X + sh_ * W + w_
    for b in tl.range(0, B):
        x = tl.load(src + b * (H * W), mask=mask)
        tl.store(Y + b * (H * W) + i1 * W + i0 * TILE + offs, x, mask=mask)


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
        grid = (triton.cdiv(W, TILE), H)

        _roll2d_tile_kernel[grid](x, out, H, W, sh, sw, B, TILE=TILE)
        return out
