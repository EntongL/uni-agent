import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, OUT, B, H, W, CC: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # out[b,c,h,w] = x[b,c,h,w] * max_over_c(x[b,:,h,w])
    b = tl.program_id(0)
    bh = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    hmask = offs_h < H
    wmask = offs_w < W
    mask2 = hmask[:, None] & wmask[None, :]

    base0 = b * (CC * H * W) + offs_h[:, None] * W + offs_w[None, :]

    # reduction over the channel dimension (CC is a small constexpr)
    m = float("-inf")
    for c in tl.static_range(CC):
        x = tl.load(X + base0 + c * (H * W), mask=mask2)
        m = tl.maximum(m, tl.max(x))

    for c in tl.static_range(CC):
        x = tl.load(X + base0 + c * (H * W), mask=mask2)
        y = x * m
        tl.store(OUT + base0 + c * (H * W), y, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self.dims = dims

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        BH = 16
        BW = 128
        grid = (B, (H + BH - 1) // BH)
        _maxmul_kernel[grid](x, out, B, H, W, CC=C, BLOCK_H=BH, BLOCK_W=BW)
        return out
