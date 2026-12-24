import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxmul_kernel(X, OUT, C, H, W, SCALING,
                   BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    offs_c = tl.arange(0, BLOCK_C)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (offs_h[:, None, :] < H) & (offs_w[None, :, :] < W)

    # per-(h,w) spatial max over channels
    mx = float("-inf")
    for c0 in tl.range(0, C, BLOCK_C):
        cc = c0 + offs_c
        cmask = (cc < C)[None, :, None]
        cmask = cmask & mask
        x = tl.load(X + cc[None, :, None] * (H * W) + offs_h[:, None, :] * W + offs_w[None, :, :],
                    mask=cmask, other=float("-inf"))
        mx = tl.maximum(mx, tl.max(x))

    for c0 in tl.range(0, C, BLOCK_C):
        cc = c0 + offs_c
        cmask = (cc < C)[None, :, None]
        cmask = cmask & mask
        x = tl.load(X + cc[None, :, None] * (H * W) + offs_h[:, None, :] * W + offs_w[None, :, :],
                    mask=cmask, other=0.0)
        y = x * (SCALING * mx)
        tl.store(OUT + cc[None, :, None] * (H * W) + offs_h[:, None, :] * W + offs_w[None, :, :],
                 y, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = float(scaling_factor)

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        BC = 32
        BH = 32
        BW = 32
        grid = ((H + BH - 1) // BH, (W + BW - 1) // BW)
        _maxmul_kernel[grid](x, out, C, H, W, self.scaling_factor,
                             BLOCK_C=BC, BLOCK_H=BH, BLOCK_W=BW)
        return out
