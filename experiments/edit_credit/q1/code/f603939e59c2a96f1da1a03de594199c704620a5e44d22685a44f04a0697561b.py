import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _spatial_max_kernel(X, MX, C, H, W,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # MX[b,h,w] = max over all channels c of X[b,c,h,w]
    b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)
    base = b * (C * H * W) + offs_h[:, None] * W + offs_w[None, :]
    m = tl.full([BLOCK_H, BLOCK_W], float("-inf"), tl.float32)
    for c in tl.range(0, C):
        x = tl.load(X + base + c * (H * W), mask=mask, other=float("-inf"))
        m = tl.maximum(m, x)
    tl.store(MX + b * (H * W) + offs_h[:, None] * W + offs_w[None, :], m, mask=mask)


@triton.jit
def _mul_kernel(X, MX, OUT, SF, C, H, W,
                BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # OUT[b,c,h,w] = X[b,c,h,w] * SF * MX[b,h,w]
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    hmask = offs_h < H
    wmask = offs_w < W
    mask2 = hmask[:, None] & wmask[None, :]
    offs_c = tl.arange(0, BLOCK_C)
    mx = tl.load(MX + pid_h * BLOCK_H * W + offs_h[:, None] * W + offs_w[None, :],
                 mask=mask2, other=0.0)
    s = mx * SF
    base = offs_h[:, None] * W + offs_w[None, :]
    for c0 in tl.range(0, C, BLOCK_C):
        cc = c0 + offs_c
        cmask = (cc < C)[None, :, None]
        cmask = cmask & mask2[:, None, :]
        addr = cc[None, :, None] * (H * W) + base[:, None, :]
        x = tl.load(X + addr, mask=cmask, other=0.0)
        y = x * s[:, None, :]
        tl.store(OUT + addr, y, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = float(scaling_factor)

    def forward(self, x):
        B, C, H, W = x.shape
        mx = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        out = torch.empty_like(x)
        BH, BW = 32, 32
        _spatial_max_kernel[(B, (H + BH - 1) // BH, (W + BW - 1) // BW)](
            x, mx, C, H, W, BLOCK_H=BH, BLOCK_W=BW)
        BC, MH, MW = 8, 32, 32
        _mul_kernel[((H + MH - 1) // MH, (W + MW - 1) // MW)](
            x, mx, out, self.scaling_factor, C, H, W,
            BLOCK_C=BC, BLOCK_H=MH, BLOCK_W=MW)
        return out
