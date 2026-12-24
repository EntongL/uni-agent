import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(X, OUT,
                     B, C, H, W,
                     BLOCK_C: tl.constexpr,
                     BLOCK_H: tl.constexpr,
                     BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    c = tl.arange(0, BLOCK_C)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # base offset for this (b, h, w) column across channels, shaped [1,1,C]
    base = (pid_b * C * H * W + h[:, None, None] * W + w[None, :, None])
    # x1 = x[:, :C/2], x2 = x[:, C/2:]
    off1 = base + c[None, None, :] * (H * W)
    off2 = base + (c[None, None, :] + (C // 2)) * (H * W)

    x1 = tl.load(X + off1)
    x2 = tl.load(X + off2)

    sig = tl.sigmoid(x2)
    prod = x1 * sig  # [BLOCK_H, BLOCK_W, BLOCK_C]

    # GLU output per channel c, stored in a clean (B, H, W) layout:
    # out[b, h, w] = x1[b, c, h, w] * sigmoid(x2[b, c, h, w])
    out_off = (pid_b * H * W
               + h[:, None, None] * W
               + w[None, :, None]
               + c[None, None, :])
    tl.store(OUT + out_off, prod)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H, W), device=x.device, dtype=x.dtype)

        BLOCK_C = _next_pow2(C // 2)
        BLOCK_H = 16
        BLOCK_W = 16

        grid = (B, H // BLOCK_H, W // BLOCK_W)
        _glu_amax_kernel[grid](x, out, B, C, H, W,
                               BLOCK_C=BLOCK_C,
                               BLOCK_H=BLOCK_H,
                               BLOCK_W=BLOCK_W)
        return out
