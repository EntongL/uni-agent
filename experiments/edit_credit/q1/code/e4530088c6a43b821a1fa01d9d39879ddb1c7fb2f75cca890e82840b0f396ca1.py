import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(X, OUT,
                     B, C, H, W,
                     W2,
                     BLOCK_W: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    w0 = pid_w * BLOCK_W
    w_off = w0 + tl.arange(0, BLOCK_W)

    # X layout: (B, C, H, W) contiguous
    # element (b, c, h, w) at b*C*H*W + c*H*W + h*W + w
    # GLU dim=-1: out[b,c,h,w] = x[b,c,h,w] * sigmoid(x[b,c,h,w + W/2])  for w in [0, W/2)
    # amax over c in [0, C)
    base = b * (C * H * W) + h * W
    half = W // 2

    acc = tl.full((BLOCK_W,), float('-inf'), dtype=X.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK_C):
        c_off = c0 + tl.arange(0, BLOCK_C)
        x1 = tl.load(X + base + c_off[:, None] * (H * W) + w_off[None, :])
        x2 = tl.load(X + base + c_off[:, None] * (H * W) + (w_off[None, :] + half))
        glu = x1 * tl.sigmoid(x2)
        acc = tl.maximum(acc, tl.max(glu, 0))

    out_off = b * (H * W2) + h * W2 + w_off
    tl.store(OUT + out_off, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        W2 = W // 2
        out = torch.empty((B, H, W2), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        BLOCK_C = 16
        grid = (B * H, W2 // BLOCK_W)
        _glu_amax_kernel[grid](x, out, B, C, H, W, W2,
                               BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C)
        return out
