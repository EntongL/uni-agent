import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_amax_kernel(X, OUT,
                     B, C, H, W,
                     BLOCK_C: tl.constexpr,
                     BLOCK_W: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    w0 = pid_w * BLOCK_W
    w_off = w0 + tl.arange(0, BLOCK_W)
    c_off = tl.arange(0, BLOCK_C)

    # X layout: (B, C, H, W) contiguous
    # element (b, c, h, w) at b*C*H*W + c*H*W + h*W + w
    base = b * (C * H * W) + h * W
    # first half: c in [0, C/2), w in [0, W/2)
    # second half: c in [0, C/2), w in [W/2, W)
    # GLU: out[b,c,h,w] = x[b,c,h,w] * sigmoid(x[b,c,h,w + W/2])
    # amax over c in [0, C/2)

    x1 = tl.load(X + base + c_off[:, None] * (H * W) + w_off[None, :])
    x2 = tl.load(X + base + c_off[:, None] * (H * W) + (w_off[None, :] + W // 2))

    glu = x1 * tl.sigmoid(x2)
    m = tl.max(glu, 0)  # reduce over c -> (BLOCK_W,)

    out_off = b * (H * W) + h * W + w_off
    tl.store(OUT + out_off, m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        C2 = C // 2
        out = torch.empty((B, H, C2), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        BLOCK_W = 32
        grid = (B * H, C2 // BLOCK_W)
        _glu_amax_kernel[grid](x, out, B, C, H, W,
                               BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
        return out
