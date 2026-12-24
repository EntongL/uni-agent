import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(
    X, OUT,
    B, C, H, W,
    sB, sC, sH, sW,
    scaling_factor,
    BC,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    b = pid_bc // C
    c = pid_bc % C

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # base offset for this (b, c) slice
    base = b * sB + c * sC

    # 2D pointer tile: [BLOCK_H, BLOCK_W]
    row_ptr = X + base + offs_h[:, None] * sH
    ptrs = row_ptr + offs_w[None, :] * sW

    mask_h = offs_h < H
    mask_w = offs_w < W
    mask = mask_h[:, None] & mask_w[None, :]

    x = tl.load(ptrs, mask=mask)

    # torch.tril on last two dims: tril_x[h,w] = x[h,w] if h >= w else 0
    # max_x = maximum(x, tril_x):
    #   where h >= w : max(x, x) = x
    #   where h <  w : max(x, 0)
    tril_keep = (offs_h[:, None] >= offs_w[None, :])
    zero = tl.zeros_like(x)
    tril_x = tl.where(tril_keep, x, zero)
    max_x = tl.maximum(x, tril_x)

    out = max_x * scaling_factor

    out_ptrs = OUT + base + offs_h[:, None] * sH + offs_w[None, :] * sW
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)

        sB = C * H * W
        sC = H * W
        sH = W
        sW = 1

        BC = B * C

        BLOCK_H = 32
        BLOCK_W = 32

        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), BC)
        _tril_max_scale_kernel[grid](
            x, out,
            B, C, H, W,
            sB, sC, sH, sW,
            self.scaling_factor,
            BC,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
