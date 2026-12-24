import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(x_ptr, out_ptr, scaling_factor,
                           B, C, H, W,
                           TILE_H: tl.constexpr, TILE_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    base = x_ptr + pid_bc * (H * W)
    out_base = out_ptr + pid_bc * (H * W)

    offs_h = pid_h * TILE_H + tl.arange(0, TILE_H)
    offs_w = pid_w * TILE_W + tl.arange(0, TILE_W)

    mask_h = offs_h < H
    mask_w = offs_w < W
    mask2d = mask_h[:, None] & mask_w[None, :]

    ptrs = base + offs_h[:, None] * W + offs_w[None, :]
    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # tril: keep x where row>=col else 0
    row_ge_col = offs_h[:, None] >= offs_w[None, :]
    tril_x = tl.where(row_ge_col, x, 0.0)
    mx = tl.maximum(x, tril_x)
    res = mx * scaling_factor

    optrs = out_base + offs_h[:, None] * W + offs_w[None, :]
    tl.store(optrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.in_channels = in_channels

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BC = B * C
        TILE_H = 64
        TILE_W = 64
        grid = (triton.cdiv(H, TILE_H), triton.cdiv(W, TILE_W), BC)
        _tril_max_scale_kernel[grid](
            x, out, self.scaling_factor,
            B, C, H, W,
            TILE_H=TILE_H, TILE_W=TILE_W,
        )
        return out
