import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(X, OUT, scaling_factor,
                           H, W,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    mask_h = offs_h < H
    mask_w = offs_w < W
    mask2d = mask_h[:, None] & mask_w[None, :]

    # X shape [B, C, H, W]; but we handle one (b,c) plane per program? No.
    # Instead flatten leading dims: total leading = B*C. Use 3D grid: (b*c, h, w)
    # Here pid_b indexes over B*C combined.
    plane = pid_b  # index into B*C

    # strides: for element [plane, h, w] -> plane * H * W + h * W + w
    ptrs = X + plane * (H * W) + offs_h[:, None] * W + offs_w[None, :]
    val = tl.load(ptrs, mask=mask2d, other=0.0)

    # tril: keep val where w <= h else 0
    tril_val = tl.where(offs_w[None, :] <= offs_h[:, None], val, 0.0)
    # maximum(x, tril_x)
    res = tl.maximum(val, tril_val)
    res = res * scaling_factor

    optrs = OUT + plane * (H * W) + offs_h[:, None] * W + offs_w[None, :]
    tl.store(optrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        plane_total = B * C
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (plane_total, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _tril_max_scale_kernel[grid](
            x, out, self.scaling_factor, H, W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
