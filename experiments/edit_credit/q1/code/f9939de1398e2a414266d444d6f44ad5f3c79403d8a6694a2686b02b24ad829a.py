import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(x_ptr, out_ptr, scaling_factor,
                           H, W, HW,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_bc = tl.program_id(0)   # batch*channel + channel index flattened
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    mask_h = offs_h < H
    mask_w = offs_w < W
    mask2d = mask_h[:, None] & mask_w[None, :]

    # base pointer for this (batch, channel) plane: plane index * HW
    base = x_ptr + pid_bc * HW
    ptrs = base + offs_h[:, None] * W + offs_w[None, :]

    x = tl.load(ptrs, mask=mask2d, other=0.0)

    # tril: keep x where row >= col else 0
    tril_mask = offs_h[:, None] >= offs_w[None, :]
    tril_x = tl.where(tril_mask & mask2d, x, 0.0)

    mx = tl.maximum(x, tril_x)
    res = mx * scaling_factor

    optrs = out_ptr + pid_bc * HW + offs_h[:, None] * W + offs_w[None, :]
    tl.store(optrs, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, C, H, W = x.shape
        BC = B * C
        HW = H * W
        out = torch.empty_like(x)
        x2 = x.reshape(BC, H, W)
        out2 = out.reshape(BC, H, W)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (BC, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _tril_max_scale_kernel[grid](
            x2, out2, self.scaling_factor,
            H, W, HW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
