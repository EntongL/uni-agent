import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_max_scale_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    SF,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    w = offs % W
    hw = offs // W
    h = hw % H
    bc = hw // H
    c = bc % C
    b = bc // C

    rmask = mask & (h <= w)

    # flat offset: ((b*C + c)*H + h)*W + w  == bc*H*W + h*W + w
    flat = (bc * H + h) * W + w

    x = tl.load(x_ptr + flat, mask=rmask, other=0.0)
    res = tl.where(rmask, x * SF, 0.0)
    tl.store(out_ptr + flat, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, scaling_factor):
        super().__init__()
        self.in_channels = in_channels
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        SF = self.scaling_factor
        BLOCK_SIZE = 256
        total = B * C * H * W
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tril_max_scale_kernel[grid](
            x, out, B, C, H, W, SF, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
