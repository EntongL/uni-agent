import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _sigmoid_silu_where_kernel(
    x_ptr, cond_ptr, out_ptr,
    B, C, H, W,
    x_total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < x_total

    # Decompose linear index into (b, c, h, w) for x of shape (B, C, H, W)
    w = offsets % W
    h = (offsets // W) % H
    c = (offsets // (W * H)) % C
    b = offsets // (C * W * H)

    # Condition shape is (B, 1, H, W), contiguous linear index: b*H*W + h*W + w
    cond_idx = b * (H * W) + h * W + w

    x_val = tl.load(x_ptr + offsets, mask=mask)
    cond_val = tl.load(cond_ptr + cond_idx, mask=mask)

    # SiLU(x) = x * sigmoid(x)
    silu_x = x_val * tl.sigmoid(x_val)

    # sigmoid(condition) > 0.5 gate
    sig_cond = tl.sigmoid(cond_val)

    result = tl.where(sig_cond > 0.5, silu_x, 0.0)

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()

    def forward(self, x, condition):
        B, C, H, W = x.shape
        x_total = B * C * H * W
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(x_total, BLOCK_SIZE),)

        _sigmoid_silu_where_kernel[grid](
            x, condition, out,
            B, C, H, W,
            x_total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
