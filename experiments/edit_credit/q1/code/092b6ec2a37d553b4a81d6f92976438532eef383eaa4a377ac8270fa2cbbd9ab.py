import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_silu_where_kernel(
    x_ptr, cond_ptr, out_ptr,
    B, C, H, W,
    x_stride_b, x_stride_c, x_stride_h, x_stride_w,
    cond_stride_b, cond_stride_h, cond_stride_w,
    BLOCK_B: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # x shape: (B, C, H, W)
    # Build 4D index: for each (b, c, h, w)
    # x_ptr + b*x_stride_b + c*x_stride_c + h*x_stride_h + w*x_stride_w
    x_offsets = (
        offs_b[:, None, None, None] * x_stride_b +
        offs_c[None, :, None, None] * x_stride_c +
        offs_h[None, None, :, None] * x_stride_h +
        offs_w[None, None, None, :] * x_stride_w
    )
    x_mask = (
        (offs_b[:, None, None, None] < B) &
        (offs_c[None, :, None, None] < C) &
        (offs_h[None, None, :, None] < H) &
        (offs_w[None, None, None, :] < W)
    )

    x_vals = tl.load(x_ptr + x_offsets, mask=x_mask, other=0.0)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x_vals * tl.sigmoid(x_vals)

    # condition shape: (B, 1, H, W) -> broadcast over C
    # cond_ptr + b*cond_stride_b + h*cond_stride_h + w*cond_stride_w
    # We need cond for each (b, h, w), broadcast over c
    cond_offsets_2d = (
        offs_b[:, None] * cond_stride_b +
        offs_h[None, :] * cond_stride_h
    )
    # Actually cond is (B, 1, H, W), so for each (b, h, w) we load cond[b, 0, h, w]
    # Let's load cond as (BLOCK_B, BLOCK_H, BLOCK_W)
    cond_off_b = offs_b[:, None, None] * cond_stride_b
    cond_off_h = offs_h[None, :, None] * cond_stride_h
    cond_off_w = offs_w[None, None, :] * cond_stride_w
    cond_offsets = cond_off_b + cond_off_h + cond_off_w

    cond_mask = (
        (offs_b[:, None, None] < B) &
        (offs_h[None, :, None] < H) &
        (offs_w[None, None, :] < W)
    )

    cond_vals = tl.load(cond_ptr + cond_offsets, mask=cond_mask, other=0.0)
    # sigmoid(condition)
    sig_cond = tl.sigmoid(cond_vals)  # (BLOCK_B, BLOCK_H, BLOCK_W)
    # Broadcast to (BLOCK_B, BLOCK_C, BLOCK_H, BLOCK_W)
    mask_gt = (sig_cond[:, None, :, :] > 0.5)  # (BLOCK_B, 1, BLOCK_H, BLOCK_W) -> broadcast

    # Where condition > 0.5, keep silu_x, else 0
    result = tl.where(mask_gt, silu_x, tl.zeros_like(silu_x))

    out_offsets = x_offsets  # same layout as x
    tl.store(out_ptr + out_offsets, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()

    def forward(self, x, condition):
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        # Choose block sizes
        BLOCK_B = 1
        BLOCK_C = min(C, 4)
        BLOCK_H = min(H, 8)
        BLOCK_W = min(W, 8)

        grid = (
            triton.cdiv(B, BLOCK_B),
            triton.cdiv(C, BLOCK_C),
            triton.cdiv(H, BLOCK_H),
            triton.cdiv(W, BLOCK_W),
        )

        _sigmoid_silu_where_kernel[grid](
            x, condition, out,
            B, C, H, W,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            condition.stride(0), condition.stride(2), condition.stride(3),
            BLOCK_B=BLOCK_B,
            BLOCK_C=BLOCK_C,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
