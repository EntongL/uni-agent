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
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    total_x = B * C * H * W
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_x

    # Compute (b, c, h, w) from flat index
    w = offsets % W
    h = (offsets // W) % H
    c = (offsets // (H * W)) % C
    b = offsets // (C * H * W)

    # Load x
    x_offset = b * x_stride_b + c * x_stride_c + h * x_stride_h + w * x_stride_w
    x_val = tl.load(x_ptr + x_offset, mask=mask)

    # Load condition (broadcast over c)
    # condition shape: (B, 1, H, W), strides: cond_stride_b for B, cond_stride_h for H, cond_stride_w for W
    cond_offset = b * cond_stride_b + h * cond_stride_h + w * cond_stride_w
    cond_val = tl.load(cond_ptr + cond_offset, mask=mask)

    # Compute sigmoid(condition)
    cond_sig = tl.sigmoid(cond_val)

    # Compute silu(x) = x * sigmoid(x)
    x_silu = x_val * tl.sigmoid(x_val)

    # Where condition > 0.5, keep silu(x), else 0
    result = tl.where(cond_sig > 0.5, x_silu, tl.zeros_like(x_silu))

    # Store
    out_offset = b * x_stride_b + c * x_stride_c + h * x_stride_h + w * x_stride_w
    tl.store(out_ptr + out_offset, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()
        self.condition_channels = condition_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x, condition):
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        total_x = B * C * H * W
        grid = (triton.cdiv(total_x, BLOCK_SIZE),)

        # condition shape: (B, 1, H, W)
        # We need strides for B dim, H dim, W dim (skip channel dim which is size 1)
        cond_s_b = condition.stride(0)
        cond_s_h = condition.stride(2)
        cond_s_w = condition.stride(3)

        _sigmoid_silu_where_kernel[grid](
            x, condition, out,
            B, C, H, W,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            cond_s_b, cond_s_h, cond_s_w,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
