import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _sigmoid_silu_where_kernel(X_ptr, COND_ptr, OUT_ptr,
                               B, C, H, W,
                               HW,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    total = B * C * H * W
    mask = offsets < total

    # x is (B, C, H, W) row-major flattened
    # offset i -> b = i // (C*HW), hw = i % HW
    bc = offsets // HW
    b = bc // C
    hw = offsets % HW

    # condition is (B, 1, H, W) flattened: index = b * HW + hw
    cond_idx = b * HW + hw

    x_val = tl.load(X_ptr + offsets, mask=mask)
    cond_val = tl.load(COND_ptr + cond_idx, mask=mask)

    # sigmoid(condition)
    cond_sig = 1.0 / (1.0 + tl.exp(-cond_val))

    # silu(x) = x * sigmoid(x)
    x_silu = x_val * (1.0 / (1.0 + tl.exp(-x_val)))

    # where(cond_sig > 0.5, x_silu, 0)
    result = tl.where(cond_sig > 0.5, x_silu, 0.0)

    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()
        self.condition_channels = condition_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x, condition):
        B, C, H, W = x.shape
        HW = H * W
        x_flat = x.contiguous().view(-1)
        cond_flat = condition.contiguous().view(-1)
        out_flat = torch.empty_like(x_flat)

        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _sigmoid_silu_where_kernel[grid](
            x_flat, cond_flat, out_flat,
            B, C, H, W,
            HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.view(B, C, H, W)
