import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_silu_where_kernel(
    x_ptr, cond_ptr, out_ptr,
    M,  # total elements in x: B*C*H*W
    C,  # in_channels
    HW,  # H*W
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < M

    # Load x values
    x_vals = tl.load(x_ptr + offsets, mask=mask)

    # Compute SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x_vals / (1.0 + tl.exp(-x_vals))

    # Compute condition index: for flat index i in x (B,C,H,W layout)
    # b = i // (C * HW), hw = i % HW
    # cond_flat = b * HW + hw
    b_idx = offsets // (C * HW)
    hw_idx = offsets % HW
    cond_flat = b_idx * HW + hw_idx

    # Load condition (raw, before sigmoid)
    cond_vals = tl.load(cond_ptr + cond_flat, mask=mask)

    # sigmoid(condition) > 0.5  <=>  condition > 0
    # But let's compute sigmoid explicitly to match reference
    cond_sigmoid = 1.0 / (1.0 + tl.exp(-cond_vals))
    cond_mask = cond_sigmoid > 0.5

    # Where condition > 0.5, keep silu_x; else 0
    result = tl.where(cond_mask, silu_x, 0.0)

    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()

    def forward(self, x, condition):
        B, C, H, W = x.shape
        HW = H * W
        M = B * C * HW
        x_flat = x.contiguous().view(-1)
        cond_flat = condition.contiguous().view(-1)  # B * 1 * HW = B * HW
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _sigmoid_silu_where_kernel[grid](
            x_flat, cond_flat, out,
            M, C, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view(B, C, H, W)
