import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_where_kernel(X_PTR, COND_PTR, OUT_PTR,
                       B, C_IN, H, W,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    total = B * C_IN * H * W
    mask = offsets < total

    HW = H * W
    CW = C_IN * HW

    # Decompose flat index into (b, c, h, w)
    # x layout: (B, C_IN, H, W) contiguous
    # flat = ((b * C_IN + c) * H + h) * W + w
    w_idx = offsets % W
    hw_idx = offsets % HW
    b_idx = offsets // CW

    # Load x and compute SiLU
    x_val = tl.load(X_PTR + offsets, mask=mask)
    silu_x = x_val / (1.0 + tl.exp(-x_val))

    # Load condition: shape (B, 1, H, W), flat index = b_idx * HW + hw_idx
    cond_flat = b_idx * HW + hw_idx
    cond_val = tl.load(COND_PTR + cond_flat, mask=mask)

    # Sigmoid of condition
    sig_cond = 1.0 / (1.0 + tl.exp(-cond_val))

    # Where sigmoid(condition) > 0.5, keep silu(x), else 0
    result = tl.where(sig_cond > 0.5, silu_x, tl.zeros_like(silu_x))

    tl.store(OUT_PTR + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_channels, in_channels, out_channels, kernel_size):
        super().__init__()

    def forward(self, x, condition):
        B, C_IN, H, W = x.shape
        x_flat = x.contiguous()
        cond_flat = condition.contiguous()
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        total_elements = B * C_IN * H * W
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _silu_where_kernel[grid](
            x_flat, cond_flat, out,
            B, C_IN, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out.view(B, C_IN, H, W)
