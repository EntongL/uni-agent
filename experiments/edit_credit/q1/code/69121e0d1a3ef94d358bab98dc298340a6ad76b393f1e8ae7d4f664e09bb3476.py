import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_kernel(x_ptr, bias_ptr, out_ptr,
                         B, C_half, H, W,
                         BLOCK_B: tl.constexpr,
                         BLOCK_C: tl.constexpr,
                         BLOCK_H: tl.constexpr,
                         BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    # x shape: (B, 2*C_half, H, W)
    # First half: x[b, c, h, w], second half: x[b, c + C_half, h, w]
    x_first_ptrs = x_ptr + offs_b[:, None, None, None] * (2 * C_half * H * W) \
                         + offs_c[None, :, None, None] * (H * W) \
                         + offs_h[None, None, :, None] * W \
                         + offs_w[None, None, None, :]
    x_second_ptrs = x_first_ptrs + C_half * H * W

    mask_b = offs_b < B
    mask_c = offs_c < C_half
    mask_h = offs_h < H
    mask_w = offs_w < W
    mask = mask_b[:, None, None, None] & mask_c[None, :, None, None] & mask_h[None, None, :, None] & mask_w[None, None, None, :]

    x_first = tl.load(x_first_ptrs, mask=mask, other=0.0)
    x_second = tl.load(x_second_ptrs, mask=mask, other=0.0)

    # GLU: first * sigmoid(second)
    sigmoid_second = tl.sigmoid(x_second)
    glu_out = x_first * sigmoid_second

    # abs
    glu_out = tl.abs(glu_out)

    # add bias: bias shape (C_half, 1, 1), broadcast over B, H, W
    bias_vals = tl.load(bias_ptr + offs_c)  # shape (BLOCK_C,)
    glu_out = glu_out + bias_vals[None, :, None, None]

    # output shape: (B, C_half, H, W)
    out_ptrs = out_ptr + offs_b[:, None, None, None] * (C_half * H * W) \
                       + offs_c[None, :, None, None] * (H * W) \
                       + offs_h[None, None, :, None] * W \
                       + offs_w[None, None, None, :]
    tl.store(out_ptrs, glu_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.C_half = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        C_half = self.C_half
        x = x.contiguous()
        out = torch.empty((B, C_half, H, W), device=x.device, dtype=x.dtype)

        BLOCK_B = 1
        BLOCK_C = 16
        BLOCK_H = 8
        BLOCK_W = 8

        grid = (triton.cdiv(B, BLOCK_B),
                triton.cdiv(C_half, BLOCK_C),
                triton.cdiv(H, BLOCK_H),
                triton.cdiv(W, BLOCK_W))

        _glu_abs_bias_kernel[grid](
            x, self.bias, out,
            B, C_half, H, W,
            BLOCK_B=BLOCK_B,
            BLOCK_C=BLOCK_C,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
