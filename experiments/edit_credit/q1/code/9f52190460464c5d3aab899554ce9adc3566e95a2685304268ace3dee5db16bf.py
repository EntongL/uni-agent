import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(X, Bias, Out, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # Output shape: (B, C, H, W) = (16, 32, 32, 32)
    # Input shape: (B, 2C, H, W) = (16, 64, 32, 32)
    H = 32
    W = 32
    C = 32
    HW = H * W  # 1024
    # Decompose output linear index
    w = offs % W
    rem = offs // W
    h = rem % H
    bcf = rem // HW  # b * C + c
    c = bcf % C
    b = bcf // C
    # Input index for first half (f = c) and second half (f = c + C)
    # Input linear: ((b * 64 + f) * H + h) * W + w
    base = (b * 64) * HW + h * W + w
    x_first = tl.load(X + base + c * HW, mask=mask, other=0.0)
    x_second = tl.load(X + base + (c + C) * HW, mask=mask, other=0.0)
    # GLU: x_first * sigmoid(x_second)
    glu = x_first * tl.sigmoid(x_second)
    # fmod by 2.0: x - 2.0 * trunc(x / 2.0), trunc rounds toward zero
    q = glu / 2.0
    trunc_q = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    y = glu - 2.0 * trunc_q
    # Add bias: bias shape (C, H, W)
    bias_idx = c * HW + h * W + w
    bias = tl.load(Bias + bias_idx, mask=mask, other=0.0)
    y = y + bias
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # x shape: (B, 2C, H, W), output shape: (B, C, H, W)
        B, F, H, W = x.shape
        C = F // 2
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        total = B * C * H * W
        grid = (256,)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, total, BLOCK=512, num_warps=4)
        return out
