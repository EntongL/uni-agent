import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(X, Bias, Out, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0)
    # x has shape (B, 2C, H, W); split along dim=1 (the 64 features)
    # linear index: ((b * 64 + f) * H + h) * W + w
    # first half: f in [0, C), second half: f in [C, 2C)
    # C = 32, H = 32, W = 32
    H = 32
    W = 32
    C = 32
    # decompose
    w = offs % W
    rem = offs // W
    h = rem % H
    rem2 = rem // H
    f = rem2 % 64
    b = rem2 // 64
    is_first = f < C
    f_first = tl.where(is_first, f, f - C)
    # first half index: ((b * 64 + f_first) * H + h) * W + w
    first_idx = ((b * 64 + f_first) * H + h) * W + w
    x_first = tl.load(X + first_idx, mask=mask, other=0.0)
    x_second = tl.load(X + (first_idx + C * H * W), mask=mask, other=0.0)
    # GLU: x_first * sigmoid(x_second)
    glu = x_first * tl.sigmoid(x_second)
    # fmod by 2.0
    y = tl.fmod(glu, 2.0)
    # add bias: bias shape (C, H, W)
    bias_idx = (f_first * H + h) * W + w
    bias = tl.load(Bias + bias_idx, mask=mask, other=0.0)
    y = y + bias
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        grid = (256,)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, total, BLOCK=512, num_warps=4)
        return out
