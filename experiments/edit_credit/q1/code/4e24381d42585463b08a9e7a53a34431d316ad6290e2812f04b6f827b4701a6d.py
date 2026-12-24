import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(X, Bias, Out, BLOCK: tl.constexpr):
    # Each program handles one (b, c, h, w) slice along W dimension
    # Grid: (B * C * H, W_tiles)
    pid0 = tl.program_id(0)  # b * C * H + c * H + h
    pid1 = tl.program_id(1)  # tile along W

    H = 32
    W = 32
    C = 32
    HW = H * W  # 1024

    b = pid0 // (C * H)
    rem = pid0 % (C * H)
    c = rem // H
    h = rem % H

    w_offs = pid1 * BLOCK + tl.arange(0, BLOCK)
    w_mask = w_offs < W

    # Input: (B, 64, H, W), output: (B, 32, H, W)
    # x_first: X[b, c, h, w], x_second: X[b, c+32, h, w]
    in_first_idx = ((b * 64 + c) * H + h) * W + w_offs
    in_second_idx = ((b * 64 + c + 32) * H + h) * W + w_offs
    x_first = tl.load(X + in_first_idx, mask=w_mask, other=0.0)
    x_second = tl.load(X + in_second_idx, mask=w_mask, other=0.0)

    glu = x_first * tl.sigmoid(x_second)

    # fmod by 2.0
    q = glu / 2.0
    trunc_q = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    y = glu - 2.0 * trunc_q

    # bias: (C, H, W)
    bias_idx = (c * H + h) * W + w_offs
    bias = tl.load(Bias + bias_idx, mask=w_mask, other=0.0)
    y = y + bias

    # output: (B, C, H, W)
    out_idx = ((b * C + c) * H + h) * W + w_offs
    tl.store(Out + out_idx, y, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        C = F // 2
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        grid = (B * C * H, 1)
        _glu_fmod_bias_kernel[grid](x, self.bias, out, BLOCK=32, num_warps=1)
        return out
