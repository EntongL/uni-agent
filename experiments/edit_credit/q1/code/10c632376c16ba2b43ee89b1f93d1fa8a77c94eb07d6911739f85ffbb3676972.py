import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, Bias, Out,
                           B, C, H, W,
                           BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * H)
    rem = pid % (C * H)
    c = rem // H
    h0 = rem % H

    w0 = tl.arange(0, BN)
    mask_w = w0 < W
    h_rows = h0 + tl.arange(0, BM)
    mask_h = h_rows < H
    mask = mask_h[:, None] & mask_w[None, :]

    base = ((b * C + c) * H + h_rows)[:, None] * W + w0[None, :]
    x_ptrs = X + base
    xv = tl.load(x_ptrs, mask=mask, other=0.0)

    # triu: keep w >= h (row index h = h0 + arange)
    triu_mask = (w0[None, :] >= (h0 + tl.arange(0, BM))[:, None])
    xv = tl.where(triu_mask & mask, xv, 0.0)

    # GELU tanh approximation (torch.nn.GELU() default):
    # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c0 = 0.7978845608028654
    c3 = 0.044715
    inner = c0 * (xv + c3 * xv * xv * xv)
    tanh_v = tl.exp(2.0 * inner)
    tanh_v = (tanh_v - 1.0) / (tanh_v + 1.0)
    xg = 0.5 * xv * (1.0 + tanh_v)

    biasv = tl.load(Bias + c)
    out = xg + biasv

    out_ptrs = Out + base
    tl.store(out_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BM = 32
        BN = 32
        h_tiles = (H + BM - 1) // BM
        grid = (B * C * h_tiles,)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, B, C, H, W, BM=BM, BN=BN)
        return out
