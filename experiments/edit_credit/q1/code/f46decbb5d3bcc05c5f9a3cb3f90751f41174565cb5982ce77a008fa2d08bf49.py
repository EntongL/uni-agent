import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, BIAS, OUT,
                           H, W,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    nwb = tl.cdiv(W, BLOCK_W)
    hw = pid // nwb
    wb = pid % nwb

    h = hw * BLOCK_H + tl.arange(0, BLOCK_H)
    w = wb * BLOCK_W + tl.arange(0, BLOCK_W)

    x_ptrs = X + h[:, None] * W + w[None, :]
    mask = (h[:, None] < H) & (w[None, :] < W)
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # nn.GELU() default is exact: 0.5*x*(1+erf(x/sqrt(2)))
    gelu = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440))

    triu = (h[:, None] <= w[None, :])
    x = tl.where(triu, gelu, 0.0)

    b = tl.load(BIAS + h)
    x = x + b[:, None]

    tl.store(OUT + h[:, None] * W + w[None, :], x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N, S, H, W = x.shape
        BH = 8
        BW = 32
        nwb = triton.cdiv(W, BW)
        grid = (N * S * triton.cdiv(H, BH) * nwb,)
        _triu_gelu_bias_kernel[grid](x, self.bias.reshape(-1), out, H, W,
                                     BLOCK_H=BH, BLOCK_W=BW)
        return out
