import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, BIAS, OUT,
                           S, H, W,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # tile index (s, hi, wb) over (S, cdiv(H,BH), cdiv(W,BW))
    nwb = tl.cdiv(W, BLOCK_W)
    nwh = nwb * tl.cdiv(H, BLOCK_H)
    s0 = tl.program_id(0) // nwh
    rem = tl.program_id(0) % nwh
    hi = rem // nwb
    wb = rem % nwb

    h0 = hi * BLOCK_H
    h = h0 + tl.arange(0, BLOCK_H)
    w = wb * BLOCK_W + tl.arange(0, BLOCK_W)

    x_ptrs = X + h[:, None] * W + w[None, :]
    mask = (h[:, None] < H) & (w[None, :] < W)
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # nn.GELU() default is exact: 0.5*x*(1+erf(x/sqrt(2)))
    gelu = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440))

    triu = (h[:, None] <= w[None, :])
    x = tl.where(triu, gelu, 0.0)

    # bias broadcast shape (S,1,1): elementwise index bias[s0,1,1] = bias_flat[s0*H + h]
    b = tl.load(BIAS + s0 * H + h)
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
        grid = (N * S * triton.cdiv(H, BH) * triton.cdiv(W, BW),)
        _triu_gelu_bias_kernel[grid](x, self.bias, out, S, H, W,
                                     BLOCK_H=BH, BLOCK_W=BW)
        return out
