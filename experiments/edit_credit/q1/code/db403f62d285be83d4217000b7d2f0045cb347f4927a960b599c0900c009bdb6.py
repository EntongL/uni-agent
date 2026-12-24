import torch
import torch.nn as nn
import triton
import triton.language as tl


# Match reference exactly:
#   x = torch.triu(x)            -> keep element iff col >= row on last two dims (h,w)
#   x = nn.GELU()(x)             -> exact erf GELU: 0.5*x*(1+erf(x/sqrt(2)))
#   x = x + self.bias            -> bias shape (S,1,1) broadcast over (H,W)
# triu is applied BEFORE gelu (reference order), then bias added.
@triton.jit
def _triu_gelu_bias_kernel(X, BIAS, OUT,
                           S, H, W,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    nwb = tl.cdiv(W, BLOCK_W)
    ncb = tl.cdiv(H, BLOCK_H)
    # pid layout: (s, h_block, w_block)
    wb = pid % nwb
    tmp = pid // nwb
    hb = tmp % ncb
    s = tmp // ncb

    h = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    w = wb * BLOCK_W + tl.arange(0, BLOCK_W)

    # spatial offset within this (s) channel plane
    p = h[:, None] * W + w[None, :]
    base = s * H * W
    mask = (h[:, None] < H) & (w[None, :] < W)

    x = tl.load(X + base + p, mask=mask, other=0.0)

    # triu: keep iff w >= h (upper triangle on (h,w))
    keep = (h[:, None] <= w[None, :])
    x = tl.where(keep, x, 0.0)

    # exact erf GELU
    x = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440))

    # bias[s,0,0] broadcast
    b = tl.load(BIAS + s)
    x = x + b

    tl.store(OUT + base + p, x, mask=mask)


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
