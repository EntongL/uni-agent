import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_as(x):
    # Abramowitz & Stegun 7.1.26 approximation of erf(x).
    #   erf(x) ~= sign(x) * (1 - exp(-x^2) * P(|x|))
    # Max absolute error ~1.5e-7, comfortably within atol=1e-5.
    t = tl.where(x >= 0, x, -x)
    t2 = t * t
    p = 1.0 + t * (0.254829592 + t * (-0.284496336 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    e = tl.exp(-t2)
    val = 1.0 - e * p
    return tl.where(x >= 0, val, -val)


@triton.jit
def _prelu_erf_kernel(X, W, OUT, HW, BLOCK_SIZE: tl.constexpr):
    # One program handles one channel's contiguous HW slice.
    c = tl.program_id(0)
    pid = tl.program_id(1)
    base = c * HW
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(X + base + offs, mask=mask)
    w = tl.load(W + c)
    y = tl.where(x > 0, x, w * x)
    y = _erf_as(y)
    tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels
        # Match nn.PReLU(num_channels) default weight init (constant 0.25).
        self.weight = nn.Parameter(torch.full((num_channels,), 0.25))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (C, triton.cdiv(HW, BLOCK_SIZE))
        _prelu_erf_kernel[grid](x, self.weight, out, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
