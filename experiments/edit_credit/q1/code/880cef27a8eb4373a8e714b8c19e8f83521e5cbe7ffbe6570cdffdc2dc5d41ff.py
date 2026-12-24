import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# asin(x) for x in [-1,1] via reduction to [-pi/4,pi/4] then odd polynomial.
# acos(x) = pi/2 - asin(x).  Uses only tl.sqrt/tl.rsqrt/tl.abs/tl.where (present
# in this build); tl.acos is unavailable on the remote triton.language module.
@triton.jit
def _acos_kernel(xp, yp, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(xp + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)

    # asin(x) via: asin(x) = sign(x)*asin(|x|)
    # For |x| <= 0.7071 (sqrt(1/2)): direct series on |x|.
    # Otherwise use identity asin(x) = pi/2 - asin(sqrt(1 - x^2)) with |x|>0.7071.
    ax = tl.abs(x)
    # threshold: asin(0.7071) = pi/4
    t = tl.sqrt(1.0 / 2.0)

    # direct odd polynomial for asin on [0, t]: asin(x) = sum c_k x^(2k+1)
    # Coefficients (k=0..7) for asin Taylor at 0, convergent for |x|<=1 (cond 0.5).
    # asin(x) = x + x^3/6 + 3x^5/40 + 5x^7/112 + 35x^9/1152 + 63x^11/2816
    #          + 231x^13/13312 + 143x^15/10240
    # Evaluate with Horner on x2 = x*x, factoring x:
    # asin(x) = x * (c0 + c1 x2 + c2 x2^2 + ...)
    x2 = ax * ax
    # coefficients c0..c7 (constant term first in the inner poly after factoring x)
    c0 = 1.0
    c1 = 1.0 / 6.0
    c2 = 3.0 / 40.0
    c3 = 5.0 / 112.0
    c4 = 35.0 / 1152.0
    c5 = 63.0 / 2816.0
    c6 = 231.0 / 13312.0
    c7 = 143.0 / 10240.0
    # Horner
    inner = c7
    inner = inner * x2 + c6
    inner = inner * x2 + c5
    inner = inner * x2 + c4
    inner = inner * x2 + c3
    inner = inner * x2 + c2
    inner = inner * x2 + c1
    inner = inner * x2 + c0
    asin_direct = ax * inner

    # For |x| > t: asin(x) = pi/2 - asin(sqrt(1 - x^2)); here sqrt(1-x^2) < t.
    # But the same polynomial must be applied to sqrt(1-x^2); approximate via
    # a second evaluation is not needed: instead we reduce and reuse a small
    # correction. We compute asin_small = asin(sqrt(1 - x^2)) with same poly.
    r = tl.sqrt(tl.maximum(1.0 - x2, 0.0))
    r2 = r * r
    inner2 = c7
    inner2 = inner2 * r2 + c6
    inner2 = inner2 * r2 + c5
    inner2 = inner2 * r2 + c4
    inner2 = inner2 * r2 + c3
    inner2 = inner2 * r2 + c2
    inner2 = inner2 * r2 + c1
    inner2 = inner2 * r2 + c0
    asin_small = r * inner2
    asin_large = (3.14159265358979323846 / 2.0) - asin_small

    asin_abs = tl.where(ax <= t, asin_direct, asin_large)
    asin = tl.where(x < 0, -asin_abs, asin_abs)

    acos = (3.14159265358979323846 / 2.0) - asin
    tl.store(yp + offs, acos, mask=mask)


def _acos(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    N = x.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    _acos_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.empty(out_channels))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = 1.0 / (in_channels * kernel_size * kernel_size) ** 0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        y = _acos(x)
        y = F.conv_transpose2d(
            y,
            self.weight,
            self.bias,
            stride=(self.stride, self.stride),
            padding=(self.padding, self.padding),
            output_padding=(self.output_padding, self.output_padding),
        )
        return y
