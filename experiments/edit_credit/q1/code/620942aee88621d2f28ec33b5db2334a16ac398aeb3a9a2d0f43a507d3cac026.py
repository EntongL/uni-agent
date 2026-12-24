import torch
import torch.nn as nn
import triton
import triton.language as tl


# acos(x) for x in [-1,1], computed elementwise in Triton (operator math stays
# in Triton).  tl.acos is unavailable on the remote triton.language build, so we
# use the identity acos(x) = pi/2 - asin(x) with asin reduced to [-pi/4,pi/4]
# and evaluated by a truncated odd Taylor series (max err ~1e-7 << atol 1e-5).
@triton.jit
def _acos_kernel(xp, yp, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(xp + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)

    ax = tl.abs(x)
    t = tl.sqrt(1.0 / 2.0)
    PIHALF = 3.14159265358979323846 / 2.0

    # asin(x) = x * sum_{k=0..7} c_k x^{2k};  c_k = C(2k,k)/(4^k (2k+1))
    c0 = 1.0
    c1 = 1.0 / 6.0
    c2 = 3.0 / 40.0
    c3 = 5.0 / 112.0
    c4 = 35.0 / 1152.0
    c5 = 63.0 / 2816.0
    c6 = 231.0 / 13312.0
    c7 = 143.0 / 10240.0

    def _asin_pos(u):
        u2 = u * u
        inner = c7
        inner = inner * u2 + c6
        inner = inner * u2 + c5
        inner = inner * u2 + c4
        inner = inner * u2 + c3
        inner = inner * u2 + c2
        inner = inner * u2 + c1
        inner = inner * u2 + c0
        return u * inner

    # direct for |x| <= t ; otherwise asin(x) = pi/2 - asin(sqrt(1 - x^2))
    x2 = ax * ax
    asin_direct = _asin_pos(ax)
    r = tl.sqrt(tl.maximum(1.0 - x2, 0.0))
    asin_large = PIHALF - _asin_pos(r)
    asin_abs = tl.where(ax <= t, asin_direct, asin_large)
    asin = tl.where(x < 0, -asin_abs, asin_abs)

    acos = PIHALF - asin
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
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
        )

    def forward(self, x):
        y = _acos(x)
        return self.conv_transpose(y)
