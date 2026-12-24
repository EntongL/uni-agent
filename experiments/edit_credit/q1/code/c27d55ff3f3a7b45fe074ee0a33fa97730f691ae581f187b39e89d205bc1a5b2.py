import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leaky_elu_kernel(
    x_ptr,
    out_ptr,
    H, W,
    NW,
    KH, KW,
    C,
    NH_NW,
    NEG_SLOPE: tl.constexpr,
):
    w = tl.program_id(0)
    h = tl.program_id(1)
    nc = tl.program_id(2)
    n = nc // C
    c = nc - n * C

    xbase = c * (H * W) + n * (H * W)
    m = -3.4028234663852886e38
    for row in range(KH):
        for col in range(KW):
            i = h * KH + row
            j = w * KW + col
            v = tl.load(x_ptr + xbase + i * W + j)
            m = tl.maximum(m, v)

    m = tl.where(m > 0.0, m, NEG_SLOPE * m)
    m = tl.where(m > 0.0, m, tl.exp(m) - 1.0)

    oidx = nc * NH_NW + h * NW + w
    tl.store(out_ptr + oidx, m)


def _maxpool2d_leaky_elu(x, kernel_size):
    B, C, H, W = x.shape
    if isinstance(kernel_size, (tuple, list)):
        KH, KW = int(kernel_size[0]), int(kernel_size[1])
    else:
        KH = KW = int(kernel_size)

    NH = H - KH + 1
    NW = W - KW + 1
    if NH <= 0 or NW <= 0:
        return x

    out = torch.empty((B, C, NH, NW), device=x.device, dtype=x.dtype)
    NEG_SLOPE = 0.01  # nn.LeakyReLU default negative_slope
    NH_NW = NH * NW

    grid = (NW, NH, B * C)
    _maxpool2d_leaky_elu_kernel[grid](
        x, out,
        H, W,
        NW,
        KH, KW,
        C,
        NH_NW,
        NEG_SLOPE=NEG_SLOPE,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x):
        return _maxpool2d_leaky_elu(x, self.kernel_size)
