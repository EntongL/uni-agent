import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leaky_elu_kernel(
    x_ptr,
    out_ptr,
    H, W,
    NH, NW,
    KH, KW,
    C,
    NEG_SLOPE: tl.constexpr,
    LOG2E: tl.constexpr,
):
    h = tl.program_id(0)
    w = tl.program_id(1)
    nc = tl.program_id(2)
    n = nc // C
    c = nc - n * C

    xbase = c * (H * W) + n * (H * W)
    for k in range(KH * KW):
        row = k // KW
        col = k - row * KW
        i = h * KH + row
        j = w * KW + col
        v = tl.load(x_ptr + xbase + i * W + j)
        if row == 0:
            if col == 0:
                m = v
            else:
                m = tl.maximum(m, v)
        else:
            if col == 0:
                r = v
            else:
                r = tl.maximum(r, v)
            m = tl.maximum(m, r)

    m = NEG_SLOPE * m
    e = tl.exp2(-m * LOG2E)
    out = m - (1.0 - e)

    oidx = nc * (NH * NW) + h * NW + w
    tl.store(out_ptr + oidx, out)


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

    out = torch.empty((C, B, NH, NW), device=x.device, dtype=x.dtype)
    NEG_SLOPE = 0.01  # nn.LeakyReLU default negative_slope
    LOG2E = 1.4426950408889634

    grid = (NH, NW, B * C)
    _maxpool2d_leaky_elu_kernel[grid](
        x, out,
        H, W,
        NH, NW,
        KH, KW,
        C,
        NEG_SLOPE=NEG_SLOPE,
        LOG2E=LOG2E,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x):
        return _maxpool2d_leaky_elu(x, self.kernel_size)
