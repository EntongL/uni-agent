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
    NCHUNK,
    NEG_SLOPE: tl.constexpr,
    LOG2E: tl.constexpr,
):
    h = tl.program_id(0)
    w = tl.program_id(1)
    ncs0 = tl.program_id(2) * NCHUNK
    ncc = tl.arange(0, NCHUNK)
    ncs = ncs0 + ncc
    n = ncs // C
    c = ncs - n * C

    xbase = c * (H * W) + n * (H * W)
    m = -3.4028234663852886e38
    r = -3.4028234663852886e38
    for k in range(KH * KW):
        row = k // KW
        col = k - row * KW
        i = h * KH + row
        j = w * KW + col
        v = tl.load(x_ptr + xbase + i * W + j)
        r = tl.maximum(r, v)
        m = tl.maximum(m, r)

    m = NEG_SLOPE * m
    e = tl.exp2(-m * LOG2E)
    out = m - (1.0 - e)

    oidx = ncs * (NH * NW) + h * NW + w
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

    BC = B * C
    out = torch.empty((C, B, NH, NW), device=x.device, dtype=x.dtype)
    NEG_SLOPE = 0.01  # nn.LeakyReLU default negative_slope
    LOG2E = 1.4426950408889634

    # Keep total programs = NH*NW*nchunks*NCHUNK within the 65535/coreDim limit.
    nchunk = 1
    while nchunk < BC and NH * NW * (nchunk + 1) * 2048 <= 65535:
        nchunk += 1
    NCHUNK = (BC + nchunk - 1) // nchunk
    NCHUNK = min(NCHUNK, 2048)
    nchunks = (BC + NCHUNK - 1) // NCHUNK

    grid = (NH, NW, nchunks)
    _maxpool2d_leaky_elu_kernel[grid](
        x, out,
        H, W,
        NH, NW,
        KH, KW,
        C,
        NCHUNK,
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
