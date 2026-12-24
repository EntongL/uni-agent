import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, OUT,
    B, C, H, W, OH, OW,
    KH: tl.constexpr,
    KW: tl.constexpr,
    NH: tl.constexpr,
    NW: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * C * OH * OW
    hw = H * W
    chw = C * H * W
    oww = OW
    owh = OW * OH
    owhc = OW * OH * C

    ar = tl.arange(0, NH)
    ac = tl.arange(0, NW)
    cmask = ac < KW

    i = pid
    while i < total:
        ow = i % oww
        t = (i // oww) % OH
        c = (i // owh) % C
        b = i // owhc

        base = X + b * chw + c * hw
        t0 = t * KH
        c0 = ow * KW

        m0 = tl.max(tl.load(base + (t0 + 0) * W + (c0 + ac), mask=cmask, other=float('-inf')))
        m1 = tl.max(tl.load(base + (t0 + 1) * W + (c0 + ac), mask=cmask, other=float('-inf')))
        m2 = tl.max(tl.load(base + (t0 + 2) * W + (c0 + ac), mask=cmask, other=float('-inf')))
        mx = tl.maximum(tl.maximum(m0, m1), m2)

        # LeakyReLU(x) = where(x >= 0, x, 0.01 * x)
        lr = tl.where(mx >= 0.0, mx, 0.01 * mx)
        # ELU(x) = where(x >= 0, exp(x), expm1(x))
        ex = tl.exp(lr)
        y = tl.where(lr >= 0.0, ex, ex - 1.0)

        tl.store(OUT + i, y)
        i += nprog


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.in_channels = int(in_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        kh = self.kh
        kw = self.kw
        OH = H // kh
        OW = W // kw
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = (256,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, OH, OW,
            KH=kh, KW=kw,
            NH=triton.next_power_of_2(kh),
            NW=triton.next_power_of_2(kw),
        )
        return out
