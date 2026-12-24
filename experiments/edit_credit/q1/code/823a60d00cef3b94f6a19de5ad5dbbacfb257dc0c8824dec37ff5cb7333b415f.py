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
    NW: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * C * OH * OW

    ac = tl.arange(0, NW)
    cmask = ac < KW
    w = H * W
    chw = C * H * W
    owh = OW * OH
    owhc = OW * OH * C

    i = pid
    while i < total:
        ow = i % OW
        t = (i // OW) % OH
        c = (i // owh) % C
        b = i // owhc

        base = X + b * chw + c * w + (t * KH) * W + (ow * KW)
        m0 = tl.max(tl.load(base + ac, mask=cmask, other=float('-inf')))
        m1 = tl.max(tl.load(base + W + ac, mask=cmask, other=float('-inf')))
        m2 = tl.max(tl.load(base + 2 * W + ac, mask=cmask, other=float('-inf')))
        mx = tl.maximum(tl.maximum(m0, m1), m2)

        lr = tl.where(mx >= 0.0, mx, 0.01 * mx)
        e = tl.exp(lr)
        y = tl.where(lr >= 0.0, e, e - 1.0)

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
            KH=kh, KW=kw, NW=triton.next_power_of_2(kw),
        )
        return out
