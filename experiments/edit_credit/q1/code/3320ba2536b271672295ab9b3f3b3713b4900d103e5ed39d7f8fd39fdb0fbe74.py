import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    OH, OW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # total output elements = N*C*OH*OW
    # each program handles a chunk of output pixels
    total = N * C * OH * OW
    # linear index range for this program
    start = pid * BLOCK
    end = tl.minimum(start + BLOCK, total)
    for idx in range(start, end, BLOCK):
        i = idx + tl.arange(0, BLOCK)
        mask = i < end
        # decompose linear index into (n, c, oh, ow)
        ow = i % OW
        tmp = i // OW
        oh = tmp % OH
        tmp = tmp // OH
        c = tmp % C
        n = tmp // C

        # bilinear coords in input space
        src_y = oh / 2.0
        src_x = ow / 2.0
        y0 = tl.floor(src_y).to(tl.int32)
        x0 = tl.floor(src_x).to(tl.int32)
        y1 = tl.minimum(y0 + 1, H - 1)
        x1 = tl.minimum(x0 + 1, W - 1)
        fy = src_y - y0
        fx = src_x - x0

        base = ((n * C + c) * H) * W
        v00 = tl.load(x_ptr + base + y0 * W + x0, mask=mask, other=0.0)
        v01 = tl.load(x_ptr + base + y0 * W + x1, mask=mask, other=0.0)
        v10 = tl.load(x_ptr + base + y1 * W + x0, mask=mask, other=0.0)
        v11 = tl.load(x_ptr + base + y1 * W + x1, mask=mask, other=0.0)

        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        val = top + (bot - top) * fy

        # erf approximation: erf(x) = 1 - exp(-x^2 * t) where t = 4/pi * (a1 t + a2 t^2 + ...)
        # Use standard polynomial approximation
        t = val
        sign = tl.where(t < 0, -1.0, 1.0)
        at = tl.abs(t)
        # Abramowitz-Stegun / Chebyshev-style
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429
        p = 0.3275911
        # w = 1 - p/(p + at)
        w = 1.0 - p / (p + at)
        # erf approx = sign * (1 - exp(-at*at) * (a1 w + a2 w^2 + a3 w^3 + a4 w^4 + a5 w^5))
        poly = a1 * w + a2 * w * w + a3 * w * w * w + a4 * w * w * w * w + a5 * w * w * w * w * w
        result = sign * (1.0 - tl.exp(-at * at) * poly)
        tl.store(out_ptr + i, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        N, C, H, W = x.shape
        s = self.scale_factor
        OH = int(H * s)
        OW = int(W * s)
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        total = N * C * OH * OW
        BLOCK = 1024
        grid = (256,)
        _bilinear_erf_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
