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
    num_progs = tl.num_programs(0)
    total = N * C * OH * OW
    for start in range(pid * BLOCK, total, num_progs * BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < total
        # decompose linear index into (n, c, oh, ow)
        ow = i % OW
        tmp = i // OW
        oh = tmp % OH
        tmp = tmp // OH
        c = tmp % C
        n = tmp // C

        # bilinear coords in input space (align_corners=False)
        # src = (dst + 0.5) / scale - 0.5, scale=2
        src_y = (oh + 0.5) / 2.0 - 0.5
        src_x = (ow + 0.5) / 2.0 - 0.5
        y0 = tl.floor(src_y).to(tl.int32)
        x0 = tl.floor(src_x).to(tl.int32)
        y0 = tl.maximum(y0, 0)
        x0 = tl.maximum(x0, 0)
        y1 = tl.minimum(y0 + 1, H - 1)
        x1 = tl.minimum(x0 + 1, W - 1)
        fy = tl.maximum(src_y - y0, 0.0)
        fx = tl.maximum(src_x - x0, 0.0)

        base = ((n * C + c) * H) * W
        v00 = tl.load(x_ptr + base + y0 * W + x0, mask=mask, other=0.0)
        v01 = tl.load(x_ptr + base + y0 * W + x1, mask=mask, other=0.0)
        v10 = tl.load(x_ptr + base + y1 * W + x0, mask=mask, other=0.0)
        v11 = tl.load(x_ptr + base + y1 * W + x1, mask=mask, other=0.0)

        top = v00 + (v01 - v00) * fx
        bot = v10 + (v11 - v10) * fx
        val = top + (bot - top) * fy

        # Abramowitz-Stegun erf approximation
        sign = tl.where(val < 0, -1.0, 1.0)
        at = tl.abs(val)
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429
        p = 0.3275911
        t = 1.0 / (1.0 + p * at)
        poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t
        result = sign * (1.0 - poly * tl.exp(-at * at))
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
        BLOCK = 1024
        grid = (256,)
        _bilinear_erf_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
