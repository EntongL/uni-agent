import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_eq_kernel(x_ptr, out_ptr,
                        N, C, H, W, OH, OW,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * OH * OW
    mask = offs < total

    # Decompose linear index into (n, c, oh, ow).
    ow = offs % OW
    tmp = offs // OW
    oh = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C

    # Bilinear source coordinates (align_corners=False), matching F.interpolate.
    src_y = (oh + 0.5).to(tl.float32) * (H / OH) - 0.5
    src_x = (ow + 0.5).to(tl.float32) * (W / OW) - 0.5

    y0 = tl.floor(src_y).to(tl.int32)
    x0 = tl.floor(src_x).to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1
    y0c = tl.maximum(tl.minimum(y0, H - 1), 0)
    y1c = tl.maximum(tl.minimum(y1, H - 1), 0)
    x0c = tl.maximum(tl.minimum(x0, W - 1), 0)
    x1c = tl.maximum(tl.minimum(x1, W - 1), 0)

    wy = src_y - y0
    wx = src_x - x0

    base = ((n * C + c) * H) * W
    v00 = tl.load(x_ptr + base + y0c * W + x0c, mask=mask, other=0.0)
    v01 = tl.load(x_ptr + base + y0c * W + x1c, mask=mask, other=0.0)
    v10 = tl.load(x_ptr + base + y1c * W + x0c, mask=mask, other=0.0)
    v11 = tl.load(x_ptr + base + y1c * W + x1c, mask=mask, other=0.0)

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    val = top * (1.0 - wy) + bot * wy

    # torch.eq(x, x): True for every finite float (input is torch.randn).
    res = (val == val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        s = self.scale_factor
        OH = int(H * s)
        OW = int(W * s)
        out = torch.empty((N, C, OH, OW), dtype=torch.bool, device=x.device)
        total = N * C * OH * OW
        if total > 0:
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _bilinear_eq_kernel[grid](x, out, N, C, H, W, OH, OW,
                                      BLOCK_SIZE=BLOCK_SIZE)
        return out
