import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_clamp_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out = OH * OW
    n_in = H * W
    n_elem = B * C * n_out

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    # decompose flat output index
    ow = offs % OW
    rem = offs // OW
    oh = rem % OH
    rem2 = rem // OH
    c = rem2 % C
    b = rem2 // C

    # align to 0.5 pixel grid (align_corners=False)
    src_x = (ow + 0.5) * (W / OW) - 0.5
    src_y = (oh + 0.5) * (H / OH) - 0.5

    x0 = tl.floor(src_x).to(tl.int32)
    y0 = tl.floor(src_y).to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    wx = src_x - x0
    wy = src_y - y0

    x0c = tl.maximum(x0, 0)
    x1c = tl.minimum(x1, W - 1)
    y0c = tl.maximum(y0, 0)
    y1c = tl.minimum(y1, H - 1)

    base = (b * C + c) * n_in
    p00 = x_ptr + base + y0c * W + x0c
    p01 = x_ptr + base + y0c * W + x1c
    p10 = x_ptr + base + y1c * W + x0c
    p11 = x_ptr + base + y1c * W + x1c

    v00 = tl.load(p00, mask=mask, other=0.0)
    v01 = tl.load(p01, mask=mask, other=0.0)
    v10 = tl.load(p10, mask=mask, other=0.0)
    v11 = tl.load(p11, mask=mask, other=0.0)

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    val = top * (1.0 - wy) + bot * wy

    val = tl.minimum(val, 0.5)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        B, C, H, W = x.shape
        OH, OW = self.size
        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
        n_elem = B * C * OH * OW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _bilinear_clamp_kernel[grid](
            x, out, B, C, H, W, OH, OW, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
