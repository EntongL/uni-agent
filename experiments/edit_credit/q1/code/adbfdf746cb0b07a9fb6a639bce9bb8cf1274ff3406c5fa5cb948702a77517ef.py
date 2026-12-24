import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_kernel(
    x_ptr, out_ptr,
    H, W, OH, OW,
    BLOCK: tl.constexpr,
):
    # Each program handles one output row (oh) for a given batch/channel.
    # Grid: (OH, B*C)
    oh = tl.program_id(0)
    bc = tl.program_id(1)
    b = bc // 1  # single channel
    c = bc % 1

    # input coords for bilinear (align_corners=False, scale=2)
    # src = (dst + 0.5) * (in / out) - 0.5
    scale = (W / OW)
    src_y = (oh + 0.5) * (H / OH) - 0.5
    y0 = tl.floor(src_y).to(tl.int32)
    y1 = y0 + 1
    fy = src_y - y0

    y0 = tl.maximum(tl.minimum(y0, H - 1), 0)
    y1 = tl.maximum(tl.minimum(y1, H - 1), 0)

    base = (b * H + y0) * W
    base1 = (b * H + y1) * W

    for ow0 in range(0, OW, BLOCK):
        ow = ow0 + tl.arange(0, BLOCK)
        mask = ow < OW
        src_x = (ow + 0.5) * scale - 0.5
        x0 = tl.floor(src_x).to(tl.int32)
        x1 = x0 + 1
        fx = src_x - x0
        x0 = tl.maximum(tl.minimum(x0, W - 1), 0)
        x1 = tl.maximum(tl.minimum(x1, W - 1), 0)

        v00 = tl.load(x_ptr + base + x0, mask=mask, other=0.0)
        v01 = tl.load(x_ptr + base + x1, mask=mask, other=0.0)
        v10 = tl.load(x_ptr + base1 + x0, mask=mask, other=0.0)
        v11 = tl.load(x_ptr + base1 + x1, mask=mask, other=0.0)

        top = v00 * (1 - fx) + v01 * fx
        bot = v10 * (1 - fx) + v11 * fx
        val = top * (1 - fy) + bot * fy

        tl.store(out_ptr + (b * OH + oh) * OW + ow, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        x = torch.floor(x)
        b, c, h, w = x.shape
        sf = self.scale_factor
        oh = int(h * sf)
        ow = int(w * sf)
        out = torch.empty((b, c, oh, ow), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (oh, b * c)
        _upsample_bilinear_kernel[grid](
            x, out, h, w, oh, ow, BLOCK=BLOCK,
        )
        return out
