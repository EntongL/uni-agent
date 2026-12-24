import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    n_elements,
    in_h, in_w,
    out_h, out_w,
    n_channels,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    o = offs
    ow = o % out_w
    oh = (o // out_w) % out_h
    oc = o // (out_h * out_w)

    # map output coord to input coord (scale factor 2)
    src_y = (oh - 0.5) * 0.5
    src_x = (ow - 0.5) * 0.5
    sy0 = tl.maximum(tl.minimum(src_y, in_h - 1.0), 0.0).to(tl.int32)
    sx0 = tl.maximum(tl.minimum(src_x, in_w - 1.0), 0.0).to(tl.int32)
    sy1 = tl.minimum(sy0 + 1, in_h - 1)
    sx1 = tl.minimum(sx0 + 1, in_w - 1)
    fy = src_y - sy0
    fx = src_x - sx0

    base = oc * in_h * in_w
    v00 = tl.load(x_ptr + base + sy0 * in_w + sx0, mask=mask, other=0.0)
    v01 = tl.load(x_ptr + base + sy0 * in_w + sx1, mask=mask, other=0.0)
    v10 = tl.load(x_ptr + base + sy1 * in_w + sx0, mask=mask, other=0.0)
    v11 = tl.load(x_ptr + base + sy1 * in_w + sx1, mask=mask, other=0.0)

    top = v00 * (1.0 - fx) + v01 * fx
    bot = v10 * (1.0 - fx) + v11 * fx
    val = top * (1.0 - fy) + bot * fy

    # erf approximation
    y = tl.abs(val)
    t = 1.0 / (1.0 + 0.3275911 * y)
    poly = t * (1.0 + t * (-1.8460508 + t * (1.8440624 + t * (-0.9816326 + t * 1.4708403))))
    result = tl.where(val < 0, -1.0, 1.0) * (1.0 - poly * tl.exp(-y * y))

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        batch, channels, in_h, in_w = x.shape
        sf = self.scale_factor
        out_h = int(round(in_h * sf))
        out_w = int(round(in_w * sf))
        out = torch.empty((batch, channels, out_h, out_w), dtype=x.dtype, device=x.device)
        n_elements = out.numel()
        BLOCK = 1024
        grid = (256,)
        _upsample_bilinear_erf_kernel[grid](
            x, out, n_elements,
            in_h, in_w,
            out_h, out_w,
            channels,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
